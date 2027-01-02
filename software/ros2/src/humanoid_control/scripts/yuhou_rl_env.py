#!/usr/bin/env python3
"""MuJoCo reinforcement-learning environment for YuHou, on the robot generated from the CAD (yuhou_cad.urdf).

    YuHouEnv        one environment, 50 Hz policy (20 x 1 ms MuJoCo steps)
    VectorYuHouEnv  several in threads

Observations and actions are defined once in yuhou_policy_io.py and shared with yuhou_rl_node.py, so a policy
sees the same signals and drives the joints the same way in training and on the robot:
    use_perception  64-dim observation (IMU, joints, arms, previous action, command, phase, FSR, ToF, camera
                    proxy, INA226, hip-roll NTC) and 32-dim action (20 joints + 12 adaptive controls)
    otherwise       45 (+2 phase, +4 FSR) observation and 12 leg actions
The sensors come from MuJoCo the way the bridge publishes them: IMU site, yuhou_mujoco.foot_forces / tof_range,
servo torques through PowerModel and ThermalModel.
realism (default: on with domain_rand) adds sim_realism: torque-speed curve, gearbox friction, backlash, 10-30 ms
command latency, IMU and pot noise, and randomizes link masses, CoM, servo gains and friction every episode.
realism2 (default off) adds the electrical review's servo path: a 20 ms PCA9685 frame holding each command, IMU and
pot readings 5-15 ms old, and a stall-torque scale per joint and episode.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / ".git").exists() and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(HERE))
import yuhou_gait as gait  # noqa: E402

import yuhou_mujoco as mm  # noqa: E402

import yuhou_policy_io as io  # noqa: E402
import sim_compiled  # noqa: E402
import sim_realism  # noqa: E402
import yuhou_rl_model as robot  # noqa: E402
from yuhou_rl_model import build_scene_model, build_yuhou_model  # noqa: E402
import yuhou_rl_randomize as randomize  # noqa: E402
from yuhou_rl_config import COMMAND, RANDOMIZE  # noqa: E402
from yuhou_rl_randomize import slope_gravity  # noqa: E402
import yuhou_rl_reward as reward  # noqa: E402
import yuhou_rl_terrain  # noqa: E402

LEG_JOINTS, ARM_JOINTS, NECK_JOINTS = io.LEG_JOINTS, io.ARM_JOINTS, io.NECK_JOINTS
ALL_20_JOINTS = LEG_JOINTS + ARM_JOINTS + NECK_JOINTS
ADAPTIVE_12_NAMES, OBS_64_NAMES, ACTION_32_NAMES = io.ADAPTIVE_12_NAMES, io.OBS_64_NAMES, io.ACTION_32_NAMES


def sample_command(level=1.0):
    """Omnidirectional command (vx, vy, wz) in units of the reference gait's speed V_REF and turn rate W_REF:
    40 % walk forward or back, 20 % walk while turning, 20 % turn in place either way, 10 % sidestep, 10 % stand.
    level: command curriculum, 0 scales every speed by COMMAND["scale_start"], 1 by 1. Ranges: io.CMD_RANGE (the active
    gait's), clipped to its envelope (io.clip_command)."""
    return io.clip_command(_sample_command(level))


def _sample_command(level):
    u, s = np.random.rand(), np.random.choice([-1.0, 1.0])
    k = COMMAND["scale_start"] + (1.0 - COMMAND["scale_start"]) * level
    V, W = k * io.V_REF, k * io.W_REF
    if u < 0.40:
        return np.array([np.random.uniform(*io.CMD_RANGE["fwd"]) * V, 0.0, 0.0])
    if u < 0.60:
        return np.array([np.random.uniform(*io.CMD_RANGE["walk_vx"]) * V, 0.0, s * np.random.uniform(0.2, 0.45) * W])
    if u < 0.80:
        return np.array([0.0, 0.0, s * np.random.uniform(0.6, 1.0) * W])
    if u < 0.90:
        return np.array([0.0, s * np.random.uniform(*io.CMD_RANGE["side"]) * V, 0.0])
    return np.zeros(3)


def dynamic_modes(n=100):
    """Every reference mode (io._gait_mode) sample_command can select under the dynamic gait: each of its command
    patterns over its range at every command level, on an n-point grid finer than io.DYN_GRID."""
    R, k0 = io.CMD_RANGE, COMMAND["scale_start"]

    def span(lo, hi, unit):     # union over the levels k0..1 of [lo, hi] x k x unit
        return np.linspace(min(lo, lo * k0), max(hi, hi * k0), n) * unit
    V, W = io.V_REF, io.W_REF
    cmds = [(x, 0.0, 0.0) for x in span(*R["fwd"], V)] + [(0.0, 0.0, 0.0)]
    for s in (-1.0, 1.0):
        cmds += [(x, 0.0, s * w) for x in span(*R["walk_vx"], V) for w in span(0.2, 0.45, W)]
        cmds += [(0.0, 0.0, s * w) for w in span(0.6, 1.0, W)] + [(0.0, s * y, 0.0) for y in span(*R["side"], V)]
    return sorted({io._gait_mode(c) for c in cmds})


# physics steps longer than LONG_STEP (sim_dt 4 ms) give every servo at least LONG_STEP_ARMATURE (kg m^2): at
# 2e-5 the knee and ankle links (0.2-0.4 g m^2 seen by the joint) ring on the explicit servo spring (kp dt^2 / I up
# to 3 at 4 ms) and a stall torque held 4 ms takes them to 3-6x the no-load speed. 1e-3 moves 1 ms rollouts 0.31
# deg RMS (2 ms steps: 0.39); a hobby servo's reflected rotor inertia is likely larger still (MEASURE). Constraint
# softness keeps the model's (dof_invweight0 not recomputed)
LONG_STEP, LONG_STEP_ARMATURE = 0.0025, 1e-3
PRIV_DIM = 16
PRIV_NAMES = ["base_vx", "base_vy", "base_vz", "base_height", "floor_mu", "payload", "push_x", "push_y", "push_z",
              "dr_level", "l_sole_z", "r_sole_z", "bus_v", "load_a", "l_hip_roll_temp", "r_hip_roll_temp"]
assert len(PRIV_NAMES) == PRIV_DIM
OBS_ARM = [gait.JOINTS.index(j) for j in io.OBS_ARM_JOINTS]
HIP_ROLL_STALL = io.STALL_NM[[gait.JOINTS.index("l_hip_roll"), gait.JOINTS.index("r_hip_roll")]]


class YuHouScene:
    """n robots in one MuJoCo model and MjData, stepped together; each robot is a YuHouEnv (own episode, reset,
    per-robot randomization). Floor friction and slope are the scene's, redrawn every max_episode_steps."""

    def __init__(self, n, **kwargs):
        self.model = build_scene_model(n)
        self.data = mujoco.MjData(self.model)
        self.envs = [YuHouEnv(model=self.model, data=self.data, prefix=f"r{k}_", **kwargs) for k in range(n)]
        self.env0, self.steps = self.envs[0], 0

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        return [e.reset() for e in self.envs]

    def step(self, actions):
        e0 = self.env0
        if e0.domain_rand and self.steps % e0.max_episode_steps == 0:
            e0.set_friction(e0.toward(*RANDOMIZE["friction"], e0.default_friction))
            sloped = np.random.rand() < RANDOMIZE["slope_prob"]
            self.model.opt.gravity[:] = slope_gravity(e0.dr_level) if sloped else e0.orig_gravity
        self.steps += 1
        for e, a in zip(self.envs, actions):
            e.act(a)
        for k in range(e0.decimation):
            for e in self.envs:
                e.substep(k)
            mujoco.mj_step(self.model, self.data)
        return [e.finish(a) for e, a in zip(self.envs, actions)]


class YuHouEnv(robot.RobotModel, randomize.Randomize, reward.Reward):
    """Single MuJoCo RL environment for YuHou locomotion with disturbance rejection."""

    def __init__(self, model=None, decimation=20, max_episode_steps=500, action_scale=io.ACTION_SCALE,
                 domain_rand=False, perturb_prob=0.0, use_residual=False, use_phase=False,
                 action_filter=io.ACTION_FILTER, obstacle_rand=False,
                 straight_line=False, target_speed=None, use_perception=False, use_fsr=None, realism=None,
                 prefix="", data=None, privileged=False, action_bound=0.0,
                 reward_set="full", realism2=False, ref_gait="quasi", terrain=False, sim_dt=0.0, push_kick=0.0,
                 push_scale=1.0, servo_emf=False, kp_scale=None):
        """prefix, data: one robot of a YuHouScene (names r<k>_..., the scene's shared MjData). privileged: append
        PRIV_DIM values no sensor measures to the observation, for the critic only (see _privileged). reward_set:
        "full" (REWARD_TASK + REWARD_STYLE) or "minimal" (REWARD_MINIMAL). realism2: see the module docstring.
        ref_gait: the residual's reference gait, "quasi" or "dynamic" (io.set_gait). terrain: a heightfield floor
        redrawn every episode (yuhou_rl_terrain; single-robot models only). sim_dt > 0: physics step (s) instead of the
        model's 1 ms, decimation set to keep the 20 ms control step (training speed; 2 ms kept the 1 ms behaviour, 4 ms
        with LONG_STEP_ARMATURE).
        push_kick > 0: pushes are base velocity kicks of up to this (m/s) per axis; push_scale: push force multiplier
        (yuhou_rl_randomize). servo_emf: back-EMF damping and rotor inertia of the servos, randomized (sim_realism emf;
        the armature replaces the 4 ms floor on the legs). kp_scale: (lo, hi), one servo
        stiffness factor per episode."""
        self.push_kick, self.push_scale = float(push_kick), float(push_scale)
        self.reward_set, self.realism2 = reward_set, bool(realism2)
        self.prefix, self.shared = prefix, data is not None
        if terrain:
            if self.shared:
                raise ValueError("terrain needs one robot per model (--robots-per-env 1)")
            model = yuhou_rl_terrain.build_model()
        if model is None:
            self.model, _ = build_yuhou_model()
        else:
            self.model = model

        if sim_dt > 0:
            if self.shared:
                raise ValueError("sim_dt needs one robot per model (--robots-per-env 1)")
            self.model.opt.timestep, decimation = sim_dt, int(round(io.CONTROL_DT / sim_dt))
            if sim_dt > LONG_STEP:      # dofs 6..: the servos (one robot, after its free joint)
                np.maximum(self.model.dof_armature[6:], LONG_STEP_ARMATURE, out=self.model.dof_armature[6:])
        self.data = data if self.shared else mujoco.MjData(self.model)
        self.decimation = decimation
        self.max_episode_steps = max_episode_steps
        self.action_scale = action_scale
        self.domain_rand = domain_rand
        self.dr_level = 1.0       # curriculum: 0 = nominal robot and floor, 1 = the full randomization below
        self.cmd_level = 1.0      # command curriculum: 1 = the full speed range (sample_command)
        self.stress = 1.0         # > 1: wider friction, mass, CoM, latency and pushes (gate-2 stress test)
        self.perturb_prob = perturb_prob
        self.use_residual = use_residual
        self.use_perception = bool(use_perception)
        self.use_fsr = bool(use_fsr) if use_fsr is not None else self.use_perception
        self.use_phase = use_phase or self.use_perception
        self.action_filter = float(action_filter)
        self.obstacle_rand = obstacle_rand
        self.straight_line = straight_line
        self.target_speed = target_speed
        self.action_scale = float(action_scale)
        if self.use_perception:
            # Whole-Body 64-dim observation space (2^6 = 64) and 32-dim action space (2^5 = 32):
            # 20 Whole-Body Joints (12 legs, 6 arms, 2 neck) + 12 Adaptive Controls
            self.obs_dim = 64
            self.act_dim = 32
        elif self.use_fsr:
            self.obs_dim = 51 if self.use_phase else 49
            self.act_dim = 12
        else:
            self.obs_dim = 47 if self.use_phase else 45
            self.act_dim = 12
        self.priv_dim = PRIV_DIM if privileged else 0

        self.action_map = io.ActionMap(action_scale, action_filter, use_residual, straight_line, action_bound, ref_gait)
        self.action_map.fast = sim_compiled.AVAILABLE
        self.control_dt = decimation * self.model.opt.timestep          # io.CONTROL_DT at the default 20
        self.power, self.thermal, self.camera = io.PowerModel(), io.ThermalModel(), io.CameraProxy()

        # Cache IDs
        m, P = self.model, prefix
        self._bind_model()
        self.sole_arr = np.array(self.sole_ids)
        self.terrain = yuhou_rl_terrain.Terrain(self.model) if terrain else None

        self.real = None if not (domain_rand if realism is None else realism) else sim_realism.Realism(
            m, [P + j for j in gait.JOINTS], self.all_act_ids, sim_realism.urdf_velocity(gait.URDF, gait.JOINTS),
            bodies=[b for b in range(m.nbody) if m.body(b).name.startswith(P)] if P else None,
            frame=sim_realism.FRAME if self.realism2 else 0.0, emf=servo_emf, kp_scale=kp_scale)
        self.obs_delay, self.past = 0, deque(maxlen=decimation)    # physics steps; (IMU xmat, gyro, leg q) each
        self.delayed = None       # step()'s one reading obs_delay old, in place of past (see substep)
        self.contact_forces = None   # foot_forces of this step's observation, for the reward
        self.pre = None           # (foot_forces, tof_range) of this step's physics, computed by step_batch

        # Disturbance state
        self.perturb_force = np.zeros(3, dtype=np.float64)
        self.perturb_steps_left = 0

        # Runtime states
        self.step_count = 0
        self.episode_limit = self.max_episode_steps
        self.v_avg = np.zeros(3)
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.command = np.array([io.V_REF, 0.0, 0.0], dtype=np.float64)

    def reset(self, command=None, height_offset=0.0, tilt_angle=None):
        """Reset environment to nominal standing pose with slight noise or disturbance."""
        qs, vs = slice(self.qa, self.qa + 7 + len(gait.JOINTS)), slice(self.va, self.va + 6 + len(gait.JOINTS))
        if self.shared:                  # this robot only: the others in the scene keep walking
            self.data.qpos[qs], self.data.qvel[vs], self.data.qacc_warmstart[vs] = self.model.qpos0[qs], 0.0, 0.0
        else:
            mujoco.mj_resetData(self.model, self.data)

        # Clear external forces
        self.data.xfrc_applied[self.base_id] = 0.0
        self.perturb_force[:] = 0.0
        self.perturb_steps_left = 0
        self.push_at = self.push_interval()

        height_offset, tilt_angle = self._randomize_episode(height_offset, tilt_angle)

        # Set joint positions with small noise
        noise = (np.random.rand(len(gait.JOINTS)) - 0.5) * 0.02
        q = self.q_nominal + noise
        self.data.qpos[self.all_joint_qadr] = q
        self.targets = self.q_nominal.copy()      # the last joint targets sent (the robot node starts the same)

        # Base orientation: upright or tilted
        if tilt_angle is not None:
            # tilt_angle: [pitch_rad, roll_rad]
            pitch, roll = tilt_angle
            cy = np.cos(pitch * 0.5)
            sy = np.sin(pitch * 0.5)
            cr = np.cos(roll * 0.5)
            sr = np.sin(roll * 0.5)
            qw = cr * cy
            qx = sr * cy
            qy = cr * sy
            qz = -sr * sy
            self.data.qpos[self.qa + 3:self.qa + 7] = [qw, qx, qy, qz]
        else:
            self.data.qpos[self.qa + 3:self.qa + 7] = [1.0, 0.0, 0.0, 0.0]

        # Settle height: soles flat on floor + optional drop height
        mujoco.mj_kinematics(self.model, self.data)
        lowest_sole = min(self.data.xpos[s][2] for s in self.sole_ids)
        self.data.qpos[self.qa + 2] += -lowest_sole + 0.001 + height_offset

        self.data.ctrl[self.all_act_ids] = q
        mujoco.mj_forward(self.model, self.data)
        if self.real:
            self.real.reset(self.model, q, len(LEG_JOINTS))

        self.step_count = 0
        self.episode_limit = self.max_episode_steps
        self.v_avg = np.zeros(3)     # vx, vy, wz (base frame) averaged over about one step
        self.feet = [(self.data.xpos[s][:2].copy(), False) for s in self.sole_ids]     # for the slip penalty
        self.action_map.reset()
        self.camera.reset()
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        if self.domain_rand:      # battery charge, room temperature, servos already warm from a previous run
            self.power.batt_v = float(self.toward(6.6, 8.4, io.BATT_V))
            self.thermal.reset(np.random.uniform(25.0, 35.0), np.random.uniform(0.0, 25.0, 2))
        else:
            self.power.batt_v = io.BATT_V
            self.thermal.reset()

        if self.realism2:      # IMU (I2C) and pot (ADC) readings this old when the policy reads them
            delay = self.toward(*RANDOMIZE["obs_delay_s"], 0.010) if self.domain_rand else 0.010
            self.obs_delay = int(round(delay / self.model.opt.timestep))
            self.past.clear()
            self.delayed = None

        if command is None:
            if getattr(self, "straight_line", False):
                sp = self.target_speed if self.target_speed is not None else io.V_REF
                # Forward and (25% with domain randomization) backward, around the reference gait's speed
                if self.domain_rand and np.random.rand() < 0.25 * self.dr_level:
                    vx_sample = float(np.random.uniform(-1.0, -0.5) * io.V_REF)
                else:
                    vx_sample = float(np.random.uniform(0.75, 1.25) * sp)
                self.command = io.clip_command([vx_sample, 0.0, 0.0])
            else:
                self.command = sample_command(self.cmd_level)
        else:
            self.command = np.asarray(command, dtype=np.float64).copy()

        return self._get_obs()

    def _get_obs(self):
        obs = self._sensor_obs()
        return np.concatenate([obs, self._privileged()]).astype(np.float32) if self.priv_dim else obs

    def _privileged(self):
        """The critic's extra input, known in sim only: base velocity in the body frame (3), base height, floor
        friction, payload (kg), push force (3, /10 N), randomization level, sole heights (2), modelled bus voltage,
        load current and hip-roll temperatures (io.power_vec)."""
        d, b = self.data, self.base_id
        v = d.xmat[b].reshape(3, 3).T @ d.qvel[self.va:self.va + 3]
        mu = self.default_friction if self.floor_geom_id is None else self.model.geom_friction[self.floor_geom_id, 0]
        return np.concatenate([v, [d.xpos[b][2] - self.ground(d.xpos[b]), mu,
                                   self.model.body_mass[b] - self.orig_mass],
                               d.xfrc_applied[b, :3] / 10.0, [self.dr_level], d.xpos[self.sole_ids, 2],
                               io.power_vec(*self.power.read(d.actuator_force[self.all_act_ids]), self.thermal.temps)])

    def ground(self, p):
        """Floor height (m) under world point p: the terrain's, else 0."""
        return self.terrain.height(p[0], p[1]) if self.terrain else 0.0

    def _imu_pot(self):
        """IMU gravity, gyro and leg pot angles, obs_delay physics steps old (realism2), else current."""
        d = self.data
        if self.delayed is not None:
            xmat, gyro, q = self.delayed
            return self._imu_gravity(xmat), gyro.copy(), q.copy()
        if self.obs_delay and len(self.past) >= self.obs_delay:
            xmat, gyro, q = self.past[-self.obs_delay]
            return self._imu_gravity(xmat), gyro.copy(), q.copy()
        return self._imu_gravity(), d.sensordata[self.imu_sens["imu_gyro"]].copy(), d.qpos[self.leg_joint_qadr].copy()

    def _imu_gravity(self, xmat=None):
        """Unit gravity in the IMU frame. A slope is simulated by tilting the model's gravity, so this reads it, not
        the floor normal: the MPU6050 on a slope sees the true vertical (it read the floor normal until 2026-12-21,
        which hid every slope from the policy)."""
        g, xmat = self.model.opt.gravity, self.data.site_xmat[self.imu_site] if xmat is None else xmat
        return xmat.reshape(3, 3).T @ (g / np.linalg.norm(g))

    def sensors(self):
        """The raw readings the robot sends (yuhou_rl_node.PolicyRunner.step's dict), through the same sensor
        models as _sensor_obs: for a controller that runs outside the env (sim2sim). Arm joints have no pot: their
        q is the true angle, which the node does not read."""
        d = self.data
        gravity, gyro, leg_q = self._imu_pot()
        q, dq = d.qpos[self.all_joint_qadr].copy(), np.zeros(len(gait.JOINTS))
        leg = [gait.JOINTS.index(j) for j in LEG_JOINTS]
        q[leg], dq[leg] = leg_q, d.qvel[self.leg_joint_dadr]
        tof = mm.tof_range(self.model, d, prefix=self.prefix)
        forces, acc_z = mm.foot_forces(self.model, d, self.prefix), d.sensordata[self.imu_sens["imu_acc"]][2]
        if self.real:
            gravity, gyro, q[leg], dq[leg] = self.real.sense(gravity, gyro, leg_q, self.control_dt)
            forces, acc_z, tof = self.real.sense_contact(forces, acc_z, tof, io.TOF_MAX, self.control_dt)
        return dict(q=q, dq=dq, gravity=gravity, gyro=gyro, acc_z=float(acc_z), foot_forces=np.asarray(forces),
                    tof_m=float(tof), command=np.asarray(self.command, float).copy())

    def _sensor_obs(self, out=None):
        """Observation from the simulated sensors, assembled by yuhou_policy_io like on the robot. out: the 64 values'
        buffer on step_batch's compiled path."""
        d = self.data
        gravity, gyro, leg_q = self._imu_pot()
        if self.pre is not None and self.real and len(self.real.noise) >= 9:     # step_batch's compiled path
            (forces, tof), self.pre = self.pre, None
            self.contact_forces = forces
            return self.real.sense_obs(gravity, gyro, leg_q, self.leg_q_nominal, forces,
                                       d.sensordata[self.imu_sens["imu_acc"]][2], tof, io.TOF_MAX, self.control_dt,
                                       self.targets[OBS_ARM], self.prev_action[:12], self.command,
                                       self.step_count * self.control_dt, io.PHASE_PERIOD, self.camera,
                                       np.empty(64, np.float32) if out is None else out)
        leg_q_err = leg_q - self.leg_q_nominal
        leg_dq = d.qvel[self.leg_joint_dadr]
        if self.real:
            gravity, gyro, q, leg_dq = self.real.sense(gravity, gyro, leg_q, self.control_dt)
            leg_q_err = q - self.leg_q_nominal
        t = self.step_count * self.control_dt
        if self.use_perception:
            pre, self.pre = self.pre, None       # step_batch's compiled foot_forces and tof_range, the same numbers
            tof = mm.tof_range(self.model, d, prefix=self.prefix) if pre is None else pre[1]
            forces = mm.foot_forces(self.model, d, self.prefix) if pre is None else pre[0]
            acc_z = d.sensordata[self.imu_sens["imu_acc"]][2]
            self.contact_forces = forces      # the slip reward's, the same physics state: not computed twice
            if self.real:
                forces, acc_z, tof = self.real.sense_contact(forces, acc_z, tof, io.TOF_MAX, self.control_dt)
            return io.obs64(gravity, gyro, acc_z, leg_q_err, leg_dq, self.targets[OBS_ARM], self.prev_action[:12],
                            self.command, t, forces, tof, self.camera(tof))
        obs = [gravity, gyro, leg_q_err, leg_dq, self.prev_action[:12], self.command]
        if self.use_phase:
            obs.append(io.phase_vec(t))
        if self.use_fsr:
            self.contact_forces = mm.foot_forces(self.model, d, self.prefix)
            obs.append(io.fsr_vec(self.contact_forces))
        return np.concatenate(obs).astype(np.float32)

    def step(self, action):
        """Execute one RL control step (decimated physics substeps)."""
        self.act(action)
        # substep(k) inlined: two method calls and two tests less per 1 ms physics step (the same calls)
        m, d, step, sub = self.model, self.data, mujoco.mj_step, self.real.substep if self.real else None
        keep = self.decimation - self.obs_delay if self.obs_delay else None
        for k in range(self.decimation):
            if sub:
                sub(m, d)
            if k == keep:
                self._keep()
            step(m, d)
        return self.finish(action)

    def substep(self, k=None):
        """Before each physics step. k: its index in a whole control step (step(), YuHouScene): only the one
        reading _imu_pot will take, obs_delay steps before the step's end, is kept (the same as past[-obs_delay],
        without a copy every 1 ms); None (a caller stepping on its own clock, sim2sim): every reading, in past."""
        if self.real:
            self.real.substep(self.model, self.data)
        if self.obs_delay:
            d = self.data
            if k is None:
                self.delayed = None
                self.past.append((d.site_xmat[self.imu_site].copy(), d.sensordata[self.imu_sens["imu_gyro"]].copy(),
                                  d.qpos[self.leg_joint_qadr].copy()))
            elif k == self.decimation - self.obs_delay:
                self._keep()

    def _keep(self):
        """Keep this physics step's IMU and pot reading, the one _imu_pot takes (obs_delay)."""
        d = self.data
        self.delayed = (d.site_xmat[self.imu_site].copy(), d.sensordata[self.imu_sens["imu_gyro"]].copy(),
                        d.qpos[self.leg_joint_qadr].copy())

    def act(self, action):
        """Before the physics: disturbances and the joint targets of this control step."""
        raw_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        self._disturb()

        # 20 joint targets: the same mapping yuhou_rl_node.py uses on the robot
        full_ctrl = self.action_map(raw_action, self.step_count * self.control_dt, self.command)

        if self.real:
            self.real.command(self.data.time, full_ctrl)
        else:
            self.data.ctrl[self.all_act_ids] = full_ctrl
        self.targets = full_ctrl
        self.raw_action = raw_action

    def finish(self, action, defer=False):
        """After the physics: sensors, reward, termination. defer (the minimal reward): the reward's inputs in its
        place unless terminated, for reward.minimal_rewards over many robots (step_batch)."""
        if defer and self.pre is not None and self.priv_dim and self.real and len(self.real.noise) >= 9:
            return self._finish_compiled(action)
        raw_action = self.raw_action
        self.thermal.step(self.control_dt, self.data.actuator_force[self.hip_roll_act], HIP_ROLL_STALL)

        self.step_count += 1
        self.action_before = self.prev_action.copy()   # the minimal reward's action rate (the full one reads 0)
        self.prev_action = raw_action.copy()

        obs = self._get_obs()

        base_z = self.data.xpos[self.base_id][2] - self.ground(self.data.xpos[self.base_id])
        r_mat = self.data.xmat[self.base_id].reshape(3, 3)
        proj_gravity_z = (r_mat.T @ np.array([0.0, 0.0, -1.0]))[2]

        # Termination: fallen or severe pitch/roll (> 75 deg)
        terminated = bool((base_z < self.fall_height) or (proj_gravity_z > -0.25))
        truncated = bool(self.step_count >= self.episode_limit)

        action_arr = np.asarray(action, dtype=np.float64)
        reward = self._minimal_row(action_arr) if defer and not terminated else \
            self._compute_reward(action_arr, terminated=terminated)
        self.contact_forces = None

        self.prev_action = action.copy()

        info = {
            "base_z": base_z,
            "forward_vel": self.data.qvel[self.va],
            "step_count": self.step_count,
            "proj_gravity_z": proj_gravity_z,
        }
        return obs, reward, terminated, truncated, info

    def _finish_compiled(self, action):
        """finish(action, defer=True) after step_batch's compiled physics (perception, privileged critic, minimal
        reward): the thermal model, privileged values, termination and reward row in compiled calls (sim_compiled
        _finish_obs, _row); what goes through BLAS (3 x 3 products) stays numpy's. The same numbers."""
        d, b, m = self.data, self.base_id, self.model
        self.step_count += 1
        self.action_before = self.prev_action.copy()
        self.prev_action = self.raw_action.copy()
        obs = np.empty(64 + PRIV_DIM, np.float32)
        self._sensor_obs(obs[:64])
        r_mat = d.xmat[b].reshape(3, 3)
        t = self.terrain
        mu = self.default_friction if self.floor_geom_id is None else float(m.geom_friction[self.floor_geom_id, 0])
        terminated, base_z = sim_compiled._finish_obs(
            _FINISH_K, self.thermal.temps, float(self.thermal.ambient), math.exp(-self.control_dt / io.TAU_TH),
            d.actuator_force[self.hip_roll_act], HIP_ROLL_STALL, d.actuator_force[self.all_act_ids], io.STALL_A_PER_NM,
            float(self.power.batt_v), d.xpos, d.xmat, d.xfrc_applied, b, self.sole_arr,
            _NO_TERRAIN if t is None else t.h, t is not None, *_TERRAIN_GRID, mu,
            float(m.body_mass[b] - self.orig_mass), float(self.dr_level), r_mat.T @ d.qvel[self.va:self.va + 3],
            float(self.fall_height), obs)
        truncated = bool(self.step_count >= self.episode_limit)
        action_arr = np.asarray(action, dtype=np.float64)
        if terminated:
            reward_ = self._compute_reward(action_arr, terminated=True)
        else:
            if self.step_count <= 1:      # _minimal_row's trail and action history
                self.trail = deque(maxlen=round(io.PHASE_PERIOD / self.control_dt) + 1)
                self.action_before2 = self.action_before
            self.trail.append((d.xpos[b][:2].copy(), float(np.arctan2(r_mat[1, 0], r_mat[0, 0]))))
            (p0, y0), (p1, y1) = self.trail[0], self.trail[-1]
            s0, s1 = d.xpos[self.sole_ids[0]], d.xpos[self.sole_ids[1]]
            g, am = m.opt.gravity, self.action_map
            lift = abs(s0[2] - self.ground(s0) - s1[2] + self.ground(s1))
            reward_ = np.empty(31 + 2 * len(self.all_joint_qadr) + 3 * len(action_arr) + 2)
            sim_compiled._row(d.xmat[b], p0, p1, y0, y1, self.command, float(len(self.trail) == self.trail.maxlen),
                              float(g[0]), float(g[2]), am.ref_roll if self.use_residual else 0.0, float(lift),
                              float(am.ref_roll), reward._chains(), d.xmat[self.sole_ids[0]], d.xmat[self.sole_ids[1]],
                              float((s0 - s1) @ r_mat[:, 1]), self._foot_slip(),
                              d.actuator_force[self.all_act_ids[:12]], self.real.stall[:12], reward.TORQUE_SOFT,
                              d.qpos[self.all_joint_qadr], am.ref, action_arr, self.action_before, self.action_before2,
                              d.qvel[self.va + 3:self.va + 5], reward_)
            self.action_before2 = self.action_before
        self.contact_forces = None
        self.prev_action = action.copy()
        info = {"base_z": base_z, "forward_vel": d.qvel[self.va], "step_count": self.step_count,
                "proj_gravity_z": -r_mat[2, 2]}
        return obs, reward_, bool(terminated), truncated, info


_FINISH_K = np.array([io.P_STALL_W, io.R_TH, io.IDLE_A, io.SERVO_V, io.UBEC_EFF, io.LOGIC_A, io.BATT_R, io.V_LO,
                      io.V_HI, io.I_FULL, io.T_MAX])
_NO_TERRAIN = np.zeros((2, 2))
_TERRAIN_GRID = (yuhou_rl_terrain.C["size_m"] / 2, yuhou_rl_terrain.C["cell_m"])


class VectorYuHouEnv:
    """Vectorized parallel wrapper running num_envs in parallel threads."""

    def __init__(self, num_envs=16, decimation=20, max_episode_steps=500,
                 domain_rand=False, perturb_prob=0.0, use_residual=False, use_phase=False,
                 action_filter=io.ACTION_FILTER, obstacle_rand=False,
                 straight_line=False, target_speed=None, use_perception=False, privileged=False,
                 action_scale=io.ACTION_SCALE, action_bound=0.0,
                 reward_set="full", realism2=False, ref_gait="quasi"):
        self.num_envs = num_envs
        _, xml = build_yuhou_model()
        self.envs = [
            YuHouEnv(
                model=mujoco.MjModel.from_xml_string(xml),
                decimation=decimation,
                max_episode_steps=max_episode_steps,
                domain_rand=domain_rand,
                perturb_prob=perturb_prob,
                use_residual=use_residual,
                use_phase=use_phase,
                action_filter=action_filter,
                obstacle_rand=obstacle_rand,
                straight_line=straight_line,
                target_speed=target_speed,
                use_perception=use_perception,
                privileged=privileged,
                action_scale=action_scale,
                action_bound=action_bound,
                reward_set=reward_set,
                realism2=realism2,
                ref_gait=ref_gait,
            )
            for _ in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)
        self.obs_dim, self.priv_dim = self.envs[0].obs_dim, self.envs[0].priv_dim
        self.act_dim = self.envs[0].act_dim

    def reset(self, commands=None):
        if commands is None:
            commands = [None] * self.num_envs
        results = list(self.pool.map(lambda ec: ec[0].reset(ec[1]), zip(self.envs, commands)))
        return np.stack(results, axis=0)

    def step(self, actions):
        """Step all environments in parallel."""
        actions = np.asarray(actions)
        results = list(self.pool.map(lambda ea: ea[0].step(ea[1]), zip(self.envs, actions)))

        obs = np.stack([r[0] for r in results], axis=0)
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminated = np.array([r[2] for r in results], dtype=bool)
        truncated = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]

        # Auto-reset terminated or truncated envs
        for i, (done_term, done_trunc) in enumerate(zip(terminated, truncated)):
            if done_term or done_trunc:
                obs[i] = self.envs[i].reset()

        return obs, rewards, terminated, truncated, infos

    def close(self):
        self.pool.shutdown(wait=True)


def reference_table(steps, dt, workers=None):
    """Path of the reference gait tabulated for every command mode over an episode, built (in parallel, workers
    processes) the first time: workers preload it instead of each spending minutes of CPU on the gait's FK/IK
    (quasi ~90 s; dynamic ~3 min, 1.2 ms a sample). Keyed on the gait, policy I/O and URDF contents (and the
    dynamic gait's, the command ranges), so a changed gait builds a new table."""
    import hashlib
    from concurrent.futures import ProcessPoolExecutor
    dyn = io.GAIT == "dynamic"
    h = hashlib.sha1()
    for f in (Path(gait.__file__), Path(io.__file__), Path(gait.URDF)) + ((Path(io._DG.__file__), HERE /
                                                                          "yuhou_rl_config.py") if dyn else ()):
        h.update(f.read_bytes())
    h.update(f"{steps} {dt}".encode())
    path = REPO / "software" / "ai" / "runs" / "cache" / f"reference_{'dyn_' * dyn}{h.hexdigest()[:12]}.npz"
    if not path.exists():
        modes = dynamic_modes() if dyn else io.reference_modes()
        with ProcessPoolExecutor(workers, initializer=io.set_gait, initargs=(io.GAIT,)) as pool:
            rows = list(pool.map(io.reference_rows, modes, [steps] * len(modes), [dt] * len(modes)))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, modes=np.array([m[1:] for m in modes]) if dyn else np.array([str(m) for m in modes]),
                 base=np.stack([r[0] for r in rows]), roll=np.stack([r[1] for r in rows]), dt=dt,
                 **({"arm": np.stack([r[2] for r in rows])} if dyn else {}))
        tmp.rename(path)
    return path


def _load_reference_table(path):
    t = np.load(path)
    if "arm" in t:      # dynamic: (vx, vy, wz) grid points
        modes = [("dyn",) + tuple(float(x) for x in m) for m in t["modes"]]
    else:
        modes = [m if m.startswith("turn") else float(m) for m in t["modes"]]
    io.preload_reference(modes, float(t["dt"]), t["base"], t["roll"], t["arm"] if "arm" in t else None)


# robots step_batch steps together: numpy's per-call cost spread over more of them, but their physics interleaved
# step by step runs further out of cache (200 robots: 16 and 64 save 8-9 % of the cycles a robot-step, 200 ~8-17 %)
BATCH = 64


def step_batch(envs, actions, batch):
    """YuHouEnv.step of every robot of a worker, one MjModel each, the realism substep done for all of them at once
    (batch: their sim_realism.RealismBatch): the same numbers, robot by robot, as calling each one's step."""
    for e, a in zip(envs, actions):
        e.act(a)
        e.real.draw(len(LEG_JOINTS), e.control_dt, e.use_perception)     # finish's sensor noise, in step()'s order
    batch.start()
    dec, step = envs[0].decimation, mujoco.mj_step
    if batch.fast:      # the physics in one compiled call (sim_compiled), _keep's readings from it
        keep = np.array([dec - e.obs_delay if e.obs_delay and 0 <= dec - e.obs_delay < dec else -1 for e in envs])
        K = batch.physics(dec, keep)
        for e, k, row in zip(envs, keep, K):
            if k >= 0:
                e.delayed = row[:9], row[9:12], row[12:]
        if envs[0].use_perception:
            ids = mm._ids(envs[0].model, envs[0].prefix)
            F, R, ok = sim_compiled.sensors([e.model for e in envs], batch.datas, *batch.fast[0][:2],
                                            batch.fast[0][3], ids["geom_side"], ids["soles"], ids["tof"], ids["head"],
                                            mm.tof_range.__defaults__[0])
            for e, f, r, o in zip(envs, F, R, ok):
                e.pre = (f, float(r)) if o else None
    else:
        keep = [[e for e in envs if e.obs_delay and dec - e.obs_delay == k] for k in range(dec)]
        for k in range(dec):
            batch.substep()
            for e in keep[k]:
                e._keep()
            for m, d in batch.md:
                step(m, d)
    res = [e.finish(a, defer=e.reward_set == "minimal") for e, a in zip(envs, actions)]
    rows = [i for i, r in enumerate(res) if isinstance(r[1], np.ndarray)]
    if rows:
        for i, r in zip(rows, reward.minimal_rewards(np.stack([res[i][1] for i in rows]))[0].tolist()):
            res[i] = (res[i][0], r) + res[i][2:]
    return res


def _worker(conn, n, kwargs, seed, robots_per_env=1, table=None, batched=True, compiled=True):
    """Process hosting n robots, robots_per_env to a scene; answers ("reset" | "step", actions) with stacked
    results, robot by robot. batched: one model a robot, steps them BATCH at a time (step_batch, the same numbers);
    compiled: their physics in one compiled call a batch (sim_compiled, when numba is there; the same numbers)."""
    np.random.seed(seed)
    if table:
        _load_reference_table(table)
    if robots_per_env > 1:
        scenes = [YuHouScene(len(c), **kwargs) for c in np.array_split(np.arange(n), -(-n // robots_per_env))]
        envs = [e for sc in scenes for e in sc.envs]
    else:
        _, xml = build_yuhou_model()
        envs = [YuHouEnv(model=None if kwargs.get("terrain") else mujoco.MjModel.from_xml_string(xml), **kwargs)
                for _ in range(n)]        # terrain: each robot builds its own model
        scenes = None
        batched = batched and all(e.real and e.decimation == envs[0].decimation for e in envs)
        imu = (envs[0].imu_site, envs[0].imu_sens["imu_gyro"], envs[0].leg_joint_qadr) if compiled else None
        chunks = [(k, envs[k:k + BATCH]) for k in range(0, n, BATCH)]
        batches = [(k, es, sim_realism.RealismBatch([e.real for e in es], [e.model for e in es], [e.data for e in es],
                                                    imu)) for k, es in chunks] if batched else None
    ret, length = np.zeros(n), np.zeros(n, dtype=int)
    while True:
        try:
            cmd, data = conn.recv()
        except (EOFError, KeyboardInterrupt):     # the trainer is gone: leave quietly
            return
        if cmd == "reset":
            ret[:], length[:] = 0.0, 0
            obs = [o for sc in scenes for o in sc.reset()] if scenes else [e.reset() for e in envs]
            for e in envs:      # stagger the first episodes, or every robot ends at the time limit in the same step
                e.episode_limit = np.random.randint(1, e.max_episode_steps + 1)
            conn.send(np.stack(obs))
        elif cmd == "level":
            for e in envs:
                e.dr_level, e.cmd_level = (float(v) for v in data)
        elif cmd == "step":
            if scenes:
                res, k = [], 0
                for sc in scenes:
                    res += sc.step(data[k:k + len(sc.envs)])
                    k += len(sc.envs)
            else:
                res = [r for k, es, b in batches for r in step_batch(es, data[k:k + len(es)], b)] if batches else \
                    [e.step(a) for e, a in zip(envs, data)]
            out, episodes, finals = [], [], {}
            for i, (e, (o, r, te, tr, _)) in enumerate(zip(envs, res)):
                ret[i] += r
                length[i] += 1
                if te or tr:
                    episodes.append((ret[i], length[i], te, e.terrain is None or e.terrain.kind == "flat"))
                    ret[i], length[i] = 0.0, 0
                    if not te:
                        finals[i] = o          # cut by the time limit: the trainer bootstraps from it
                    o = e.reset()
                out.append((o, r, te, tr))
            conn.send((np.stack([x[0] for x in out]), np.array([x[1] for x in out], np.float32),
                       np.array([x[2] for x in out]), np.array([x[3] for x in out]), episodes, finals))
        else:
            conn.close()
            return


class _Script:
    """A worker's pipe that sends a reset and `steps` steps of zero (float32, as the trainer's) actions."""

    def __init__(self, n, act_dim, steps):
        self.cmds = [("reset", None)] + [("step", np.zeros((n, act_dim), np.float32))] * steps

    def recv(self):
        if not self.cmds:
            raise EOFError
        return self.cmds.pop(0)

    def send(self, x):
        pass


def _warm(kwargs, table, act_dim):
    """A worker's first steps on 2 robots: numba compiles sim_compiled's kernels into its cache, which the workers
    then load (each compiling them itself kept ~100 MB more and took seconds longer)."""
    _worker(_Script(2, act_dim, 3), 2, kwargs, 0, 1, table)


class SubprocVectorYuHouEnv:
    """num_envs robots spread over worker processes, robots_per_env of them to a MuJoCo scene (processes, not
    threads: threads stall on the Python gait and sensor code). Every robot's experience lands in one batch.
    step() auto-resets finished robots; its info holds the finished episodes' (return, length, terminated, flat) and the
    last observation of each robot cut by the time limit (final_obs: index -> obs), to bootstrap its value."""

    def __init__(self, num_envs=16, num_workers=8, seed=0, robots_per_env=1, **kwargs):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        num_workers = min(num_workers, num_envs)
        probe = YuHouEnv(**{k: v for k, v in kwargs.items() if k != "model"})
        table = reference_table(probe.max_episode_steps, probe.control_dt, num_workers) if probe.use_residual \
            else None
        self.split = np.array_split(np.arange(num_envs), num_workers)
        if sim_compiled.AVAILABLE and robots_per_env == 1:
            p = ctx.Process(target=_warm, args=(kwargs, table, probe.act_dim))
            p.start()
            p.join()
        self.conns, self.procs = [], []
        for w, idx in enumerate(self.split):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, len(idx), kwargs, seed + w, robots_per_env, table), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.num_envs, self.obs_dim, self.act_dim = num_envs, probe.obs_dim, probe.act_dim
        self.priv_dim = probe.priv_dim

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def set_dr_level(self, level, cmd_level=1.0):
        """Domain-randomization and command curriculum levels in [0, 1] for every robot (at their next reset)."""
        for c in self.conns:
            c.send(("level", (level, cmd_level)))

    def step(self, actions):
        for c, idx in zip(self.conns, self.split):
            c.send(("step", actions[idx]))
        res = [c.recv() for c in self.conns]
        info = {"episodes": [ep for r in res for ep in r[4]],
                "final_obs": {int(idx[i]): o for r, idx in zip(res, self.split) for i, o in r[5].items()}}
        return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                np.concatenate([r[2] for r in res]), np.concatenate([r[3] for r in res]), info)

    def step_async(self, w, actions):
        """Send worker w the actions of its robots (rows split[w]); ready() returns its answer."""
        self.conns[w].send(("step", actions))

    def ready(self):
        """[(w, (obs, reward, terminated, truncated, info))] of the workers whose step_async answer is waiting,
        blocking until one is; rows split[w], info as step()'s (final_obs keyed by robot index)."""
        from multiprocessing.connection import wait
        out = []
        for c in wait(self.conns):
            w = self.conns.index(c)
            o, r, te, tr, eps, fin = c.recv()
            out.append((w, (o, r, te, tr, {"episodes": eps,
                                           "final_obs": {int(self.split[w][i]): v for i, v in fin.items()}})))
        return out

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)

#!/usr/bin/env python3
"""MuJoCo reinforcement-learning environment for YuHou-00, on the robot generated from the CAD (yuhou00_cad.urdf).

    YuHou00Env        one environment, 50 Hz policy (20 x 1 ms MuJoCo steps)
    VectorYuHou00Env  several in threads

Observations and actions are defined once in yuhou00_policy_io.py and shared with yuhou00_rl_node.py, so a policy
sees the same signals and drives the joints the same way in training and on the robot:
    use_perception  64-dim observation (IMU, joints, arms, previous action, command, phase, FSR, ToF, camera
                    proxy, INA226, hip-roll NTC) and 32-dim action (20 joints + 12 adaptive controls)
    otherwise       45 (+2 phase, +4 FSR) observation and 12 leg actions
The sensors come from MuJoCo the way the bridge publishes them: IMU site, yuhou00_mujoco.foot_forces / tof_range,
servo torques through PowerModel and ThermalModel.
realism (default: on with domain_rand) adds sim_realism: torque-speed curve, gearbox friction, backlash, 10-30 ms
command latency, IMU and pot noise, and randomizes link masses, CoM, servo gains and friction every episode.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / ".git").exists() and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(HERE))
import yuhou00_gait as gait  # noqa: E402

import yuhou00_mujoco as mm  # noqa: E402

import yuhou00_policy_io as io  # noqa: E402
import sim_realism  # noqa: E402

LEG_JOINTS, ARM_JOINTS, NECK_JOINTS = io.LEG_JOINTS, io.ARM_JOINTS, io.NECK_JOINTS
ALL_20_JOINTS = LEG_JOINTS + ARM_JOINTS + NECK_JOINTS
ADAPTIVE_12_NAMES, OBS_64_NAMES, ACTION_32_NAMES = io.ADAPTIVE_12_NAMES, io.OBS_64_NAMES, io.ACTION_32_NAMES


def build_yuhou00_model():
    """YuHou-00 MuJoCo model: the twin generated from the CAD (yuhou00_cad.urdf)."""
    xml = mm.cad_mjcf()
    return mujoco.MjModel.from_xml_string(xml), xml


def slope_gravity(level=1.0):
    """Gravity of a floor sloped up to +-10 deg (times the curriculum level) about y."""
    s_rad = np.radians(np.random.uniform(-10.0, 10.0) * level)
    return [-9.81 * np.sin(s_rad), 0.0, -9.81 * np.cos(s_rad)]


def sample_command():
    """Omnidirectional command (vx, vy, wz) in units of the reference gait's speed V_REF and turn rate W_REF:
    40 % walk forward or back, 20 % walk while turning, 20 % turn in place either way, 10 % sidestep, 10 % stand."""
    u, s = np.random.rand(), np.random.choice([-1.0, 1.0])
    V, W = io.V_REF, io.W_REF
    if u < 0.40:
        return np.array([np.random.uniform(-1.0, 1.5) * V, 0.0, 0.0])
    if u < 0.60:
        return np.array([np.random.uniform(0.3, 1.2) * V, 0.0, s * np.random.uniform(0.2, 0.45) * W])
    if u < 0.80:
        return np.array([0.0, 0.0, s * np.random.uniform(0.6, 1.0) * W])
    if u < 0.90:
        return np.array([0.0, s * np.random.uniform(0.3, 0.5) * V, 0.0])
    return np.zeros(3)


def build_scene_model(n, spacing=1.0):
    """n YuHou-00 robots (names r<k>_...) on one floor, a grid `spacing` m apart."""
    xml = mm.cad_mjcf()
    scene = mujoco.MjSpec.from_string(xml)
    scene.delete(scene.body("base_link"))
    cols = int(np.ceil(np.sqrt(n)))
    for k in range(n):
        robot = mujoco.MjSpec.from_string(xml)
        robot.delete(robot.geom("floor"))
        scene.worldbody.add_frame(pos=[(k % cols) * spacing, (k // cols) * spacing, 0.0]).attach_body(
            robot.body("base_link"), f"r{k}_", "")
    return scene.compile()


class YuHou00Scene:
    """n robots in one MuJoCo model and MjData, stepped together; each robot is a YuHou00Env (own episode, reset,
    per-robot randomization). Floor friction and slope are the scene's, redrawn every max_episode_steps."""

    def __init__(self, n, **kwargs):
        self.model = build_scene_model(n)
        self.data = mujoco.MjData(self.model)
        self.envs = [YuHou00Env(model=self.model, data=self.data, prefix=f"r{k}_", **kwargs) for k in range(n)]
        self.env0, self.steps = self.envs[0], 0

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        return [e.reset() for e in self.envs]

    def step(self, actions):
        e0 = self.env0
        if e0.domain_rand and self.steps % e0.max_episode_steps == 0:
            e0.set_friction(e0.toward(0.2, 1.2, e0.default_friction))
            self.model.opt.gravity[:] = slope_gravity(e0.dr_level) if np.random.rand() < 0.30 else e0.orig_gravity
        self.steps += 1
        for e, a in zip(self.envs, actions):
            e.act(a)
        for _ in range(e0.decimation):
            for e in self.envs:
                e.substep()
            mujoco.mj_step(self.model, self.data)
        return [e.finish(a) for e, a in zip(self.envs, actions)]


class YuHou00Env:
    """Single MuJoCo RL environment for YuHou-00 locomotion with disturbance rejection."""

    def __init__(self, model=None, decimation=20, max_episode_steps=500, action_scale=io.ACTION_SCALE,
                 domain_rand=False, perturb_prob=0.0, use_residual=False, use_phase=False,
                 action_filter=io.ACTION_FILTER, obstacle_rand=False, terrain_roughness=0.0,
                 straight_line=False, target_speed=None, use_perception=False, use_fsr=None, realism=None,
                 prefix="", data=None):
        """prefix, data: one robot of a YuHou00Scene (names r<k>_..., the scene's shared MjData)."""
        self.prefix, self.shared = prefix, data is not None
        if model is None:
            self.model, _ = build_yuhou00_model()
        else:
            self.model = model

        self.data = data if self.shared else mujoco.MjData(self.model)
        self.decimation = decimation
        self.max_episode_steps = max_episode_steps
        self.action_scale = action_scale
        self.domain_rand = domain_rand
        self.dr_level = 1.0       # curriculum: 0 = nominal robot and floor, 1 = the full randomization below
        self.perturb_prob = perturb_prob
        self.use_residual = use_residual
        self.use_perception = bool(use_perception)
        self.use_fsr = bool(use_fsr) if use_fsr is not None else self.use_perception
        self.use_phase = use_phase or self.use_perception
        self.action_filter = float(action_filter)
        self.obstacle_rand = obstacle_rand
        self.terrain_roughness = float(terrain_roughness)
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

        self.action_map = io.ActionMap(action_scale, action_filter, use_residual, straight_line)
        self.control_dt = decimation * self.model.opt.timestep          # io.CONTROL_DT at the default 20
        self.power, self.thermal, self.camera = io.PowerModel(), io.ThermalModel(), io.CameraProxy()

        # Cache IDs
        m, P = self.model, prefix
        base_jnt = m.joint(P + "floating_base").id
        self.qa, self.va = int(m.jnt_qposadr[base_jnt]), int(m.jnt_dofadr[base_jnt])
        self.origin = m.qpos0[self.qa:self.qa + 3].copy()             # spawn position in the scene
        self.base_id = m.body(P + "base_link").id
        self.sole_ids = [m.body(P + s).id for s in ("l_sole", "r_sole")]
        self.all_joint_qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in gait.JOINTS])
        self.leg_joint_qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in LEG_JOINTS])
        self.leg_joint_dadr = np.array([m.jnt_dofadr[m.joint(P + j).id] for j in LEG_JOINTS])
        self.leg_act_ids = np.array([m.actuator(P + j).id for j in LEG_JOINTS])
        self.arm_6_act_ids = np.array([m.actuator(P + j).id for j in ARM_JOINTS])
        self.neck_act_ids = np.array([m.actuator(P + j).id for j in NECK_JOINTS])
        self.obs_arm_joint_qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in io.OBS_ARM_JOINTS])
        self.all_act_ids = np.array([m.actuator(P + j).id for j in gait.JOINTS])
        self.imu_site = m.site(P + "imu").id
        self.imu_sens = {n: slice(m.sensor_adr[m.sensor(P + n).id], m.sensor_adr[m.sensor(P + n).id] + 3)
                         for n in ("imu_acc", "imu_gyro")}
        self.hip_roll_act = self.leg_act_ids[list(io.HIP_ROLL)]

        # Floor geom ID for friction randomization
        try:
            self.floor_geom_id = m.geom("floor").id
            self.default_friction = float(m.geom_friction[self.floor_geom_id, 0])
        except Exception:
            self.floor_geom_id = None
            self.default_friction = 1.0

        # Nominal stand pose: the gait's start pose, CoM between the feet
        self.q_nominal = self.action_map.q_nominal.copy()

        self.leg_q_nominal = np.array([self.q_nominal[gait.JOINTS.index(j)] for j in LEG_JOINTS])
        self.arm_q_nominal = np.array([self.q_nominal[gait.JOINTS.index(j)] for j in ARM_JOINTS])
        self.neck_q_nominal = np.array([self.q_nominal[gait.JOINTS.index(j)] for j in NECK_JOINTS])
        self.nominal_height = gait.SOLE + gait.ROLL_DOWN + gait.H0   # pelvis above the floor
        self.fall_height = 0.6 * self.nominal_height

        # Physics baseline snapshots for domain randomization
        self.orig_gravity = self.model.opt.gravity.copy()
        self.orig_mass = float(self.model.body_mass[self.base_id])
        self.orig_forcerange = self.model.actuator_forcerange.copy()

        self.real = None if not (domain_rand if realism is None else realism) else sim_realism.Realism(
            m, [P + j for j in gait.JOINTS], self.all_act_ids, sim_realism.urdf_velocity(gait.URDF, gait.JOINTS),
            bodies=[b for b in range(m.nbody) if m.body(b).name.startswith(P)] if P else None)

        # Disturbance state
        self.perturb_force = np.zeros(3, dtype=np.float64)
        self.perturb_steps_left = 0

        # Runtime states
        self.step_count = 0
        self.episode_limit = self.max_episode_steps
        self.v_avg = np.zeros(3)
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.command = np.array([io.V_REF, 0.0, 0.0], dtype=np.float64)

    def toward(self, lo, hi, nominal):
        """A draw in [lo, hi], pulled toward nominal by the curriculum level."""
        return nominal + (np.random.uniform(lo, hi) - nominal) * self.dr_level

    def set_friction(self, sliding_friction):
        """Set ground contact friction coefficient."""
        if self.floor_geom_id is not None:
            self.model.geom_friction[self.floor_geom_id, 0] = float(sliding_friction)

    def apply_perturbation(self, force, duration_steps=5):
        """Apply an external force vector (Fx, Fy, Fz in Newtons) to the torso base for N steps."""
        self.perturb_force = np.asarray(force, dtype=np.float64)
        self.perturb_steps_left = int(duration_steps)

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

        if self.real:
            self.real.randomize(self.model, self.domain_rand, self.dr_level)

        # Domain randomization: randomize friction, drop height, and tilt impact
        L = self.dr_level
        if self.domain_rand:
            if not self.shared:          # floor and gravity are the scene's: YuHou00Scene draws them
                self.set_friction(self.toward(0.2, 1.2, self.default_friction))
            if height_offset == 0.0 and tilt_angle is None and np.random.rand() < 0.45:
                height_offset = np.random.uniform(0.01, 0.06) * L
                rand_pitch = np.random.uniform(-0.20, 0.20) * L
                rand_roll = np.random.uniform(-0.20, 0.20) * L
                tilt_angle = (rand_pitch, rand_roll)

            # Slope incline domain randomization (up to +-10 deg)
            if not self.shared:
                self.model.opt.gravity[:] = slope_gravity(L) if np.random.rand() < 0.30 else self.orig_gravity

            # Base payload mass domain randomization (+0.05 to +0.25 kg)
            if np.random.rand() < 0.30:
                self.model.body_mass[self.base_id] = self.orig_mass + np.random.uniform(0.05, 0.25) * L
            else:
                self.model.body_mass[self.base_id] = self.orig_mass

            # Actuator torque sag domain randomization (75% to 100%)
            if np.random.rand() < 0.25:
                self.model.actuator_forcerange[self.all_act_ids] = \
                    self.orig_forcerange[self.all_act_ids] * self.toward(0.75, 1.0, 1.0)
            else:
                self.model.actuator_forcerange[self.all_act_ids] = self.orig_forcerange[self.all_act_ids]

            # Non-flat terrain roughness (micro-bumps & cracks)
            if np.random.rand() < 0.45:
                self.terrain_roughness = float(np.random.uniform(0.004, 0.014)) * L
            else:
                self.terrain_roughness = 0.0

            # Obstacle hurdle crossings
            self.obstacle_active = bool(np.random.rand() < 0.45 * L)
        else:
            if not self.shared:
                self.set_friction(self.default_friction)
                self.model.opt.gravity[:] = self.orig_gravity
            self.model.body_mass[self.base_id] = self.orig_mass
            self.model.actuator_forcerange[self.all_act_ids] = self.orig_forcerange[self.all_act_ids]
            self.obstacle_active = self.obstacle_rand

        # Set joint positions with small noise
        noise = (np.random.rand(len(gait.JOINTS)) - 0.5) * 0.02
        q = self.q_nominal + noise
        self.data.qpos[self.all_joint_qadr] = q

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
        self.action_map.reset()
        self.camera.reset()
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        if self.domain_rand:      # battery charge, room temperature, servos already warm from a previous run
            self.power.batt_v = float(self.toward(7.2, 8.3, io.BATT_V))
            self.thermal.reset(np.random.uniform(25.0, 35.0), np.random.uniform(0.0, 25.0, 2))
        else:
            self.power.batt_v = io.BATT_V
            self.thermal.reset()

        if command is None:
            if getattr(self, "straight_line", False):
                sp = self.target_speed if self.target_speed is not None else io.V_REF
                # Forward and (25% with domain randomization) backward, around the reference gait's speed
                if self.domain_rand and np.random.rand() < 0.25 * L:
                    vx_sample = float(np.random.uniform(-1.0, -0.5) * io.V_REF)
                else:
                    vx_sample = float(np.random.uniform(0.75, 1.25) * sp)
                self.command = np.array([
                    vx_sample,
                    0.0,
                    0.0,
                ], dtype=np.float64)
            else:
                self.command = sample_command()
        else:
            self.command = np.asarray(command, dtype=np.float64).copy()

        return self._get_obs()

    def _get_obs(self):
        """Observation from the simulated sensors, assembled by yuhou00_policy_io like on the robot."""
        d = self.data
        gravity = d.site_xmat[self.imu_site].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        gyro = d.sensordata[self.imu_sens["imu_gyro"]]
        leg_q_err = d.qpos[self.leg_joint_qadr] - self.leg_q_nominal
        leg_dq = d.qvel[self.leg_joint_dadr]
        if self.real:
            gravity, gyro, q, leg_dq = self.real.sense(gravity, gyro, d.qpos[self.leg_joint_qadr], self.control_dt)
            leg_q_err = q - self.leg_q_nominal
        t = self.step_count * self.control_dt
        if self.use_perception:
            tof = mm.tof_range(self.model, d, prefix=self.prefix)
            bus_v, current = self.power.read(d.actuator_force[self.all_act_ids])
            return io.obs64(gravity, gyro, d.sensordata[self.imu_sens["imu_acc"]][2], leg_q_err, leg_dq,
                            d.qpos[self.obs_arm_joint_qadr], self.prev_action[:12], self.command, t,
                            mm.foot_forces(self.model, d, self.prefix), tof, self.camera(tof), bus_v, current,
                            self.thermal.temps)
        obs = [gravity, gyro, leg_q_err, leg_dq, self.prev_action[:12], self.command]
        if self.use_phase:
            obs.append(io.phase_vec(t))
        if self.use_fsr:
            obs.append(io.fsr_vec(mm.foot_forces(self.model, d, self.prefix)))
        return np.concatenate(obs).astype(np.float32)

    def step(self, action):
        """Execute one RL control step (decimated physics substeps)."""
        self.act(action)
        for _ in range(self.decimation):
            self.substep()
            mujoco.mj_step(self.model, self.data)
        return self.finish(action)

    def substep(self):
        if self.real:
            self.real.substep(self.model, self.data)

    def act(self, action):
        """Before the physics: disturbances and the joint targets of this control step."""
        raw_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # Random kick disturbance during training
        if self.domain_rand and self.perturb_prob > 0.0 and self.perturb_steps_left == 0:
            if np.random.rand() < self.perturb_prob:
                angle = np.random.uniform(0, 2 * np.pi)
                mag = np.random.uniform(1.0, 7.5) * self.dr_level
                self.perturb_force = np.array([mag * np.cos(angle), mag * np.sin(angle), 0.0])
                self.perturb_steps_left = np.random.randint(2, 5)

        # Apply perturbation force if active
        if self.perturb_steps_left > 0:
            self.data.xfrc_applied[self.base_id, :3] = self.perturb_force
            self.perturb_steps_left -= 1
        else:
            self.data.xfrc_applied[self.base_id, :3] = 0.0

        # Non-flat uneven terrain & obstacle hurdle domain randomization
        if self.domain_rand or self.obstacle_rand or self.terrain_roughness > 0.0:
            if self.terrain_roughness > 0.0 and (self.step_count % 6 == 0):
                z_jitter = float(np.random.uniform(-self.terrain_roughness, self.terrain_roughness))
                self.data.qpos[self.qa + 2] = max(self.fall_height, self.data.qpos[self.qa + 2] + z_jitter)

            if getattr(self, "obstacle_active", False) and (self.step_count % 25 == 12):
                l_z = self.data.xpos[self.sole_ids[0]][2]
                r_z = self.data.xpos[self.sole_ids[1]][2]
                swing_z = max(l_z, r_z)
                hurdle_h = float(np.random.uniform(0.010, 0.018))
                if swing_z < hurdle_h:
                    self.data.xfrc_applied[self.base_id, 0] -= float(np.random.uniform(1.0, 2.5))
                    self.data.qpos[self.qa + 2] += 0.005

        # 20 joint targets: the same mapping yuhou00_rl_node.py uses on the robot
        full_ctrl = self.action_map(raw_action, self.step_count * self.control_dt, self.command)

        if self.real:
            self.real.command(self.data.time, full_ctrl)
        else:
            self.data.ctrl[self.all_act_ids] = full_ctrl
        self.raw_action = raw_action

    def finish(self, action):
        """After the physics: sensors, reward, termination."""
        raw_action = self.raw_action
        self.thermal.step(self.decimation * self.model.opt.timestep, self.data.actuator_force[self.hip_roll_act],
                          io.STALL_NM[[gait.JOINTS.index("l_hip_roll"), gait.JOINTS.index("r_hip_roll")]])

        self.step_count += 1
        self.prev_action = raw_action.copy()

        obs = self._get_obs()

        base_z = self.data.xpos[self.base_id][2]
        r_mat = self.data.xmat[self.base_id].reshape(3, 3)
        proj_gravity_z = (r_mat.T @ np.array([0.0, 0.0, -1.0]))[2]

        # Termination: fallen or severe pitch/roll (> 75 deg)
        terminated = bool((base_z < self.fall_height) or (proj_gravity_z > -0.25))
        truncated = bool(self.step_count >= self.episode_limit)

        action_arr = np.asarray(action, dtype=np.float64)
        reward = self._compute_reward(action_arr, terminated=terminated)

        self.prev_action = action.copy()

        info = {
            "base_z": base_z,
            "forward_vel": self.data.qvel[self.va],
            "step_count": self.step_count,
            "proj_gravity_z": proj_gravity_z,
        }
        return obs, reward, terminated, truncated, info

    def _compute_reward(self, action, terminated=False):
        """Locomotion reward function with robust perturbation recovery."""
        if terminated:
            return -5.0

        r_mat = self.data.xmat[self.base_id].reshape(3, 3)
        v_world = self.data.qvel[self.va:self.va + 3]
        v_base = r_mat.T @ v_world
        omega_base = r_mat.T @ self.data.qvel[self.va + 3:self.va + 6]
        # Tracking scores the velocity averaged over about one step (time constant T_STEP): the quasi-static gait's
        # pelvis surges and stops within each step, so the instantaneous speed says little about the walk
        self.v_avg += (np.array([v_base[0], v_base[1], omega_base[2]]) - self.v_avg) * \
            min(1.0, self.control_dt / gait.T_STEP)
        vx_avg, vy_avg, wz_avg = self.v_avg

        # Speeds are scored in units of the reference gait's own speed and turn rate (io.V_REF, io.W_REF):
        # the CAD robot walks quasi-statically, about 9 mm/s.
        # 1. Forward/Backward velocity tracking with directional progress bonus
        cmd_vx = float(self.command[0])
        # kernels 1 V_REF / 1 W_REF wide: at 0.5 wide a wrong-way turn and a slightly-less-wrong one both scored
        # ~0.02, leaving no gradient toward the command
        r_vel_tracking = float(np.exp(-((vx_avg - cmd_vx) / io.V_REF) ** 2))
        if abs(cmd_vx) > 0.2 * io.V_REF:
            direction_sign = np.sign(cmd_vx)
            progress = (vx_avg * direction_sign) / abs(cmd_vx)
            r_vel_forward = float(np.clip(progress, -0.5, 1.0))   # 1.5 paid overshoot: policy ran 1.6x the command
        else:
            r_vel_forward = float(-abs(vx_avg) / io.V_REF)
        r_lin_vel = 2.5 * r_vel_tracking + 1.2 * r_vel_forward

        # 2. Angular yaw rate tracking
        r_ang_vel = np.exp(-((wz_avg - self.command[2]) / io.W_REF) ** 2)

        # 3. Upright posture reward & adaptive roll/pitch lean (Direction 2)
        theta_roll = float(np.arctan2(r_mat[2, 1], r_mat[2, 2]))
        theta_pitch = float(np.arctan2(-r_mat[2, 0], np.sqrt(r_mat[2, 1] ** 2 + r_mat[2, 2] ** 2)))

        # Pitch: lean into a slope (no speed lean: the gait is quasi-static). Roll: follow the reference
        # gait's planned pelvis roll toward the loaded foot (yuhou00_gait LEAN) when residual, else stay level.
        g_x = -self.model.opt.gravity[0]
        g_z = -self.model.opt.gravity[2]
        pitch_err = theta_pitch - float(np.arctan2(g_x, g_z))
        roll_err = theta_roll - (self.action_map.ref_roll if self.use_residual else 0.0)

        p_roll_tilt = -0.50 * (roll_err ** 2)
        p_roll_vel = -0.05 * (omega_base[0] ** 2)
        p_pitch_tilt = -0.40 * (pitch_err ** 2)
        p_pitch_vel = -0.05 * (omega_base[1] ** 2)
        r_upright = float(np.exp(-(pitch_err ** 2 + roll_err ** 2) / 0.025))

        # 4. Straight-line tracking penalty (lock y = 0 and yaw = 0 unless turning/strafing)
        base_y = float(self.data.xpos[self.base_id][1] - self.origin[1])
        base_yaw = float(np.arctan2(r_mat[1, 0], r_mat[0, 0]))
        if (getattr(self, "straight_line", False) or abs(self.command[2]) < 0.1 * io.W_REF) and \
                abs(self.command[1]) < 0.2 * io.V_REF:
            p_straight_y = -3.5 * (base_y ** 2)
            p_straight_yaw = -1.2 * (base_yaw ** 2)
        else:
            p_straight_y = 0.0
            p_straight_yaw = 0.0

        # 5. Height maintenance (the gait crouches toward H0_LEANED in single support)
        base_z = self.data.xpos[self.base_id][2]
        r_height = np.exp(-((base_z - self.nominal_height) ** 2) / 0.002)

        # 6. Lateral velocity handling (allow side-strafing if commanded)
        if abs(self.command[1]) > 0.2 * io.V_REF:
            r_lat_vel = float(np.exp(-((vy_avg - self.command[1]) / io.V_REF) ** 2))
            p_lateral_vel = 1.0 * r_lat_vel
        else:
            # bounded: the gait's own weight shift sways the pelvis ~3 V_REF sideways, and an unbounded square
            # of a fall's ~0.3 m/s (-200 a step) made dying early pay more than the -5 termination
            p_lateral_vel = -0.5 * (1.0 - np.exp(-(v_base[1] / (3.0 * io.V_REF)) ** 2))

        p_action_rate = -0.08 * np.sum((action - self.prev_action) ** 2)
        p_action_mag = -0.05 * np.sum(action ** 2)

        # 7. Alive bonus
        r_alive = 1.0

        # 8. Obstacle Clearance & Dynamic Swing Flight Reward
        l_sole_z = self.data.xpos[self.sole_ids[0]][2]
        r_sole_z = self.data.xpos[self.sole_ids[1]][2]
        swing_h = max(l_sole_z, r_sole_z)
        r_clearance = np.clip((swing_h - 0.5 * gait.LIFT) / (0.5 * gait.LIFT), 0.0, 1.0)

        total_reward = (
            1.5 * r_lin_vel +
            0.8 * r_ang_vel +
            1.5 * r_upright +
            1.0 * r_height +
            0.4 * r_clearance +
            r_alive +
            p_lateral_vel +
            p_action_rate +
            p_action_mag +
            p_roll_tilt +
            p_roll_vel +
            p_pitch_tilt +
            p_pitch_vel +
            p_straight_y +
            p_straight_yaw
        )
        return float(total_reward)


class VectorYuHou00Env:
    """Vectorized parallel wrapper running num_envs in parallel threads."""

    def __init__(self, num_envs=16, decimation=20, max_episode_steps=500,
                 domain_rand=False, perturb_prob=0.0, use_residual=False, use_phase=False,
                 action_filter=io.ACTION_FILTER, obstacle_rand=False, terrain_roughness=0.0,
                 straight_line=False, target_speed=None, use_perception=False):
        self.num_envs = num_envs
        _, xml = build_yuhou00_model()
        self.envs = [
            YuHou00Env(
                model=mujoco.MjModel.from_xml_string(xml),
                decimation=decimation,
                max_episode_steps=max_episode_steps,
                domain_rand=domain_rand,
                perturb_prob=perturb_prob,
                use_residual=use_residual,
                use_phase=use_phase,
                action_filter=action_filter,
                obstacle_rand=obstacle_rand,
                terrain_roughness=terrain_roughness,
                straight_line=straight_line,
                target_speed=target_speed,
                use_perception=use_perception,
            )
            for _ in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)
        self.obs_dim = self.envs[0].obs_dim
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


def reference_table(steps, dt):
    """Path of the reference gait tabulated for every command mode over an episode, built (in parallel) the first
    time: workers preload it instead of each spending ~90 s of CPU on the gait's FK/IK. Keyed on the gait,
    policy I/O and URDF contents, so a changed gait builds a new table."""
    import hashlib
    from concurrent.futures import ProcessPoolExecutor
    h = hashlib.sha1()
    for f in (Path(gait.__file__), Path(io.__file__), Path(gait.URDF)):
        h.update(f.read_bytes())
    h.update(f"{steps} {dt}".encode())
    path = REPO / "software" / "ai" / "runs" / "cache" / f"reference_{h.hexdigest()[:12]}.npz"
    if not path.exists():
        modes = io.reference_modes()
        with ProcessPoolExecutor() as pool:
            rows = list(pool.map(io.reference_rows, modes, [steps] * len(modes), [dt] * len(modes)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, modes=np.array([str(m) for m in modes]), base=np.stack([r[0] for r in rows]),
                 roll=np.stack([r[1] for r in rows]), dt=dt)
    return path


def _load_reference_table(path):
    t = np.load(path)
    modes = [m if m.startswith("turn") else float(m) for m in t["modes"]]
    io.preload_reference(modes, float(t["dt"]), t["base"], t["roll"])


def _worker(conn, n, kwargs, seed, robots_per_env=1, table=None):
    """Process hosting n robots, robots_per_env to a scene; answers ("reset" | "step", actions) with stacked
    results, robot by robot."""
    np.random.seed(seed)
    if table:
        _load_reference_table(table)
    if robots_per_env > 1:
        scenes = [YuHou00Scene(len(c), **kwargs) for c in np.array_split(np.arange(n), -(-n // robots_per_env))]
        envs = [e for sc in scenes for e in sc.envs]
    else:
        _, xml = build_yuhou00_model()
        envs = [YuHou00Env(model=mujoco.MjModel.from_xml_string(xml), **kwargs) for _ in range(n)]
        scenes = None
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
                e.dr_level = float(data)
        elif cmd == "step":
            if scenes:
                res, k = [], 0
                for sc in scenes:
                    res += sc.step(data[k:k + len(sc.envs)])
                    k += len(sc.envs)
            else:
                res = [e.step(a) for e, a in zip(envs, data)]
            out, episodes, finals = [], [], {}
            for i, (e, (o, r, te, tr, _)) in enumerate(zip(envs, res)):
                ret[i] += r
                length[i] += 1
                if te or tr:
                    episodes.append((ret[i], length[i], te))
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


class SubprocVectorYuHou00Env:
    """num_envs robots spread over worker processes, robots_per_env of them to a MuJoCo scene (processes, not
    threads: threads stall on the Python gait and sensor code). Every robot's experience lands in one batch.
    step() auto-resets finished robots; its info holds the finished episodes' (return, length, terminated) and the
    last observation of each robot cut by the time limit (final_obs: index -> obs), to bootstrap its value."""

    def __init__(self, num_envs=16, num_workers=8, seed=0, robots_per_env=1, **kwargs):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        num_workers = min(num_workers, num_envs)
        probe = YuHou00Env(**{k: v for k, v in kwargs.items() if k != "model"})
        table = reference_table(probe.max_episode_steps, probe.control_dt) if probe.use_residual else None
        self.split = np.array_split(np.arange(num_envs), num_workers)
        self.conns, self.procs = [], []
        for w, idx in enumerate(self.split):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, len(idx), kwargs, seed + w, robots_per_env, table), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.num_envs, self.obs_dim, self.act_dim = num_envs, probe.obs_dim, probe.act_dim

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def set_dr_level(self, level):
        """Domain-randomization curriculum level in [0, 1] for every robot (takes effect at their next reset)."""
        for c in self.conns:
            c.send(("level", level))

    def step(self, actions):
        for c, idx in zip(self.conns, self.split):
            c.send(("step", actions[idx]))
        res = [c.recv() for c in self.conns]
        info = {"episodes": [ep for r in res for ep in r[4]],
                "final_obs": {int(idx[i]): o for r, idx in zip(res, self.split) for i, o in r[5].items()}}
        return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                np.concatenate([r[2] for r in res]), np.concatenate([r[3] for r in res]), info)

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)

#!/usr/bin/env python3
"""What a YuHou locomotion policy sees and what its outputs do: one definition for training (yuhou_rl_env.py, in
MuJoCo) and deployment (yuhou_rl_node.py, on ROS 2). numpy only, no MuJoCo, no ROS.

    Signals -> obs64()                   the 64-dim observation, from raw sensor values in SI units
    ActionMap                            the 32-dim action -> 20 joint targets (filter, residual on the gait)
    PowerModel, ThermalModel             INA226 bus voltage / current and hip-roll NTC case temperatures,
                                         computed from servo torque (the same signals the real sensors measure)

Anything here that is not a measurement is an estimate marked as such; the P0 bench replaces it.
"""
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import yuhou_gait as gait

LEG_JOINTS = [
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle_pitch", "r_ankle_roll"]
ARM_JOINTS = ["l_shoulder_pitch", "l_shoulder_roll", "l_elbow", "r_shoulder_pitch", "r_shoulder_roll", "r_elbow"]
NECK_JOINTS = ["neck_yaw", "head_pitch"]
OBS_ARM_JOINTS = ["l_shoulder_pitch", "l_elbow", "r_shoulder_pitch", "r_elbow"]
ADAPTIVE_12_NAMES = [
    "backlash_comp_l_hip", "backlash_comp_r_hip", "backlash_comp_l_ankle", "backlash_comp_r_ankle",
    "filter_alpha_legs", "filter_alpha_arms", "gait_cadence_scale", "step_clearance_lift",
    "pelvis_height_offset", "torso_lean_pitch", "max_torque_compliance", "camera_gimbal_gain"]
ACTION_32_NAMES = LEG_JOINTS + ARM_JOINTS + NECK_JOINTS + ADAPTIVE_12_NAMES
OBS_64_NAMES = (
    ["imu_gravity_x", "imu_gravity_y", "imu_gravity_z", "imu_gyro_roll", "imu_gyro_pitch", "imu_gyro_yaw",
     "imu_accel_z_impact"]
    + [f"{j}_err" for j in LEG_JOINTS] + [f"{j}_vel" for j in LEG_JOINTS]
    + [f"{j}_cmd" for j in OBS_ARM_JOINTS] + [f"prev_action_{i}" for i in range(12)]
    + ["cmd_vel_vx", "cmd_vel_vy", "cmd_vel_yaw_rate", "gait_phase_sin", "gait_phase_cos",
       "fsr_left_heel", "fsr_left_toe", "fsr_right_heel", "fsr_right_toe", "tof_distance_obstacle",
       "cam_target_detected", "cam_target_angle_x", "cam_target_distance",
       "reserved_0", "reserved_1", "reserved_2", "reserved_3"])
assert len(OBS_64_NAMES) == 64 and len(ACTION_32_NAMES) == 32
# The arm servos have no pot wired (the mux carries the 12 leg pots and 4 FSRs): the actor sees the arm targets it
# sent. INA226 and NTC readings are not trusted yet (models unverified, no voltage -> torque in the twin): the four
# reserved channels read 0 for the actor, the critic gets the modelled values (power_vec).

CONTROL_DT = 0.02                     # s: policy period (50 Hz) in training and on the robot
ACTION_SCALE, ACTION_FILTER = 0.08, 0.60   # rad per unit action, EMA weight of the previous action
STAND_BAND, AMP_RAMP_S = 0.1, 0.5   # the reference gait's amplitude: smoothstep(|cmd| / STAND_BAND), slew 1 / 0.5 s
ROBOT_TAG = "yuhou_cad"               # written into every ONNX policy; the node refuses policies without it
PHASE_PERIOD = 2 * gait.T_STEP        # s: one gait cycle (two steps) of the reference gait
V_REF = gait.STEP / gait.T_STEP       # m/s: forward speed of the reference gait (quasi-static, slow)
W_REF = gait.TURN / (2 * (gait.T_SHIFT + gait.T_SWING * gait.T_TURN + gait.T_SETTLE))   # rad/s: its turning rate
TOF_MAX = 2.0                         # m: VL53L0X range used for normalisation
# Which reference gait the residual policy rides on, one per process (set_gait; the ONNX metadata "gait" selects it):
# "quasi" yuhou_gait (default), "dynamic" software/ai/sim/dyngait. CMD_RANGE: sample_command's ranges in V_REF.
GAIT, _DG = "quasi", None
CMD_RANGE = {"fwd": (-1.0, 1.5), "walk_vx": (0.3, 1.2), "side": (0.3, 0.5)}
DYN_GRID = np.array([0.01, 0.005, 0.04])     # m/s, m/s, rad/s: the dynamic gait's command steps (4, 7, 7 % of range)
HIP_ROLL = (LEG_JOINTS.index("l_hip_roll"), LEG_JOINTS.index("r_hip_roll"))
STALL_NM = np.array([gait.MODEL.joints[j]["effort"] for j in gait.JOINTS])   # URDF effort = catalogue stall

# ------------------------------------------------------------------ electrical and thermal models (estimates)
# stall current at 6 V per servo (hardware.py: DS3218 2.5, HPS-4518SG 4.7, MG92B 1.2, MG90S 0.95, SG90 0.75)
STALL_A = {"hip_yaw": 1.2, "shoulder_pitch": 0.95, "hip_roll": 4.7, "hip_pitch": 2.5, "knee": 4.7,
           "ankle_pitch": 2.5, "ankle_roll": 2.5}     # every other joint: SG90
STALL_A_PER_NM = np.array([STALL_A.get(j[2:], 0.75) for j in gait.JOINTS]) / STALL_NM   # A per N.m, per joint
IDLE_A = 0.01                   # A per servo holding no load
SERVO_V, LOGIC_A = 6.0, 0.55    # servo rail (UBEC out) and Radxa + STM32 + sensors from the battery side
UBEC_EFF = 0.9
BATT_V, BATT_R = 7.6, 0.08      # 2S LiPo open-circuit voltage at mid charge, internal + wiring resistance (ohm)
V_LO, V_HI, I_FULL = 6.8, 8.4, 10.0   # normalisation of the INA226 readings
P_STALL_W = SERVO_V * 0.85      # copper loss at stall (all electrical power to heat)
R_TH, TAU_TH = 25.0, 300.0      # K/W case to ambient, s thermal time constant of a micro servo (P0)
T_AMB, T_MAX = 30.0, 85.0       # deg C ambient default, normalisation


@dataclass
class PowerModel:
    """INA226 on the servo rail: total servo current from torque, battery voltage sag from that load."""
    batt_v: float = BATT_V

    def read(self, efforts):
        i_servo = float(np.sum(IDLE_A + STALL_A_PER_NM * np.abs(efforts)))
        i_batt = i_servo * SERVO_V / (self.batt_v * UBEC_EFF) + LOGIC_A
        return self.batt_v - BATT_R * i_batt, i_servo


@dataclass
class ThermalModel:
    """Case temperature of the two hip-roll servos: copper loss (torque / stall)^2 * P_STALL, first-order lag."""
    ambient: float = T_AMB
    temps: np.ndarray = field(default_factory=lambda: np.full(2, T_AMB))

    def reset(self, ambient=T_AMB, preheat=(0.0, 0.0)):
        self.ambient = float(ambient)
        self.temps = self.ambient + np.asarray(preheat, float)

    def step(self, dt, hip_roll_efforts, hip_roll_stall):
        p = P_STALL_W * (np.asarray(hip_roll_efforts) / np.asarray(hip_roll_stall)) ** 2
        steady = self.ambient + R_TH * p
        self.temps = steady + (self.temps - steady) * math.exp(-dt / TAU_TH)
        return self.temps


class CameraProxy:
    """Stand-in for the camera detector until one exists: 'target ahead' when the ToF sees something closer
    than 0.8 m, debounced by a leaky integrator. Same on the robot and in training."""

    def __init__(self):
        self.prob = 0.0

    def reset(self):
        self.prob = 0.0

    def __call__(self, tof_m):
        self.prob = min(1.0, self.prob + 0.25) if tof_m < 0.4 * TOF_MAX else max(0.0, self.prob - 0.05)
        return np.array([self.prob, 0.0, min(tof_m / 3.0, 1.0)], dtype=np.float32)


def phase_vec(t):
    ph = (t % PHASE_PERIOD) / PHASE_PERIOD
    return np.array([math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)], dtype=np.float32)


def fsr_vec(forces_n):
    """FSR402 heel / toe forces (N) through the conditioning sigmoid."""
    return (1.0 / (1.0 + np.exp(-0.8 * (np.asarray(forces_n, float) - 2.5)))).astype(np.float32)


def tof_val(range_m, gravity_z):
    """ToF range compensated for body pitch, normalised to [0, 1]."""
    return np.float32(np.clip(range_m * float(np.clip(-gravity_z, 0.7, 1.0)) / TOF_MAX, 0.0, 1.0))


def accel_impact(acc_z):
    """Heel-strike shock from the accelerometer's specific force along the IMU z axis (m/s^2)."""
    return np.float32(np.clip(acc_z / 9.81 - 1.0, -1.0, 3.0) / 3.0)


def obs64(gravity, gyro, acc_z, leg_q_err, leg_dq, arm_cmd, prev_leg_action, command, t, foot_forces, tof_m, cam):
    return np.concatenate([
        gravity, gyro, [accel_impact(acc_z)], leg_q_err, leg_dq, arm_cmd, prev_leg_action, command, phase_vec(t),
        fsr_vec(foot_forces), [tof_val(tof_m, gravity[2])], cam, np.zeros(4)]).astype(np.float32)


def power_vec(bus_v, current_a, hip_temps):
    """Bus voltage, load current and hip-roll servo temperatures, normalised (the critic's, see OBS_64_NAMES)."""
    return np.concatenate([[(bus_v - V_LO) / (V_HI - V_LO), current_a / I_FULL], np.asarray(hip_temps) / T_MAX])


# ------------------------------------------------------------------ actions
def _gait_mode(command, straight_line=False):
    """Which reference the command selects: "turn" (left), "turn_r" (right: the left turn mirrored), or the stride
    in m from the commanded speed (2 mm steps, CAD reach; 0 walks in place). straight_line: kept for the ONNX
    metadata, the reference is the same."""
    if GAIT == "dynamic":         # the clipped command on a grid (cache key: ~200 modes cover sample_command)
        return ("dyn",) + tuple(float(x) for x in np.round(clip_command(command) / DYN_GRID) * DYN_GRID)
    vx, _, wz = (float(c) for c in command)
    if abs(wz) > 0.5 * W_REF and abs(vx) < 0.25 * V_REF:
        return "turn" if wz > 0 else "turn_r"
    return round(float(np.clip(vx * gait.T_STEP, -gait.STEP, 1.5 * gait.STEP)) / 0.002) * 0.002


def mirror(q):
    """Leg pose mirrored left <-> right (about the sagittal plane): sides swap, yaw and roll change sign. Checked:
    the walk's second half-cycle is the mirror of its first within 0.002 rad."""
    return {j: q[("r" if j[0] == "l" else "l") + j[1:]] * (-1.0 if j.endswith(("yaw", "roll")) else 1.0)
            for j in LEG_JOINTS}


# Left <-> right mirror of whole observation / action vectors (train_yuhou_ppo --symmetry). The walk's mirror is
# itself half a cycle later (its clock turns by pi) once past its two starting steps; a turn's is the other turn.
WALK_STEADY_S = 2 * gait.T_STEP       # s: walk_continuous is periodic from here
_MIRROR_FLIP = {"imu_gravity_y", "cmd_vel_vy", "cmd_vel_yaw_rate", "cam_target_angle_x", "base_vy", "push_y"}
_QUASI = dict(PHASE_PERIOD=PHASE_PERIOD, V_REF=V_REF, W_REF=W_REF, WALK_STEADY_S=WALK_STEADY_S, CMD_RANGE=CMD_RANGE)
_BACKLASH = dict(zip(ADAPTIVE_12_NAMES[:4], [LEG_JOINTS[i] for i in (1, 7, 4, 10)]))   # the joint each pre-tensions


def set_gait(name):
    """Switch this process to the "quasi" or "dynamic" reference gait: _reference, the clock (PHASE_PERIOD), V_REF /
    W_REF, CMD_RANGE and WALK_STEADY_S. The dynamic gait's mirror is itself one step (half a cycle) later, turns
    and sidesteps included, from its third step on (checked: within 0.002 rad from t_lead + 3 steps)."""
    global GAIT, _DG
    if name == "dynamic":
        if _DG is None:       # software/ai/sim/dyngait in the repo this file sits in
            d = [p / "software/ai/sim/dyngait" for p in Path(__file__).resolve().parents]
            d = [x for x in d if (x / "yuhou_dyngait.py").is_file()]
            if not d:
                raise ImportError("the dynamic gait needs software/ai/sim/dyngait/yuhou_dyngait.py of the repo")
            sys.path.insert(0, str(d[0]))
            import yuhou_dyngait
            _DG = yuhou_dyngait
        g, v = _DG.GAIT, _DG.V_MAX
        globals().update(PHASE_PERIOD=g.period, V_REF=v, W_REF=g.turn_max / g.T, WALK_STEADY_S=g.t_lead + 3 * g.T,
                         CMD_RANGE={"fwd": (-0.5, 1.0), "walk_vx": (0.3, 1.0), "side": (0.15, g.side_max / g.T / v)})
    elif name == "quasi":
        globals().update(_QUASI)
    else:
        raise ValueError(f"unknown gait {name!r}")
    GAIT = name


def speed_scale():
    """(V_REF, V_REF, W_REF): command units of the active gait."""
    return np.array([V_REF, V_REF, W_REF])


def clip_command(command):
    """The command inside the active gait's envelope (the dynamic gait's step and turn limits; quasi: as is)."""
    return np.array(_DG.GAIT.clip(command)) if GAIT == "dynamic" else np.asarray(command, float)


def obs_names(obs_dim):
    """Channel names of each layout the env builds: 64 = OBS_64_NAMES; 45 / 47 / 49 / 51 leave out the impact, arm,
    ToF, camera and reserved channels and add the clock (47, 51) and the FSRs (49, 51)."""
    drop = ["imu_accel", "_cmd", "tof", "cam_", "reserved"] + ["gait_phase"] * (obs_dim in (45, 49)) + \
        ["fsr"] * (obs_dim < 49)
    names = list(OBS_64_NAMES) if obs_dim == 64 else [n for n in OBS_64_NAMES if not any(d in n for d in drop)]
    assert len(names) == obs_dim, obs_dim
    return names


def _other_side(n):
    if n.startswith("prev_action_"):
        return f"prev_action_{LEG_JOINTS.index(_other_side(LEG_JOINTS[int(n[12:])]))}"
    for a, b in (("l_", "r_"), ("r_", "l_")):
        if n.startswith(a) or f"_{a}" in n:
            return b + n[2:] if n.startswith(a) else n.replace(f"_{a}", f"_{b}")
    return n.replace("left", "@").replace("right", "left").replace("@", "right")


def mirror_maps(names):
    """Index and sign arrays, x[idx] * sign = x mirrored about the sagittal plane: sides swap; y components, roll
    and yaw (joints, gyro, command) change sign, like mirror(). The clock is the caller's (see WALK_STEADY_S)."""
    joint = [LEG_JOINTS[int(n[12:])] if n.startswith("prev_action_") else
             _BACKLASH.get(n, n[:-4] if n.endswith(("_err", "_vel", "_cmd")) else n) for n in names]
    idx = np.array([names.index(_other_side(n)) for n in names])
    sign = np.array([-1.0 if j.endswith(("yaw", "roll")) or n in _MIRROR_FLIP else 1.0 for n, j in zip(names, joint)])
    return idx, sign.astype(np.float32)


_REF = {}      # (t, mode) -> (legs, pelvis roll, arms or None); training revisits the same 50 Hz times every episode


_TABLE = None      # preload_reference's: (mode -> row, dt, steps, base, roll, arm or None)


def _reference(t, mode):
    """Leg commands, planned pelvis roll and arm commands (dynamic gait: its arm swing; quasi: None) at t, cached
    (in training: read from the table preload_reference keeps)."""
    if _TABLE is not None:
        k = _TABLE[0].get(mode)
        if k is not None:
            i = int(round(t / _TABLE[1]))
            if 0 <= i < _TABLE[2] and round(float(i * _TABLE[1]), 6) == t:      # the time a table row was made for
                return _TABLE[3][k, i], float(_TABLE[4][k, i]), None if _TABLE[5] is None else _TABLE[5][k, i]
    hit = _REF.get((t, mode))
    if hit is None:
        if len(_REF) >= 200_000:          # the robot node's times never repeat: keep the cache bounded
            _REF.clear()
        if isinstance(mode, tuple):
            q = _DG.targets(t, mode[1:])
            arm = np.array([q[j] for j in ARM_JOINTS])
            arm.flags.writeable = False
        else:
            arm = None
            q = gait.turn(t) if mode == "turn" else mirror(gait.turn(t)) if mode == "turn_r" else \
                gait.walk_continuous(t, step_len=mode)
        base = np.array([q[j] for j in LEG_JOINTS])
        base.flags.writeable = False
        hit = _REF[(t, mode)] = (base, pelvis_roll(dict(zip(LEG_JOINTS, base))), arm)
    return hit


def reference_modes():
    """Every mode a command can select: both turns and each stride _gait_mode can return."""
    lo, hi = round(-gait.STEP / 0.002), round(1.5 * gait.STEP / 0.002)
    return ["turn", "turn_r"] + [k * 0.002 for k in range(lo, hi + 1)]


def reference_rows(mode, steps, dt):
    """The reference at steps x dt (rounded like reference()): leg commands (steps, 12), pelvis roll (steps,) and arm
    commands (steps, 6; quasi: None)."""
    rows = [_reference(round(float(i * dt), 6), mode) for i in range(steps)]
    arm = None if rows[0][2] is None else np.array([r[2] for r in rows])
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), arm


def preload_reference(modes, dt, base, roll, arm=None):
    """Read the reference from a table of reference_rows for each mode (arm: the dynamic gait's, else None): row i of
    a mode is time round(i * dt, 6), returned as read-only views (the dynamic table: 21 MB as arrays, 129 MB as
    143,500 cache entries)."""
    global _TABLE
    base, roll, arm = (None if x is None else np.asarray(x, float) for x in (base, roll, arm))
    for x in (base, roll, arm):
        if x is not None:
            x.flags.writeable = False
    _TABLE = ({m: k for k, m in enumerate(modes)}, float(dt), base.shape[1], base, roll, arm)


def reference(t, command, straight_line=False):
    """Leg joint commands of the reference gait (yuhou_gait, planned on the CAD robot) for the residual policy."""
    return _reference(round(float(t), 6), _gait_mode(command, straight_line))[0].copy()


def pelvis_roll(q):
    """Pelvis roll (rad) that puts the soles of leg pose q flat: the gait's planned lean toward the loaded foot."""
    R = gait.MODEL.fk(q, ("l_sole",))["l_sole"][0]
    return -math.atan2(R[2, 1], R[2, 2])


_NO_BASE = np.zeros(12)     # ActionMap._fast's stand-in for an absent reference


class ActionMap:
    """Policy output in [-1, 1] -> the 20 joint position targets (gait.JOINTS order)."""

    def __init__(self, action_scale=ACTION_SCALE, action_filter=ACTION_FILTER, residual=False,
                 straight_line=False, action_bound=0.0, ref_gait="quasi"):
        """action_bound 0: legs = reference + action x action_scale (residual). > 0 ("absolute" mode): legs =
        reference + action x the room to the joint limit on that side, at most action_bound rad; the reference
        then only shapes the reward (self.ref). ref_gait: "quasi" or "dynamic", set for the process (set_gait)."""
        set_gait(ref_gait)
        self.gait = ref_gait
        stand = gait.crouch_pose(1.0)[0]
        self.q_nominal = np.array([stand[j] for j in gait.JOINTS])
        self.idx = {n: np.array([gait.JOINTS.index(j) for j in js])
                    for n, js in (("leg", LEG_JOINTS), ("arm", ARM_JOINTS), ("neck", NECK_JOINTS))}
        self.scale, self.alpha = float(action_scale), float(action_filter)
        self.residual, self.straight_line, self.bound = residual, straight_line, float(action_bound)
        lim = np.array([gait.MODEL.joints[j]["limit"] for j in LEG_JOINTS])
        self.leg_lo, self.leg_hi = lim[:, 0], lim[:, 1]
        self.filtered = None
        self.ref = self.q_nominal.copy()   # the 20 targets before the policy's action, at the last call
        self.ref_roll = 0.0       # pelvis roll (rad, about x) the reference gait plans at the last call
        self.turning = False      # the reference is on its turn plan
        self.amp, self.t = 0.0, None   # reference gait amplitude (0 stands, 1 walks) and the last call's time
        self.mode, self.standing = None, True
        self.fast = False         # the array part in one compiled call (sim_compiled, the same numbers; training)
        self.mode_of = (None, None)   # (command bytes, _gait_mode) of the dynamic gait: a command keeps its mode

    def reset(self):
        self.filtered = None
        self.turning = False
        self.amp, self.t = 0.0, None
        self.mode, self.standing = None, True

    def amplitude(self, t, command):
        """Scale of the reference gait: smoothstep(|cmd| / STAND_BAND) in V_REF / W_REF units, reached at most
        1 / AMP_RAMP_S per second. The phase keeps running, so a command near 0 stands with no mode switch."""
        c = max(abs(command[0]) / V_REF, abs(command[1]) / V_REF, abs(command[2]) / W_REF)
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.1)
        self.t, self.standing = t, c < STAND_BAND
        self.amp += float(np.clip(gait.smooth(c / STAND_BAND) - self.amp, -dt / AMP_RAMP_S, dt / AMP_RAMP_S))
        return self.amp

    def gait_command(self, command):
        """The command the reference gait sees. Braking out of a turn (|wz| ramping down through 0.5 W_REF toward
        the 0.2 W_REF stop) stays on the turn plan: switching to the walk plan there jumps the leg targets ~15 deg
        and the robot falls in about 1 stop in 3 (foot-length benchmark, 2026-12-13)."""
        if self.gait == "dynamic":      # the dynamic gait plans turns itself
            return command
        vx, vy, wz = (float(c) for c in command)
        slow = abs(vx) < 0.25 * V_REF
        self.turning = slow and (abs(wz) > 0.5 * W_REF or (self.turning and abs(wz) > 0.2 * W_REF))
        return (vx, vy, math.copysign(W_REF, wz)) if self.turning else (vx, vy, wz)

    def _mode(self, command):
        """_gait_mode of the command the gait sees (dynamic: computed once per command)."""
        if self.gait != "dynamic":
            return _gait_mode(self.gait_command(command), self.straight_line)
        key = np.asarray(command, float).tobytes()
        if self.mode_of[0] != key:
            self.mode_of = key, _gait_mode(command, self.straight_line)
        return self.mode_of[1]

    def _fast(self, action, t, command):
        """__call__ with its array part compiled (sim_compiled._action_map): 12 or 32 actions."""
        import sim_compiled
        if GAIT != self.gait:
            raise RuntimeError(f"ActionMap of the {self.gait} gait in a process set to {GAIT}")
        k, base, arm = 0.0, _NO_BASE, None
        if self.residual:
            k = self.amplitude(float(t), command)
            mode = self._mode(command)
            if self.standing and self.mode is not None:
                mode = self.mode
            self.mode = mode
            base, roll, arm = _reference(round(float(t), 6), mode)
            self.ref_roll = k * roll
        first = self.filtered is None
        if first and self.alpha > 0.0:
            self.filtered = np.empty(len(action))
        q, self.ref = np.empty(len(self.q_nominal)), np.empty(len(self.q_nominal))
        sim_compiled._action_map(np.asarray(action, float), _NO_BASE if self.filtered is None else self.filtered,
                                 first, self.alpha, self.q_nominal, float(k), base, _NO_BASE if arm is None else arm,
                                 arm is not None, self.residual, self.bound, self.leg_lo, self.leg_hi, self.scale,
                                 self.idx["leg"], self.idx["arm"], self.idx["neck"], q, self.ref)
        return q

    def __call__(self, action, t, command):
        if self.fast and len(action) in (12, 32):
            return self._fast(action, t, command)
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        if self.alpha > 0.0:
            self.filtered = a if self.filtered is None else self.alpha * self.filtered + (1 - self.alpha) * a
            a = self.filtered
        q = self.q_nominal.copy()
        if GAIT != self.gait:
            raise RuntimeError(f"ActionMap of the {self.gait} gait in a process set to {GAIT}")
        if self.residual:
            k = self.amplitude(float(t), command)
            mode = self._mode(command)
            if self.standing and self.mode is not None:   # stopping: fade out on the last stride (a switch to
                mode = self.mode                           # the in-place walk jumps the hip pitch ~11 deg)
            self.mode = mode
            base, roll, arm = _reference(round(float(t), 6), mode)
            if arm is not None:      # the dynamic gait swings the arms against the legs
                q[self.idx["arm"]] += k * (arm - q[self.idx["arm"]])
            base, self.ref_roll = q[self.idx["leg"]] + k * (base - q[self.idx["leg"]]), k * roll
        else:
            base = q[self.idx["leg"]]
        if self.bound > 0.0:
            room = np.where(a[:12] >= 0.0, self.leg_hi - base, base - self.leg_lo)
            leg = base + a[:12] * np.clip(room, 0.0, self.bound)
        else:
            leg = base + a[:12] * self.scale
        if len(a) >= 32:
            leg[[1, 7, 4, 10]] += a[20:24] * 0.015                  # anti-backlash pre-tension
            q[self.idx["arm"]] = q[self.idx["arm"]] + a[12:18] * self.scale * 1.5
            neck = q[self.idx["neck"]] + a[18:20] * self.scale
            gimbal = float(np.clip(0.5 + a[31] * 0.5, 0.0, 1.0))
            neck[1] -= float(np.clip(a[29] * 0.08, -0.08, 0.08)) * gimbal
            q[self.idx["neck"]] = neck
        elif len(a) >= 16:
            arm4 = self.idx["arm"][[0, 2, 3, 5]]
            q[arm4] = q[arm4] + a[12:16] * self.scale * 1.5
        self.ref = q.copy()
        self.ref[self.idx["leg"]] = base
        q[self.idx["leg"]] = leg
        return q


def policy_meta(residual, straight_line, perception, action_scale=ACTION_SCALE, action_bound=0.0, gait="quasi"):
    """Metadata the trainer writes into the ONNX file so the node rebuilds the same ActionMap (a file without
    action_bound reads 0: the residual mode; without gait, "quasi")."""
    return {"robot": ROBOT_TAG, "residual": bool(residual), "straight_line": bool(straight_line),
            "perception": bool(perception), "action_scale": float(action_scale), "action_filter": ACTION_FILTER,
            "control_dt": CONTROL_DT, "action_bound": float(action_bound), "gait": gait}


class ObsHistory:
    """train_yuhou_ppo --history n: the actor reads the last n frames oldest first, [o(t-n+1) .. o(t)], so the ONNX
    input is n x obs_dim wide and n = its width / obs_dim (1: the frame alone). Rows of frames; a tail after obs_dim
    (the privileged values) stays once, after the stack. A row's first frame fills its history: after reset(), and on
    the rows marked done (the env's next frame is then a new episode's)."""

    def __init__(self, n, obs_dim):
        self.n, self.d, self.buf = n, obs_dim, None

    def reset(self):
        self.buf = None

    def __call__(self, x, done=None):
        """Push the frames x (rows); return the input rows [older frames, x]."""
        x = np.atleast_2d(x)
        if self.n == 1:
            return x
        o = x[:, None, :self.d]
        if self.buf is None:
            self.buf = np.repeat(o, self.n, 1)
        else:
            self.buf = np.concatenate([self.buf[:, 1:], o], 1)
            if done is not None:
                self.buf[done] = o[done]
        return np.concatenate([self.buf[:, :-1].reshape(len(x), -1), x], 1)

    def peek(self, rows, x):
        """The input of rows if x came next (an episode's final frame), not pushed."""
        return x if self.n == 1 else np.concatenate([self.buf[rows, 1:].reshape(len(x), -1), x], 1)

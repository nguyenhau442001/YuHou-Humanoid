"""Non-ideal servos, latency and sensors for the YuHou MuJoCo twin, and per-episode domain randomization of the
physics. yuhou_mujoco gives each joint an ideal position servo (kp, kv, a flat stall-torque clip); this adds what a
hobby servo and the MPU6050 / servo pots do on the robot. Numbers marked MEASURE are catalogue values or
assumptions until the P0 bench system identification replaces them.

Servos, every 1 ms physics step:
  * torque-speed curve: the torque that drives the motion falls linearly from stall at rest to zero at the no-load
    speed (URDF effort and velocity = catalogue stall and 60 deg time); braking torque stays at stall
  * gearbox friction: Coulomb (frictionloss) and viscous (damping)
  * gear backlash: a play operator on the target, the output does not answer a reversal smaller than the play
  * deadband: the servo stops driving while its error is inside DEADBAND / 2, so a loaded joint sags to the band's
    edge and a smaller command step does not move it
Latency: a command reaches the servos LATENCY after the policy sent it (queue on sim time, 10-30 ms). frame > 0
(realism2): the PCA9685 then holds it until its next free-running PWM frame edge (random phase per episode).
Sensors: IMU mounting tilt per episode (gravity and gyro), gyro white noise + bias (random start, random walk),
gravity-vector noise, pot noise, 12-bit quantisation
and calibration offset; joint velocity is the difference of the measured pot angles, as on the robot. FSR402 pads:
gain and offset per pad and episode, drift, noise, hysteresis, a 0.2 N activation threshold, saturation, a pad
dead for the episode or dropping out for a sample (reads 0). Accelerometer z noise; ToF gain, noise and dropouts.
Randomization per episode: link mass and inertia, CoM offset, servo gain, friction, damping, backlash, latency.
emf (realism3, default off): the DC motor's back-EMF damping, a share f of stall / w0 in the servo's linear range, the
drive share saturating at stall first (tau = stall (clip(kp e / stall, -1, 1) - f v / w0): it brakes past w0), Tan
2018 (Minitaur actuator model); and the leg servos' reflected rotor inertia J_m N^2 as armature, identified as a
first-class servo parameter by Duclusaud 2025 (BAM) and Grandia 2024. Both from servo_gap_yuhou (software/ai/sim/
sim2real), drawn per episode: f in BACKEMF, armature x log-uniform RAND["armature"].
"""
import math
import re
from collections import deque

import numpy as np

import sim_compiled

FRICTION = 0.06              # Coulomb friction, share of stall torque                                  MEASURE
BACKLASH = np.radians(1.0)   # play of a hobby gear train, rad                                           MEASURE
DEADBAND = np.radians(0.5)   # width, rad: ~5 us of the servo pulse (MG92B / MG996R datasheets)          MEASURE
LATENCY = (0.010, 0.030)     # policy -> servo, s (UART frame + 50 Hz servo PWM)                         MEASURE
FRAME = 0.020                # realism2: PCA9685 PWM frame, s; a command waits for the next frame edge
GYRO_NOISE = 0.01            # rad/s per sample, MPU6050 with walking vibration                          MEASURE
GYRO_BIAS = 0.01             # rad/s, residual bias after the start-up calibration                       MEASURE
GYRO_WALK = 0.002            # rad/s per sqrt(s), bias random walk                                       MEASURE
GRAVITY_NOISE = 0.02         # unit gravity vector, per component                                        MEASURE
IMU_TILT = np.radians(1.0)   # MPU6050 board mounting error, +- about x and y per episode, rad           MEASURE
POT_NOISE = np.radians(0.3)  # rad                                                                       MEASURE
POT_LSB = np.radians(270.0) / 4096   # 12-bit ADC over the pot's 270 deg track
POT_OFFSET = np.radians(1.0)  # calibration error per joint, rad                                         MEASURE
FSR_GAIN = (0.7, 1.3)        # per pad and episode: the divider and part spread                          MEASURE
FSR_OFFSET = 0.3             # N, +- per pad and episode                                                 MEASURE
FSR_DRIFT = 0.1              # N per sqrt(s), random walk (creep)                                        MEASURE
FSR_NOISE = 0.2              # N per sample                                                              MEASURE
FSR_HYST = 0.5               # N, play between loading and unloading                                     MEASURE
FSR_ON, FSR_MAX = 0.2, 20.0  # N: FSR402 activation and top of its range (datasheet)
FSR_DEAD = 0.05              # chance per pad and episode that it reads 0 (connector, broken trace)      MEASURE
FSR_DROP = 0.01              # chance per pad and sample that it reads 0                                 MEASURE
ACC_NOISE = 0.3              # m/s^2, accelerometer z with walking vibration                             MEASURE
TOF_GAIN = (0.97, 1.03)      # per episode, VL53L0X ranging error                                        MEASURE
TOF_NOISE = 0.01             # m per sample                                                              MEASURE
TOF_DROP = 0.02              # chance per sample of no return (reads the maximum range)                  MEASURE
BACKEMF = (0.5, 1.0)         # emf: back-EMF damping, share of stall / w0 (1: brakes in its deadband)    MEASURE: E4
ARMATURE = 3e-3              # emf: J_m N^2 of a leg servo, DS3218 hip yaw included (130 rotor, N ~ 180), kg m^2 MEASURE

# randomization ranges (uniform): scale factors, except CoM offset (m) and latency (s)
RAND = {"mass": (0.8, 1.2), "com": 0.003, "kp": (0.8, 1.2), "friction": (0.5, 1.5), "damping": (0.5, 1.5),
        "backlash": (0.5, 1.5), "deadband": (0.5, 1.5), "armature": (0.5, 2.0)}


def urdf_velocity(urdf_path, joints):
    """No-load speed (rad/s) per joint from the URDF limit velocity."""
    text = open(urdf_path).read()
    v = {m[0]: float(m[1]) for m in re.findall(r'<joint name="([^"]+)"[^>]*>.*?velocity="([^"]+)"', text, re.S)}
    return np.array([v[j] for j in joints])


def as_index(idx):
    """idx as a slice when it is a contiguous ascending run (a view, several times faster than fancy indexing in
    the 1 kHz substep), else as an array."""
    idx = np.asarray(idx)
    if len(idx) and np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))):
        return slice(int(idx[0]), int(idx[0]) + len(idx))
    return idx


def clip(x, lo, hi):
    """np.clip without its dispatch overhead (same result for finite numbers)."""
    return np.minimum(np.maximum(x, lo), hi)


def force_limits(stall, w0, v):
    """Torque window (lo, hi) of a servo turning at v: the motoring side shrinks with speed, braking stays."""
    return -stall * clip(1 + v / w0, 0, 1), stall * clip(1 - v / w0, 0, 1)


def play(prev, cmd, width):
    """Backlash play operator: the output target moves only when the command pushes it past half the play."""
    return clip(prev, cmd - width / 2, cmd + width / 2)


class Realism:
    """Servo, latency and sensor models of one environment. joints: names in actuator order (act_ids)."""

    def __init__(self, model, joints, act_ids, w0, rng=np.random, bodies=None, frame=0.0, emf=False, kp_scale=None):
        """bodies: the robot's body ids in a multi-robot scene (default: every body). frame: servo PWM frame
        period (s) that samples and holds the arrived command, 0: applied on arrival. emf: see the docstring.
        kp_scale: (lo, hi) of one log-uniform servo stiffness factor per episode, shared by every joint."""
        self.frame, self.emf, self.kp_scale = float(frame), bool(emf), kp_scale
        self.act, self.rng, self.w0 = np.asarray(act_ids), rng, np.asarray(w0, dtype=float)
        self.body = np.arange(model.nbody) if bodies is None else np.asarray(bodies)
        self.dof = np.array([model.jnt_dofadr[model.joint(j).id] for j in joints])
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in joints])
        self.ix = tuple(as_index(i) for i in (self.act, self.dof, self.qadr))     # for substep
        self.stall = model.actuator_forcerange[self.act, 1].copy()
        model.dof_frictionloss[self.dof] = FRICTION * self.stall
        fields = ("body_mass", "body_inertia", "body_ipos", "dof_frictionloss", "dof_damping") + \
            (("dof_armature",) if self.emf else ())
        self.kv, self.kv_emf = -model.actuator_biasprm[self.act, 2].copy(), self.stall / self.w0
        legs = [j.endswith(("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")) for j in joints]
        self.arm = np.where(legs, ARMATURE, 0.0)
        self.nominal = {k: getattr(model, k).copy() for k in fields}
        self.kp = model.actuator_gainprm[self.act, 0].copy()
        self.backlash, self.latency, self.deadband = BACKLASH, float(np.mean(LATENCY)), DEADBAND
        n = len(self.act)
        self.zero, self.half_db, self.lim = np.zeros(n), np.zeros(n), np.full(n, np.inf)
        self.one2, self.zero2, self.u, self.stall2 = np.ones((2, n)), np.zeros((2, n)), np.empty((2, n)), None
        self.live = None      # (model, data, views of this robot's q, qvel, ctrl, torque window): see substep
        self.noise = deque()  # this step's sensor draws, taken ahead by draw()

    def randomize(self, model, on=True, level=1.0, stress=1.0):
        """New physics for an episode (on=False: the nominal model; level in [0, 1] shrinks every range toward
        nominal, for a curriculum; stress > 1 widens mass, CoM and latency further, for a stress test). Call before
        the environment's own changes."""
        r, n = self.rng, len(self.dof)
        for k, v in self.nominal.items():
            idx = self.body if k.startswith("body_") else self.dof
            getattr(model, k)[idx] = v[idx]
        kp = self.kp.copy()
        self.backlash, self.latency, self.deadband = BACKLASH, float(np.mean(LATENCY)), DEADBAND
        f, s = float(np.mean(BACKEMF)), 1.0
        if on and self.emf:
            f += (r.uniform(*BACKEMF) - f) * level
            s = math.exp(r.uniform(*np.log(RAND["armature"])) * level)
        if self.emf:
            model.actuator_biasprm[self.act, 2] = -np.maximum(self.kv, f * self.kv_emf)
            model.dof_armature[self.dof] = np.where(self.arm > 0, self.arm * s, self.nominal["dof_armature"][self.dof])
        if on:
            b, L = self.body, level

            def u(key, n=None):      # factor drawn in RAND[key], pulled toward 1 by the level
                return 1.0 + (r.uniform(*RAND[key], n) - 1.0) * L
            s = 1.0 + (u("mass", len(b)) - 1.0) * stress
            model.body_mass[b] *= s
            model.body_inertia[b] *= s[:, None]
            model.body_ipos[b] += r.uniform(-RAND["com"], RAND["com"], (len(b), 3)) * L * stress
            kp *= u("kp", n)
            if self.kp_scale:
                kp *= math.exp(r.uniform(*np.log(self.kp_scale)) * L)
            model.dof_frictionloss[self.dof] *= u("friction", n)
            model.dof_damping[self.dof] *= u("damping", n)
            self.backlash = BACKLASH * u("backlash")
            self.deadband = DEADBAND * u("deadband")
            self.latency += (r.uniform(*LATENCY) - self.latency) * L * stress
        model.actuator_gainprm[self.act, 0] = kp
        model.actuator_biasprm[self.act, 1] = -kp

    def reset(self, model, q_target, n_pots):
        """Episode start, after the environment set its torque limits (sag) and the standing pose."""
        self.stall = model.actuator_forcerange[self.act, 1].copy()
        if self.emf:          # the drive share saturates at stall before the back-EMF term (see drive)
            self.lim = self.stall / model.actuator_gainprm[self.act, 0]
        self.target = np.asarray(q_target, dtype=float).copy()
        self.queue, self.noise = deque(), deque()
        self.reg, self.frame_k = self.target.copy(), None     # PCA9685 register, frame index of the last edge
        self.phase = self.rng.uniform(0.0, self.frame) if self.frame else 0.0
        self.bias = self.rng.uniform(-GYRO_BIAS, GYRO_BIAS, 3)
        self.offset = self.rng.uniform(-POT_OFFSET, POT_OFFSET, n_pots)
        self.q_prev = None
        r = self.rng
        self.fsr_gain, self.fsr_offset = r.uniform(*FSR_GAIN, 4), r.uniform(-FSR_OFFSET, FSR_OFFSET, 4)
        self.fsr_dead, self.fsr_drift, self.fsr = r.uniform(0, 1, 4) < FSR_DEAD, np.zeros(4), np.zeros(4)
        self.tof_gain = r.uniform(*TOF_GAIN)
        ax, ay = r.uniform(-IMU_TILT, IMU_TILT, 2)
        cx, sx, cy, sy = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        self.imu_rot = rx @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])

    def command(self, t, ctrl):
        """The policy sends joint targets at sim time t; they arrive after the latency."""
        self.queue.append((t + self.latency, np.asarray(ctrl, dtype=float).copy()))

    def substep(self, model, data):
        """Before each mj_step: deliver due commands through the play, drive only the error outside the deadband,
        set the speed-dependent torque window."""
        self.deliver(data.time)
        self.drive(model, data)

    def deliver(self, t):
        """substep's commands: the due ones through the play (frame: held to the next PWM frame edge)."""
        queue, frame = self.queue, self.frame
        while queue and queue[0][0] <= t + 1e-9:
            cmd = queue.popleft()[1]
            if frame:
                self.reg = cmd
            else:
                self.target = play(self.target, cmd, self.backlash)
        if frame:
            k = math.floor((t - self.phase) / frame)
            if k != self.frame_k:
                self.frame_k, self.target = k, play(self.target, self.reg, self.backlash)

    def drive(self, model, data):
        """substep's servo law: control and torque window (RealismBatch: many robots at once)."""
        # force_limits and clip inlined, constants as arrays: a Python scalar costs numpy a conversion per ufunc,
        # which made up half of this 1 kHz call. copysign(m, err) is sign(err) * m, the window's two sides are
        # clipped in one (2, n) pass, stall2 is (-stall, stall), and with contiguous ids (slices) q, qvel, ctrl and
        # the window are views kept from the first call into MuJoCo's own arrays (same numbers)
        act, dof, qadr = self.ix
        z, o, u = self.zero, self.one2, self.u
        if self.half_db[0] != self.deadband / 2:
            self.half_db[:] = self.deadband / 2
        if self.stall2 is None or self.stall2[0] is not self.stall:
            self.stall2 = self.stall, np.stack([-self.stall, self.stall])
        if self.live is None or self.live[0] is not model or self.live[1] is not data:
            views = all(isinstance(i, slice) for i in self.ix)
            self.live = model, data, (data.qpos[qadr], data.qvel[dof], data.ctrl[act],
                                      model.actuator_forcerange[act].T) if views else None
        q, v, ctrl, fr = self.live[2] or (data.qpos[qadr], data.qvel[dof], np.empty(len(z)), np.empty(u.shape))
        err = self.target - q
        np.add(q, np.copysign(np.minimum(np.maximum(np.abs(err) - self.half_db, z), self.lim), err), out=ctrl)
        r = v / self.w0
        np.add(o[0], r, out=u[0])
        np.subtract(o[0], r, out=u[1])
        np.multiply(self.stall2[1], np.minimum(np.maximum(u, self.zero2), o), out=fr)
        if self.live[2] is None:
            data.ctrl[act], model.actuator_forcerange[act] = ctrl, fr.T

    def draw(self, n_pots, dt, contact):
        """The random numbers of the next sense (contact: and sense_contact) call, drawn now in their order: robots
        stepped as a batch (each one's act, then the physics of all, then each one's sensors) draw the numbers
        robot by robot, in the order of stepping each one on its own."""
        r, s = self.rng, math.sqrt(dt)
        self.noise = deque([r.normal(0, GYRO_WALK * s, 3), r.normal(0, GRAVITY_NOISE, 3), r.normal(0, GYRO_NOISE, 3),
                            r.normal(0, POT_NOISE, n_pots)])
        if contact:
            self.noise += [r.normal(0, FSR_DRIFT * s, 4), r.normal(0, FSR_NOISE, 4), r.uniform(0, 1, 4), r.uniform()]
            if self.noise[-1] >= TOF_DROP:
                self.noise.append(r.normal(0, TOF_NOISE))
            self.noise.append(r.normal(0, ACC_NOISE))

    def _rand(self, kind, *args):
        """self.rng.kind(*args), or the next number draw() took ahead."""
        return self.noise.popleft() if self.noise else getattr(self.rng, kind)(*args)

    def sense(self, gravity, gyro, q, dt):
        """Measured gravity vector, gyro and pot angles and velocities from the true ones."""
        r = self._rand
        self.bias += r("normal", 0, GYRO_WALK * math.sqrt(dt), 3)       # math.sqrt, clip: the numpy numbers
        g = self.imu_rot @ gravity + r("normal", 0, GRAVITY_NOISE, 3)
        w = self.imu_rot @ gyro + self.bias + r("normal", 0, GYRO_NOISE, 3)
        qm = np.round((q + self.offset + r("normal", 0, POT_NOISE, len(q))) / POT_LSB) * POT_LSB
        dq = np.zeros_like(qm) if self.q_prev is None else (qm - self.q_prev) / dt
        self.q_prev = qm
        return g / np.linalg.norm(g), w, qm, dq

    def sense_obs(self, gravity, gyro, q, q_nominal, forces, acc_z, tof_m, tof_max, dt, arm, prev, command, t, period,
                  camera, out):
        """sense, sense_contact, the camera proxy's update (camera: yuhou_policy_io.CameraProxy) and obs64 into out,
        in one compiled call (sim_compiled._sense_obs) on the numbers draw() took: the same as calling them."""
        n, self.noise = self.noise, deque()
        if self.q_prev is None:
            self.q_prev, first = np.empty(len(q)), True
        else:
            first = False
        N = np.concatenate((n[0], n[1], n[2], n[3], n[4], n[5], n[6], (n[7],)))
        ntof, nacc = (n[8], n[9]) if len(n) == 10 else (0.0, n[8])
        C = np.array([POT_LSB, FSR_HYST, FSR_MAX, FSR_ON, FSR_DROP, TOF_DROP, tof_max])
        camera.prob = sim_compiled._sense_obs(
            C, gravity, gyro, q, q_nominal, np.asarray(forces, float), float(acc_z), float(tof_m), dt, arm, prev,
            command, float(t), float(period), float(camera.prob), self.imu_rot, self.bias, self.offset, self.q_prev,
            first, self.fsr_gain, self.fsr_offset, self.fsr_drift, self.fsr, self.fsr_dead, float(self.tof_gain), N,
            float(ntof), float(nacc), out)
        return out

    def sense_contact(self, forces, acc_z, tof_m, tof_max, dt):
        """Measured FSR forces (N; heel, toe, heel, toe), accelerometer z and ToF range from the true ones."""
        r = self._rand
        self.fsr_drift += r("normal", 0, FSR_DRIFT * math.sqrt(dt), 4)
        f = self.fsr_gain * np.asarray(forces, float) + self.fsr_offset + self.fsr_drift + r("normal", 0, FSR_NOISE, 4)
        self.fsr = play(self.fsr, f, FSR_HYST)
        f = clip(self.fsr, 0.0, FSR_MAX)
        f[(f < FSR_ON) | self.fsr_dead | (r("uniform", 0, 1, 4) < FSR_DROP)] = 0.0
        tof = tof_max if r("uniform") < TOF_DROP else tof_m * self.tof_gain + r("normal", 0, TOF_NOISE)
        return f, acc_z + r("normal", 0, ACC_NOISE), float(clip(tof, 0.0, tof_max))


class RealismBatch:
    """Realism.substep of many robots, one MjModel and MjData each, with the servo law (drive) in [robots, joints]
    numpy ops: the same numbers, element by element, without numpy's per-call overhead paid robot by robot."""

    def __init__(self, reals, models, datas, imu=None):
        """imu: (IMU site id, gyro sensordata slice, leg qpos addresses), the same in every model: physics() steps
        them in one compiled call (sim_compiled), when numba is there."""
        assert all(isinstance(i, slice) for r in reals for i in r.ix), "contiguous ids (views) only"
        self.reals, self.datas, self.md, n = reals, datas, list(zip(models, datas)), len(reals[0].act)
        self.q = [d.qpos[r.ix[2]] for r, d in zip(reals, datas)]
        self.v = [d.qvel[r.ix[1]] for r, d in zip(reals, datas)]
        self.out = [(d.ctrl[r.ix[0]], m.actuator_forcerange[r.ix[0]].T) for r, m, d in zip(reals, models, datas)]
        self.w0, self.shape = np.stack([r.w0 for r in reals]), (len(reals), n)
        self.dt = [m.opt.timestep for m in models]
        self.fast = None
        if imu is not None and sim_compiled.AVAILABLE and all(r.ix == reals[0].ix for r in reals):
            self.fast = sim_compiled.addresses(models, datas, reals[0].ix, *imu[:2]), np.asarray(imu[2])

    def start(self):
        """Before a control step's physics: the episode's deadband and stall torque of each robot."""
        self.half = np.array([r.deadband / 2 for r in self.reals])[:, None]
        s = self.stall = np.stack([r.stall for r in self.reals])
        self.lim = np.stack([r.lim for r in self.reals])
        self.stall2 = np.stack([-s, s], axis=1)

    def physics(self, dec, keep):
        """A control step's dec physics steps of every robot, substep's servo law before each, in one compiled call
        (after start). keep[i] >= 0: robot i's IMU xmat, gyro and leg q before that step, row i of the result."""
        T = np.empty((len(self.reals), dec, self.shape[1]))
        for i, (r, d) in enumerate(zip(self.reals, self.datas)):
            t, dt = d.time, self.dt[i]       # mj_step's clock: time += timestep
            for k in range(dec):
                r.deliver(t)
                T[i, k] = r.target
                t += dt
        return sim_compiled.physics(*self.fast[0], T, self.half[:, 0], self.stall, self.w0, keep, self.fast[1],
                                    self.lim)

    def substep(self):
        for r, d in zip(self.reals, self.datas):
            r.deliver(d.time)
        q, v = np.concatenate(self.q).reshape(self.shape), np.concatenate(self.v).reshape(self.shape)
        err = np.stack([r.target for r in self.reals]) - q
        ctrl = q + np.copysign(np.minimum(np.maximum(np.abs(err) - self.half, 0.0), self.lim), err)
        r = v / self.w0
        fr = self.stall2 * np.minimum(np.maximum(np.stack([1.0 + r, 1.0 - r], axis=1), 0.0), 1.0)
        for (c, f), ci, fi in zip(self.out, ctrl, fr):
            c[:], f[:] = ci, fi

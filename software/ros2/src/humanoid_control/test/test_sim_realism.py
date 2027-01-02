"""sim_realism: each non-ideal model does what its docstring says on the YuHou twin (torque-speed window, backlash
play, command latency, sensor noise and bias, randomization within its ranges and back to nominal), and the
environment with it still stands. Skipped where MuJoCo is missing.

    python3 -m pytest software/ros2/src/humanoid_control/test/test_sim_realism.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import mujoco
    import yuhou_rl_env as E
    import sim_realism as sr
except ImportError:
    mujoco = None

needs_mujoco = pytest.mark.skipif(mujoco is None, reason="MuJoCo not installed")


def test_torque_speed_window():
    stall, w0 = np.array([2.0]), np.array([10.0])
    assert sr.force_limits(stall, w0, np.array([0.0])) == (-2.0, 2.0)
    lo, hi = sr.force_limits(stall, w0, np.array([5.0]))
    assert hi == pytest.approx(1.0) and lo == pytest.approx(-2.0)       # half speed: half the driving torque
    lo, hi = sr.force_limits(stall, w0, np.array([-12.0]))
    assert hi == pytest.approx(2.0) and lo == pytest.approx(0.0)        # beyond no-load: no driving torque


def test_backlash_play():
    w = np.radians(2.0)
    assert sr.play(np.array([0.0]), np.array([np.radians(0.9)]), w)[0] == 0.0     # inside the play: no motion
    assert sr.play(np.array([0.0]), np.array([np.radians(3.0)]), w)[0] == pytest.approx(np.radians(2.0))


@needs_mujoco
def test_latency_and_torque_window_in_the_model():
    np.random.seed(0)
    env = E.YuHouEnv(realism=True)
    env.reset(command=[0, 0, 0])
    r, m, d = env.real, env.model, env.data
    r.latency, r.backlash, r.deadband = 0.020, 0.0, 0.0
    target = r.target.copy()
    r.command(d.time, target + 0.1)
    for _ in range(20):                                                 # sent at t0; the substeps see t0..t0+19 ms
        r.substep(m, d)
        mujoco.mj_step(m, d)
    assert np.allclose(d.ctrl[r.act], target)                           # 19 ms: not yet
    r.substep(m, d)
    assert np.allclose(d.ctrl[r.act], target + 0.1)                     # 20 ms: arrived
    lo, hi = sr.force_limits(r.stall, r.w0, d.qvel[r.dof])
    assert np.allclose(m.actuator_forcerange[r.act, 1], hi) and np.allclose(m.actuator_forcerange[r.act, 0], lo)


@needs_mujoco
def test_sensors_noise_bias_and_quantisation():
    np.random.seed(1)
    env = E.YuHouEnv(realism=True)
    env.reset(command=[0, 0, 0])
    r = env.real
    q = np.full(12, 0.3)
    gyro = np.array([r.sense(np.array([0, 0, -1.0]), np.zeros(3), q, 0.02)[1] for _ in range(2000)])
    assert np.all(np.abs(gyro.mean(0)) < sr.GYRO_BIAS + 0.01)                 # bias stays near its start value
    assert gyro.std(0).mean() == pytest.approx(sr.GYRO_NOISE, rel=0.4)
    qm = r.sense(np.array([0, 0, -1.0]), np.zeros(3), q, 0.02)[2]
    assert np.allclose(qm / sr.POT_LSB, np.round(qm / sr.POT_LSB))           # 12-bit steps
    assert np.all(np.abs(qm - q) < sr.POT_OFFSET + 5 * sr.POT_NOISE)


@needs_mujoco
def test_randomization_ranges_and_nominal():
    np.random.seed(2)
    env = E.YuHouEnv(realism=True)
    r, m = env.real, env.model
    nominal = r.nominal["body_mass"]
    r.randomize(m, True)
    s = m.body_mass[nominal > 0] / nominal[nominal > 0]
    assert np.all((s >= 0.8 - 1e-9) & (s <= 1.2 + 1e-9)) and s.std() > 0.05
    assert np.all((r.latency >= 0.010) & (r.latency <= 0.030))
    kp = m.actuator_gainprm[r.act, 0] / r.kp
    assert np.all((kp >= 0.8) & (kp <= 1.2))
    assert np.allclose(m.actuator_biasprm[r.act, 1], -m.actuator_gainprm[r.act, 0])
    r.randomize(m, False)
    assert np.allclose(m.body_mass, nominal) and np.allclose(m.actuator_gainprm[r.act, 0], r.kp)


@needs_mujoco
def test_deadband_and_no_load_speed():
    """Inside half the deadband the servo does not drive (ctrl = q); outside it drives only the excess. One joint of
    the robot lifted clear of the floor without gravity, stepped 1 rad, never turns faster than its no-load speed."""
    np.random.seed(0)
    env = E.YuHouEnv(realism=True)
    env.reset(command=[0, 0, 0])
    r, m, d = env.real, env.model, env.data
    r.queue.clear()
    q, half = d.qpos[r.qadr].copy(), r.deadband / 2
    r.target = q + 0.8 * half
    r.substep(m, d)
    assert np.allclose(d.ctrl[r.act], q)                                # inside: no drive, a load sags it
    r.target = q - 3 * half
    r.substep(m, d)
    assert np.allclose(d.ctrl[r.act], q - 2 * half)                     # outside: only the excess

    m.opt.gravity[:], r.latency = 0.0, 0.0
    for j, step in (("l_knee", 1.0), ("r_elbow", -1.0)):                # a leg and an arm servo, away from the stop
        k = E.gait.JOINTS.index(j)
        env.reset(command=[0, 0, 0])
        d.qpos[env.qa + 2] += 0.5
        r.target = d.qpos[r.qadr].copy()
        r.target[k] += step
        peak = 0.0
        for _ in range(300):
            r.substep(m, d)
            mujoco.mj_step(m, d)
            peak = max(peak, abs(d.qvel[r.dof[k]]))
        # knee 0.89, elbow 0.86 w0 (0.43 with the flat kv 0.03 + damping 0.02, before both scaled with stall)
        # 1.10: the limit acts per physics step, so a strong servo (HPS-4518SG knee) overshoots w0 by one step
        assert 0.7 * r.w0[k] < peak <= 1.10 * r.w0[k], j


@needs_mujoco
def test_long_step_armature():
    """sim_dt 4 ms raises the servo armature (2 ms and 1 ms keep the model's); with it the lifted knee stepped 1 rad
    stays near its no-load speed, without it the stall torque held 4 ms overshoots that several times."""
    arm = E.YuHouEnv(realism=True).model.dof_armature.copy()
    assert np.array_equal(E.YuHouEnv(realism=True, sim_dt=0.002).model.dof_armature, arm)
    k = E.gait.JOINTS.index("l_knee")
    peaks = []
    for long_arm in (False, True):
        np.random.seed(0)
        env = E.YuHouEnv(realism=True, sim_dt=0.004)
        r, m, d = env.real, env.model, env.data
        assert np.all(m.dof_armature[6:] == max(arm[6], E.LONG_STEP_ARMATURE)) and not m.dof_armature[:6].any()
        if not long_arm:
            m.dof_armature[:] = arm
        m.opt.gravity[:], r.latency = 0.0, 0.0
        env.reset(command=[0, 0, 0])
        d.qpos[env.qa + 2] += 0.5
        r.target = d.qpos[r.qadr].copy()
        r.target[k] += 1.0
        peak = 0.0
        for _ in range(100):
            r.substep(m, d)
            mujoco.mj_step(m, d)
            peak = max(peak, abs(d.qvel[r.dof[k]]) / r.w0[k])
        peaks.append(peak)
    assert peaks[0] > 2.5 and 0.7 < peaks[1] <= 1.15, peaks      # 3.0 and 1.07 (1 ms: 1.05)


@needs_mujoco
def test_servo_emf_ranges_nominal_and_off():
    """servo_emf: back-EMF damping f x stall / w0 with f in BACKEMF (never below the model's kv), leg armature
    3e-3 (hip yaw included) times one log-uniform 0.5-2 draw, arms and neck the model's, the drive share bounded at
    stall / kp;
    level 0 or on=False the midpoint f 0.75 and x1. Without it the model's kv and armature and no bound."""
    np.random.seed(4)
    env = E.YuHouEnv(domain_rand=True, servo_emf=True, sim_dt=0.004)
    r, m = env.real, env.model
    legs = np.array([E.gait.JOINTS.index(j) for j in E.LEG_JOINTS])
    rest = np.setdiff1d(np.arange(len(r.dof)), legs)
    for _ in range(20):
        env.reset(command=[0, 0, 0])
        kv, arm = -m.actuator_biasprm[r.act, 2], m.dof_armature[r.dof]
        f = kv / r.kv_emf
        assert np.all(kv >= r.kv) and np.allclose(f[kv > r.kv], f[np.argmax(kv > r.kv)])
        assert np.all((f[kv > r.kv] >= 0.5 - 1e-12) & (f[kv > r.kv] <= 1.0 + 1e-12))
        s = arm[legs] / 3e-3
        assert np.allclose(s, s[0]) and 0.5 - 1e-12 <= s[0] <= 2.0 + 1e-12
        assert np.all(arm[rest] == 1e-3) and np.allclose(r.lim, r.stall / m.actuator_gainprm[r.act, 0])
    for on, level in ((False, 1.0), (True, 0.0)):
        r.randomize(m, on, level)
        assert np.allclose(-m.actuator_biasprm[r.act, 2], np.maximum(r.kv, 0.75 * r.kv_emf))
        assert np.allclose(m.dof_armature[r.dof[legs]], 3e-3)
    off = E.YuHouEnv(domain_rand=True, sim_dt=0.004)
    kv, arm = off.model.actuator_biasprm[:, 2].copy(), off.model.dof_armature.copy()
    off.reset(command=[0, 0, 0])
    assert np.array_equal(off.model.actuator_biasprm[:, 2], kv) and np.array_equal(off.model.dof_armature, arm)
    assert np.all(np.isinf(off.real.lim))


@needs_mujoco
@pytest.mark.parametrize("sim_dt", [0.004, 0.0])
def test_servo_emf_caps_the_lifted_knee_below_no_load_speed(sim_dt):
    """The lifted knee stepped 1 rad (as test_long_step_armature): 1.07 w0 (1 ms: 1.05) without the back-EMF, 0.89 with
    it at the nominal f 0.75, at 4 ms and 1 ms."""
    k, peaks = E.gait.JOINTS.index("l_knee"), []
    for emf in (False, True):
        np.random.seed(0)
        env = E.YuHouEnv(realism=True, sim_dt=sim_dt, servo_emf=emf)
        r, m, d = env.real, env.model, env.data
        m.opt.gravity[:], r.latency = 0.0, 0.0
        env.reset(command=[0, 0, 0])
        d.qpos[env.qa + 2] += 0.5
        r.target = d.qpos[r.qadr].copy()
        r.target[k] += 1.0
        peak = 0.0
        for _ in range(int(0.4 / m.opt.timestep)):
            r.substep(m, d)
            mujoco.mj_step(m, d)
            peak = max(peak, abs(d.qvel[r.dof[k]]) / r.w0[k])
        peaks.append(peak)
    assert peaks[0] > 1.0 and 0.8 < peaks[1] < 0.95, peaks


@needs_mujoco
def test_env_stands_with_realism():
    np.random.seed(3)
    env = E.YuHouEnv(realism=True, max_episode_steps=150)
    env.reset(command=[0, 0, 0])
    for _ in range(150):
        obs, _, term, _, _ = env.step(np.zeros(env.act_dim))
        assert np.all(np.isfinite(obs)) and not term


@needs_mujoco
def test_fsr_tof_and_accelerometer_models(monkeypatch):
    """FSR: activation threshold, saturation, hysteresis, dead pad; ToF dropout reads the maximum range."""
    for k in ("FSR_DRIFT", "FSR_NOISE", "FSR_DROP", "ACC_NOISE", "TOF_NOISE"):
        monkeypatch.setattr(sr, k, 0.0)
    real = E.YuHouEnv(domain_rand=True).real
    real.reset(E.mujoco.MjModel.from_xml_string(E.build_yuhou_model()[1]), np.zeros(20), 12)
    real.fsr_gain, real.fsr_offset, real.fsr_dead, real.fsr[:] = np.ones(4), np.zeros(4), np.zeros(4, bool), 0.0
    sense = lambda f: real.sense_contact(np.full(4, f), 9.81, 1.0, 2.0, 0.02)[0]     # noqa: E731
    h = sr.FSR_HYST / 2
    assert sense(5.0) == pytest.approx(np.full(4, 5.0 - h))           # loading: lags by half the play
    assert sense(5.0 - 2 * h) == pytest.approx(np.full(4, 5.0 - h))   # unloading inside the play: no change
    assert sense(3.0) == pytest.approx(np.full(4, 3.0 + h))           # unloading: lags the other way
    assert np.all(sense(100.0) == sr.FSR_MAX)                         # saturation
    real.fsr[:] = 0.0
    assert np.all(sense(0.5 * sr.FSR_ON + h) == 0.0)                  # under the activation threshold
    real.fsr_dead[1] = True
    assert sense(5.0)[1] == 0.0 and sense(5.0)[0] > 0.0               # a dead pad reads 0, the others do not
    monkeypatch.setattr(sr, "TOF_DROP", 1.0)
    assert real.sense_contact(np.zeros(4), 9.81, 0.5, 2.0, 0.02)[2] == 2.0


@needs_mujoco
def test_imu_mounting_tilt_is_a_fixed_offset_per_episode(monkeypatch):
    """The MPU6050 board sits up to IMU_TILT off the torso about x and y: noise-free reads of a level robot show a
    fixed gravity offset, the same all episode, new at the next reset."""
    monkeypatch.setattr(sr, "GRAVITY_NOISE", 0.0)
    np.random.seed(0)
    env = E.YuHouEnv(realism=True)
    env.reset(command=[0, 0, 0])
    r, down = env.real, np.array([0.0, 0.0, -1.0])
    tilt = lambda g: np.arccos(np.clip(g @ down, -1, 1))              # noqa: E731
    g1 = r.sense(down, np.zeros(3), np.zeros(12), 0.02)[0]
    g2 = r.sense(down, np.zeros(3), np.zeros(12), 0.02)[0]
    assert np.allclose(g1, g2) and 0.0 < tilt(g1) <= np.sqrt(2) * sr.IMU_TILT + 1e-9
    env.reset(command=[0, 0, 0])
    assert not np.allclose(env.real.sense(down, np.zeros(3), np.zeros(12), 0.02)[0], g1)


@needs_mujoco
def test_realism2_frame_hold_obs_delay_and_per_joint_torque():
    """realism2: an arrived command waits for the next 20 ms PWM frame edge; IMU and pots read 5-15 ms old; each
    joint gets its own stall scale. Default: none of it."""
    assert E.YuHouEnv(realism=True).real.frame == 0.0 and E.YuHouEnv(realism=True).obs_delay == 0
    np.random.seed(0)
    env = E.YuHouEnv(realism=True, realism2=True, domain_rand=True)
    env.reset(command=[0, 0, 0])
    r, m, d = env.real, env.model, env.data
    scale = r.stall / env.orig_forcerange[env.all_act_ids, 1]
    assert np.all((scale >= 0.75) & (scale <= 1.05)) and np.ptp(scale) > 0.05
    assert 5 <= env.obs_delay <= 15
    r.latency, r.backlash, r.deadband, r.phase = 0.010, 0.0, 0.0, 0.0055    # frame edges at 5.5, 25.5 ms, ...
    target = r.target.copy()
    r.command(d.time, target + 0.1)                                     # arrives at 10 ms, held to the 25.5 ms edge
    for k in range(40):
        r.substep(m, d)
        if np.allclose(d.ctrl[r.act], target + 0.1):
            break
        mujoco.mj_step(m, d)
    assert k == 26
    np.random.seed(1)
    env.reset(command=[0, 0, 0])
    for _ in range(100):
        obs, _, term, _, _ = env.step(np.zeros(env.act_dim))
        assert np.all(np.isfinite(obs)) and not term
    leg_q = env.data.qpos[env.leg_joint_qadr]
    assert np.array_equal(env._imu_pot()[2], env.delayed[2]) and not np.array_equal(env.delayed[2], leg_q)


def test_fast_index_and_clip_match_numpy():
    assert sr.as_index([7, 8, 9]) == slice(7, 10) and np.array_equal(sr.as_index([3, 1]), [3, 1])
    x = np.random.default_rng(0).normal(0, 2, 1000)
    assert np.array_equal(sr.clip(x, -1.0, 0.5), np.clip(x, -1.0, 0.5))
    assert np.array_equal(sr.play(x, x[::-1], 0.3), np.clip(x, x[::-1] - 0.15, x[::-1] + 0.15))


def test_kp_scale_is_shared_and_off_by_default():
    """kp_scale: one factor on every servo's stiffness, inside its range with the per-joint +-20 %; level 0 and the
    default leave the model's draws alone."""
    env = E.YuHouEnv(domain_rand=True, kp_scale=(0.5, 0.5))
    m, r = env.model, env.real
    r.randomize(m)
    k = m.actuator_gainprm[r.act, 0] / r.kp
    assert np.all((k >= 0.4) & (k <= 0.6)) and np.ptp(k) > 0
    assert np.allclose(m.actuator_biasprm[r.act, 1], -m.actuator_gainprm[r.act, 0])
    r.randomize(m, level=0.0)
    assert np.allclose(m.actuator_gainprm[r.act, 0], r.kp)
    assert E.YuHouEnv(domain_rand=True).real.kp_scale is None

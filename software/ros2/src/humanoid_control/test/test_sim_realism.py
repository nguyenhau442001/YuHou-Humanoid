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
    r.latency, r.backlash = 0.020, 0.0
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
def test_env_stands_with_realism():
    np.random.seed(3)
    env = E.YuHouEnv(realism=True, max_episode_steps=150)
    env.reset(command=[0, 0, 0])
    for _ in range(150):
        obs, _, term, _, _ = env.step(np.zeros(env.act_dim))
        assert np.all(np.isfinite(obs)) and not term

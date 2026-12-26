"""yuhou_attitude.GravityFilter: projected gravity from the raw MPU6050 accelerometer and gyro."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import yuhou_attitude as A        # noqa: E402

DT = 0.005


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def test_converges_to_a_static_tilt_from_upright():
    """A 20 deg start error: inside 1 deg after 6 s (kp), then the integral's wind-up decays (ki / kp = 0.05 1/s).
    Started from its first accelerometer sample, as on the robot, there is no start error."""
    g_true = rot_x(np.radians(20)).T @ np.array([0.0, 0.0, -1.0])
    f = A.GravityFilter()
    f.reset(g=[0.0, 0.0, -1.0])
    err = [A.tilt_error_deg(f.update(-A.G0 * g_true, np.zeros(3), DT), g_true) for _ in range(int(60 / DT))]
    assert err[int(6 / DT)] < 1.0 and err[-1] < 0.1
    f = A.GravityFilter()
    assert A.tilt_error_deg(f.update(-A.G0 * g_true, np.zeros(3), DT), g_true) < 1e-6


def test_gyro_bias_is_cancelled_in_roll_and_pitch():
    f = A.GravityFilter()
    for _ in range(int(120 / DT)):                     # standing still, a 0.02 rad/s roll and pitch bias
        g = f.update([0.0, 0.0, A.G0], [0.02, -0.02, 0.0], DT)
    assert A.tilt_error_deg(g, [0, 0, -1]) < 0.1
    assert np.allclose(f.b[:2], [-0.02, 0.02], atol=2e-3)


def test_yaw_rate_leaves_gravity_alone():
    f = A.GravityFilter()
    for _ in range(int(10 / DT)):                      # spinning on the spot at 1 rad/s, no magnetometer needed
        g = f.update([0.0, 0.0, A.G0], [0.0, 0.0, 1.0], DT)
    assert A.tilt_error_deg(g, [0, 0, -1]) < 0.01


def test_tracks_a_fast_tilt_on_the_gyro():
    """A 30 deg/s roll over 1 s (a stumble): the gyro carries it, the accelerometer only trims it."""
    f, a = A.GravityFilter(), 0.0
    f.reset(g=[0.0, 0.0, -1.0])
    for _ in range(int(1 / DT)):
        a += np.radians(30) * DT
        g = f.update(-A.G0 * (rot_x(a).T @ [0, 0, -1]), [np.radians(30), 0, 0], DT)
    assert A.tilt_error_deg(g, rot_x(a).T @ [0, 0, -1]) < 0.5

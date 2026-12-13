"""Driving YuHou-00 in MuJoCo without ROS (software/ai/sim/mujoco/yuhou00_drive.py), headless.

    python3 -m pytest software/ros2/src/humanoid_control/test/test_yuhou00_drive.py
"""
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(REPO / "software" / "ai" / "sim" / "mujoco"))
import yuhou00_drive as dv  # noqa: E402
import yuhou00_policy_io as io  # noqa: E402
import yuhou00_teleop as tp  # noqa: E402


def yaw(d):
    q = d.sim.base_pose()[1]
    return math.degrees(2 * math.atan2(q[3], q[0]))


def run(d, cmd, seconds):
    for _ in range(int(seconds / d.ctrl.dt)):
        d.tick(cmd)


def test_reference_gait_walks_forward_and_back():
    for sign in (1, -1):
        d = dv.Drive()
        run(d, (0, 0, 0), 1.0)
        x0 = d.sim.base_pose()[0][0]
        run(d, (sign * io.V_REF, 0, 0), 6.0)
        assert sign * (d.sim.base_pose()[0][0] - x0) > 0.04       # about 9 mm/s in the twin
        assert not d.fallen()


def test_stop_freezes_the_pose_without_slipping():
    d = dv.Drive()
    run(d, (0, 0, 0), 1.0)
    run(d, (io.V_REF, 0, 0), 2.0)                                # mid-step, feet split
    x, y0 = d.sim.base_pose()[0].copy(), yaw(d)
    run(d, (0, 0, 0), 3.0)
    assert abs(yaw(d) - y0) < 2.0
    assert abs(d.sim.base_pose()[0][0] - x[0]) < 0.01
    assert not d.fallen()


def test_standing_still_never_moves_the_clock():
    d = dv.Drive()
    run(d, (0.1 * io.V_REF, 0, 0), 2.0)                          # under the 20 % threshold
    assert d.ctrl.t == 0.0


def test_keyboard_quarter_steps_and_stop():
    k = dv.Keyboard(dict(tp.DEFAULTS))
    for _ in range(6):
        k.press(k.UP)
    k.press(k.LEFT)
    assert (k.vx, k.wz) == (1.0, 0.25)
    assert not k.press(ord('q'))                                 # other keys stay with the viewer
    k.press(ord('x'))
    assert (k.vx, k.wz) == (0.0, 0.0)


def test_keyboard_through_teleop_drives_the_robot():
    cfg = dict(tp.DEFAULTS)
    d, teleop, keys = dv.Drive(), tp.Teleop(cfg), dv.Keyboard(cfg)
    keys.press(keys.UP)
    keys.press(keys.UP)                                          # half stick, after the 10 % dead zone
    x0, t = d.sim.base_pose()[0][0], 0.0
    for _ in range(int(7.0 / d.ctrl.dt)):
        teleop.on_joy(*keys.read(), t)
        d.tick(teleop.tick(t, d.ctrl.dt))
        t += d.ctrl.dt
    assert teleop.cmd[0] == pytest.approx(tp.dead_zone(0.5, cfg["dead_zone"]) * tp.MAX_FWD)
    assert d.sim.base_pose()[0][0] - x0 > 0.02
    assert not d.fallen()

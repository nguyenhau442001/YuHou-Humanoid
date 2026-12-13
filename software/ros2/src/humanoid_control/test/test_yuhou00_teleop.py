"""Offline checks of yuhou00_teleop.py (no ROS): dead man, dead zone, trained speed range, ramp, timeout.

    python3 -m pytest software/ros2/src/humanoid_control/test/test_yuhou00_teleop.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import yuhou00_teleop as tp  # noqa: E402

CFG = dict(tp.DEFAULTS)
DT = 1.0 / CFG["rate"]
HELD = [0] * 9 + [1] + [0] * 5          # LB / L1 held, joy_node's 15-button layout


def axes(vx=0.0, vy=0.0, wz=0.0):
    a = [0.0] * 6
    a[CFG["axis_vx"]], a[CFG["axis_vy"]], a[CFG["axis_wz"]] = vx, vy, wz
    return a


def test_no_deadman_no_motion():
    assert tp.stick_to_cmd(axes(1, 1, 1), [0] * 15, CFG) == (0.0, 0.0, 0.0)


def test_short_message_is_ignored():
    assert tp.stick_to_cmd([1.0], HELD, CFG) == (0.0, 0.0, 0.0)
    assert tp.stick_to_cmd(axes(1), [1], CFG) == (0.0, 0.0, 0.0)


def test_dead_zone_is_continuous():
    dz = CFG["dead_zone"]
    assert tp.dead_zone(dz * 0.99, dz) == 0.0
    assert tp.dead_zone(dz + 1e-6, dz) == pytest.approx(0.0, abs=1e-5)
    assert tp.dead_zone(1.0, dz) == pytest.approx(1.0)
    assert tp.dead_zone(-1.0, dz) == pytest.approx(-1.0)


def test_full_stick_gives_the_trained_range():
    assert tp.stick_to_cmd(axes(1, 1, 1), HELD, CFG) == pytest.approx((tp.MAX_FWD, tp.MAX_SIDE, tp.MAX_TURN))
    assert tp.stick_to_cmd(axes(-1, -1, -1), HELD, CFG) == pytest.approx((-tp.MAX_BACK, -tp.MAX_SIDE, -tp.MAX_TURN))


def test_ramp_limits_acceleration():
    t = tp.Teleop(CFG)
    t.on_joy(axes(1), HELD, 0.0)
    first = t.tick(0.0, DT)
    assert first[0] == pytest.approx(tp.MAX_FWD * DT / CFG["ramp_time"])
    now = 0.0
    for _ in range(int(CFG["ramp_time"] / DT) + 2):         # keep the stick there, joy_node repeats
        now += DT
        t.on_joy(axes(1), HELD, now)
        cmd = t.tick(now, DT)
    assert cmd[0] == pytest.approx(tp.MAX_FWD)


def test_release_ramps_down_not_cut():
    t = tp.Teleop(CFG)
    t.cmd = (tp.MAX_FWD, 0.0, 0.0)
    t.on_joy(axes(1), [0] * 15, 0.0)
    assert 0.0 < t.tick(0.0, DT)[0] < tp.MAX_FWD


def test_timeout_stops():
    t = tp.Teleop(CFG)
    t.on_joy(axes(1), HELD, 0.0)
    t.cmd = (tp.MAX_FWD, 0.0, 0.0)
    now = 0.0
    while now < CFG["timeout"] + CFG["ramp_time"] + 0.1:     # no more /joy
        now += DT
        cmd = t.tick(now, DT)
    assert cmd == pytest.approx((0.0, 0.0, 0.0))


def test_never_ticked_never_moves():
    assert tp.Teleop(CFG).tick(0.0, DT) == (0.0, 0.0, 0.0)


def test_sdl_matches_joy_node_layout():
    """Stick up and LB pressed through SDL give the same command as the same gesture through /joy."""
    raw_axes = [0, -32768, 0, 0, 0, 0]                       # SDL: up is negative
    raw_buttons = [0] * 9 + [1] + [0] * 11                   # SDL_CONTROLLER_BUTTON_LEFTSHOULDER = 9
    a, b = tp.sdl_to_joy(raw_axes, raw_buttons)
    assert a[1] == 1.0 and b[9] == 1
    assert tp.stick_to_cmd(a, b, CFG) == tp.stick_to_cmd(axes(1.0), HELD, CFG)


def test_sdl_without_a_pad_reads_none():
    pytest.importorskip("sdl2")
    pad = tp.SdlGamepad()
    assert pad.read() is None and pad.name() == "none"

"""Leg servo sizing (software/ai/sim/mujoco/servo_sizing.py): the hold torques it sweeps and its margin check, no
MuJoCo run. Skipped where MuJoCo is missing (pip install mujoco).

    python3 -m pytest software/ros2/src/humanoid_control/test/test_servo_sizing.py
"""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / ".git").exists() and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "software" / "ai" / "sim" / "mujoco"))
try:
    import servo_sizing as ss
except ImportError:
    ss = None

needs_mujoco = pytest.mark.skipif(ss is None, reason="MuJoCo not installed (pip install mujoco)")


def mid_swing():
    """Halfway through the first step's swing: all the weight on the left foot."""
    return ss.gait.Plan(walk_steps=1, turn_pairs=0, wave=False).segs[1][1](0.5)


@needs_mujoco
def test_lean_unloads_stance_hip_roll():
    with ss.robot(lean=0.0):
        flat = ss.hold_at(*mid_swing())
    with ss.robot():
        lean = ss.hold_at(*mid_swing())
    assert abs(lean["l_hip_roll"]) < abs(flat["l_hip_roll"])


@needs_mujoco
def test_extra_mass_loads_stance_knee_and_is_undone():
    m0 = ss.gait.MODEL.total
    base = ss.hold_at(*mid_swing())
    with ss.robot(extra_kg=0.110):
        heavy = ss.hold_at(*mid_swing())
    assert abs(heavy["l_knee"]) > abs(base["l_knee"])
    assert ss.gait.MODEL.total == pytest.approx(m0)


@needs_mujoco
def test_check_flags_a_short_margin():
    load = {f"{s}_{k}": 0.05 for s in "lr" for k in ss.LEG}
    load["r_hip_roll"] = 0.75                          # x2.5 = 1.875 N.m: DS3218 (20 kg.cm = 1.96 N.m) is short
    need = ss.needed([load])
    assert need["hip_roll"] == pytest.approx(1.875)
    servo = dict(ss.hw.JOINT_SERVO, hip_roll="DS3218")
    assert ss.short(ss.margins(need, servo)) == ["hip_roll"]
    assert ss.short(ss.margins(need, dict(servo, hip_roll="DS3225"))) == []

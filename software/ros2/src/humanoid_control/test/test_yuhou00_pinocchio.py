"""YuHou-00 in Pinocchio (sim/pinocchio) against the gait's statics and MuJoCo, on the CAD URDF. Skipped where
Pinocchio or MuJoCo is missing (pip install pin mujoco).

    python3 -m pytest software/ros2/src/humanoid_control/test/test_yuhou00_pinocchio.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "software" / "ai" / "sim" / "pinocchio"))

try:                       # skip test by test (a module-level skip collects nothing: pytest exit 5, ament fails)
    import yuhou00_pin as yp
except ImportError:
    yp = None
try:
    import check_pinocchio as cp
except ImportError:
    cp = None


@pytest.fixture(scope="module")
def robot():
    if yp is None:
        pytest.skip("Pinocchio not installed (pip install pin)")
    return yp.YuHou00Pin()


def test_model_is_the_cad_urdf(robot):
    assert robot.model.nq == 7 + 20 and robot.model.nv == 6 + 20
    assert robot.mass == pytest.approx(yp.gait.MODEL.total, abs=1e-9)
    q = robot.q()
    c = robot.com(q)
    soles = [robot.frame_pose(q, f).translation for f in yp.SOLES.values()]
    assert min(s[1] for s in soles) < c[1] < max(s[1] for s in soles)          # CoM between the feet


def test_one_foot_statics(robot):
    """All the weight on the left sole: the sole carries m g, and the joint torques are the gait's hold torques."""
    rng = np.random.default_rng(3)
    joints = {j: rng.uniform(*yp.gait.LIMIT[j]) for j in yp.JOINTS}
    q = robot.q(joints)
    tau, f = robot.stance_torques(q, "l")
    assert f[2] == pytest.approx(robot.mass * 9.81, rel=1e-6)
    hold = yp.gait.MODEL.hold_torques(yp.gait.MODEL.fk(joints), np.eye(3), {"l": 1.0})
    assert np.allclose(tau, [hold[j] for j in yp.JOINTS], atol=1e-9)


def test_matches_mujoco(robot):
    if cp is None:
        pytest.skip("MuJoCo not installed (pip install mujoco)")
    err = cp.compare_mujoco(robot, 5, np.random.default_rng(0))
    assert all(err[k] <= cp.TOL[k] for k in err), err

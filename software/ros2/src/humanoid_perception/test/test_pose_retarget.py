"""Offline checks of pose_retarget.py (numpy only, no ROS, no camera): synthetic MediaPipe landmarks built with the
robot's own joint conventions must give the same joint angles back, under any camera pose.

    python3 -m pytest software/ros2/src/humanoid_perception/test/test_pose_retarget.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import pose_retarget as pr  # noqa: E402
from pose_clips import Rx, Ry, Rz, person  # noqa: E402,F401

URDF = HERE.parents[1] / "humanoid_description" / "urdf" / "yuhou_cad.urdf"
LIMITS = pr.load_limits(URDF.read_text())


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_limits_come_from_the_urdf():
    assert set(LIMITS) == set(pr.UPPER_JOINTS)
    for lo, hi, vel in LIMITS.values():
        assert lo < hi and vel > 0
    assert LIMITS["l_shoulder_roll"][0] >= 0 and LIMITS["r_shoulder_roll"][1] <= 0   # outward only


def test_rest_pose_is_zero():
    q = pr.raw_angles(person(), None, mirror=False, limits=LIMITS)
    assert all(abs(v) < 1e-9 for v in q.values())


@pytest.mark.parametrize("seed", range(20))
def test_round_trip_any_camera_pose(seed):
    rng = np.random.default_rng(seed)
    left = (rng.uniform(-2.5, 0.9), rng.uniform(0.0, 1.3), rng.uniform(-2.2, -0.05))
    right = (rng.uniform(-2.5, 0.9), rng.uniform(-1.3, 0.0), rng.uniform(-2.2, -0.05))
    head = (rng.uniform(-1.2, 1.2), rng.uniform(-0.5, 0.5))
    lm = person({"l": left, "r": right}, head, random_rotation(rng), rng.normal(size=3))
    q = pr.raw_angles(lm, None, mirror=False, limits=LIMITS)
    want = dict(zip(pr.UPPER_JOINTS, (*left, *right, *head)))
    for j in pr.UPPER_JOINTS:
        assert q[j] == pytest.approx(want[j], abs=1e-6), j


def test_mirror_swaps_sides():
    lm = person({"l": (0.0, 1.2, 0.0)}, head=(0.5, 0.0))           # person raises their left arm sideways
    q = pr.raw_angles(lm, None, mirror=True, limits=LIMITS)
    assert q["r_shoulder_roll"] == pytest.approx(-1.2)              # the robot facing them raises its right arm
    assert q["l_shoulder_roll"] == pytest.approx(0.0)
    assert q["neck_yaw"] == pytest.approx(-0.5)


def test_overhead_arm_unwraps_to_negative_pitch():
    q = pr.raw_angles(person({"l": (-3.0, 0.0, 0.0)}), None, mirror=False, limits=LIMITS)
    assert q["l_shoulder_pitch"] == pytest.approx(-3.0)


def test_hidden_landmarks_hold_the_previous_value():
    lm = person({"l": (-1.0, 0.5, -1.0)})
    vis = np.ones(pr.N_LANDMARKS)
    vis[pr.L_WRIST] = 0.1
    prev = {j: 0.3 for j in pr.UPPER_JOINTS}
    q = pr.raw_angles(lm, vis, mirror=False, prev=prev, limits=LIMITS)
    assert q["l_elbow"] == 0.3 and q["l_shoulder_pitch"] == 0.3
    assert q["r_elbow"] == pytest.approx(0.0)


def test_retargeter_clamps_and_limits_speed():
    rt = pr.Retargeter(LIMITS, mirror=False, speed_scale=0.5)
    wild = person({"l": (-3.0, 2.5, -2.2), "r": (0.9, -2.5, -2.2)}, head=(1.4, 0.9))
    q0 = rt.update(wild, None, 0.0)                                 # first frame: no jump
    assert all(q0[j] == rt._clamp(j, 0.0) for j in pr.UPPER_JOINTS)
    dt = 1 / 30
    prev = q0
    for k in range(1, 300):
        q = rt.update(wild, None, k * dt)
        for j in pr.UPPER_JOINTS:
            lo, hi, vel = LIMITS[j]
            assert lo - 1e-12 <= q[j] <= hi + 1e-12
            assert abs(q[j] - prev[j]) <= 0.5 * vel * dt + 1e-9
        prev = q
    assert q["head_pitch"] == pytest.approx(LIMITS["head_pitch"][1], abs=1e-3)   # settles on the limit


def test_clips_retarget_within_limits():
    import pose_clips
    rt = pr.Retargeter(LIMITS)
    fr = pose_clips.frames("all")
    assert len(fr) == int(sum(30 * d for d, _ in pose_clips.CLIPS.values()))
    for t, lm, vis in fr:
        q = rt.update(lm, vis, t)
    assert all(LIMITS[j][0] <= q[j] <= LIMITS[j][1] for j in pr.UPPER_JOINTS)


def test_one_euro_converges_and_smooths():
    f = pr.OneEuro(min_cutoff=1.0, beta=0.0)
    rng = np.random.default_rng(0)
    out = [f(1.0 + 0.05 * rng.normal(), 1 / 30) for _ in range(300)]
    assert np.mean(out[-60:]) == pytest.approx(1.0, abs=0.02)
    assert np.std(out[-60:]) < 0.05 / 2


def test_node_reads_the_first_person_from_a_mediapipe_result():
    import pose_imitation_node as node                              # no ROS or MediaPipe import at module level
    from types import SimpleNamespace as NS
    pts = [NS(x=i, y=-i, z=0.5 * i, visibility=None if i == 3 else 0.9) for i in range(pr.N_LANDMARKS)]
    lm, vis = node.landmarks_of(NS(pose_world_landmarks=[pts]))
    assert lm.shape == (pr.N_LANDMARKS, 3) and lm[2].tolist() == [2, -2, 1.0]
    assert vis[3] == 1.0 and vis[4] == pytest.approx(0.9)
    assert node.landmarks_of(NS(pose_world_landmarks=[])) is None

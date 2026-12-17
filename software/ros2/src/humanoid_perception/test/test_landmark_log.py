"""landmark_log.py: a take saved and loaded gives back the same frames, and the retarget gives the same joint angles
from the loaded take as from the live frames.

    python3 -m pytest software/ros2/src/humanoid_perception/test/test_landmark_log.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import landmark_log as ll  # noqa: E402
import pose_clips  # noqa: E402
import pose_retarget as pr  # noqa: E402


def live_frames():
    """Clip frames as the webcam viewer sees them, float32 like MediaPipe: every 10th without a person, then no
    hand, one hand and two hands in turn."""
    rng = np.random.default_rng(1)
    out = []
    for k, (t, lm, vis) in enumerate(pose_clips.frames("all")):
        lm, vis = lm.astype(np.float32).astype(float), vis.astype(np.float32).astype(float)
        xy = rng.random((pr.N_LANDMARKS, 2)).astype(np.float32).astype(float)
        found = None if k % 10 == 9 else (lm, vis, {}, xy)
        sides = ll.SIDES[:k % 3]
        hands = {s: rng.normal(0, 0.05, (ll.N_HAND, 3)).astype(np.float32).astype(float) for s in sides}
        hand_xy = [rng.random((ll.N_HAND, 2)).astype(np.float32).astype(float) for _ in range(k % 3)]
        out.append((t, found, hands, hand_xy))
    return out


def save(frames, path, **meta):
    rec = ll.Recorder()
    for f in frames:
        rec.add(*f)
    rec.save(path, **meta)


def test_round_trip(tmp_path):
    live = live_frames()
    save(live, tmp_path / "take.npz", pose_model="full")
    meta, back = ll.load(tmp_path / "take.npz")
    assert meta == {"version": ll.VERSION, "pose_model": "full"}
    assert len(back) == len(live)
    for (t, found, hands, hand_xy), (t2, found2, hands2, hand_xy2) in zip(live, back):
        assert t == t2
        assert (found is None) == (found2 is None)
        if found:
            for a, b in zip(found[:2] + found[3:], found2[:2] + found2[3:]):
                np.testing.assert_array_equal(a, b)
        assert hands.keys() == hands2.keys()
        for s in hands:
            np.testing.assert_array_equal(hands[s], hands2[s])
        assert len(hand_xy2) == min(len(hand_xy), 2)
        for a, b in zip(hand_xy, hand_xy2):
            np.testing.assert_array_equal(a, b)


def test_replay_gives_the_live_angles(tmp_path):
    live = live_frames()
    save(live, tmp_path / "take.npz")
    _, back = ll.load(tmp_path / "take.npz")
    limits = {j: (-3.0, 3.0, 3.0) for j in pr.UPPER_JOINTS}
    runs = []
    for frames in (live, back):
        r = pr.Retargeter(limits)
        runs.append([r.update(f[0], f[1], t) if f else dict(r.q) for t, f, _, _ in frames])
    assert runs[0] == runs[1]


def test_rejects_bad_takes(tmp_path):
    rec = ll.Recorder()
    rec.add(1.0, None, {}, [])
    with pytest.raises(ValueError):
        rec.add(1.0, None, {}, [])
    rec.save(tmp_path / "old.npz")
    with np.load(tmp_path / "old.npz") as z:
        cols = {k: z[k] for k in ll.KEYS}
    np.savez(tmp_path / "old.npz", meta=np.array(json.dumps({"version": 0})), **cols)
    with pytest.raises(ValueError, match="version"):
        ll.load(tmp_path / "old.npz")

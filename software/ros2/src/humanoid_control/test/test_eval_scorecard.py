"""eval_scorecard: the reference gait (action 0) gets every criterion; the helpers count gait events right."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("mujoco")
S = pytest.importorskip("eval_scorecard")


def test_debounce_drops_flicker_shorter_than_three_steps():
    c = np.array([1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], bool)
    assert S.debounce(c).tolist() == [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1]


def test_merge_takes_the_worst_joint_and_the_mean_elsewhere():
    m = S.merge([{"torque_j": [0.2, 0.9], "margin_j": [30.0, 4.0], "slip_mm_s": 2.0},
                 {"torque_j": [0.5, 0.1], "margin_j": [10.0, 8.0], "slip_mm_s": 4.0}])
    assert m == {"torque_j": [0.5, 0.9], "margin_j": [10.0, 4.0], "slip_mm_s": 3.0}


def test_reference_gait_walks_and_gets_scored():
    name, falls, n, rows = S.worker(("zero:dynamic", "fwd_1", [0], 150, 0.0))
    assert (name, falls, n) == ("fwd_1", 0, 1)
    r = rows[0]
    assert 0.0 < r["cot_mech"] < r["cot_servo"]          # the rail energy carries the mechanical work and the loss
    assert 0.0 < r["leg_a_200ms"] < r["legs_a_200ms"]
    assert r["clearance_mm"] > 0.0 and 0.0 <= r["slip_mm_s"] and 50.0 < r["contact_match_pct"] <= 100.0
    assert len(r["torque_j"]) == len(S.gait.JOINTS) and max(r["torque_j"]) <= 1.0 + 1e-9

"""eval_gates: gate 1 on the reference gait (action 0), short: every command scored, the verdict lists its fails."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("mujoco")
g = pytest.importorskip("eval_gates")


def test_gate1_scores_every_command_and_lists_fails():
    res = g.gate1("zero", n_episodes=1, steps=100, workers=2)
    assert set(res["commands"]) == set(g.COMMANDS)
    stand = res["commands"]["stand"]
    assert stand["falls"] == 0 and stand["lift_mm"] < g.LIFT_MM          # action 0 at command 0 stands
    assert stand["track_vref"] < 0.1
    assert res["pass"] == (not res["fails"])
    assert 0.0 < res["servo"]["mean_max"] < res["servo"]["peak_max"] <= 1.0 + 1e-9
    assert res["servo"]["hf_max"] < g.HF_MAX                         # the reference gait does not chatter


def test_chatter_share_separates_a_smooth_command_from_a_jittery_one():
    import numpy as np
    t = np.arange(500) * 0.02
    smooth = 0.3 * np.sin(2 * np.pi * 0.5 * t)[:, None] * np.ones((1, 3))   # a gait-sized joint swing
    jitter = smooth + np.radians(1.0) * np.sign(np.sin(2 * np.pi * 12 * t))[:, None]     # 1 deg at 12 Hz
    assert g.hf_share(smooth, 0.02) < 0.05 < g.HF_MAX < g.hf_share(jitter, 0.02)

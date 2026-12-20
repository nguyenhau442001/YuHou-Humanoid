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

"""train_campaign: the stop rules and the diagnosis, on made-up generations (no training)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
t = pytest.importorskip("train_campaign")


def gen(k, comp, push=50.0, clip=0.1, std=0.3, dr=1.0):
    scores = {c: 80.0 for c in t.CRITERIA}
    scores["push"] = push
    return {"gen": k, "iter": 500 * (k + 1), "composite": comp, "scores": scores, "clip": clip, "std": std,
            "dr": dr, "fall": 0.1}


def test_keeps_going_while_it_improves():
    assert t.verdict([gen(k, 50 + 3 * k) for k in range(10)]) is None


def test_stall_after_patience_without_min_gain():
    gens = [gen(0, 60)] + [gen(k, 61.5) for k in range(1, 7)]       # +1.5 < min_gain 2 for 6 generations
    assert t.verdict(gens).startswith("stall")
    assert t.verdict(gens[:-1]) is None                              # 5 generations: not yet


def test_regression_needs_two_generations_under_the_best():
    gens = [gen(k, 60 + k, push=70.0) for k in range(4)]
    assert t.verdict(gens + [gen(4, 64, push=55.0)]) is None
    assert t.verdict(gens + [gen(4, 64, push=55.0), gen(5, 65, push=55.0)]).startswith("regression: push")


def test_training_anomalies_stop_it():
    assert t.verdict([gen(0, 50, std=0.02)]).startswith("training: action std")
    assert t.verdict([gen(0, 50, clip=0.35)]).startswith("training: clip")


def test_diagnosis_points_at_the_weak_spots():
    md = t.diagnosis([gen(0, 50, push=40.0, dr=0.6, clip=0.28), gen(1, 51, push=42.0, dr=0.7, clip=0.29)], "stall")
    assert md.startswith("# Campaign stopped: stall") and "| 1 | 1000 | 51 |" in md
    assert t.HINTS["push"] in md and t.HINTS["dr"] in md and t.HINTS["clip"] in md
    assert "- push: first 40.0, best 42.0, last 42.0" in md


def test_a_chattering_generation_is_never_best():
    """rank(): gate-1 chatter over HF_MAX loses to any smooth generation, whatever the composite; then fewer gate-1
    fails, then the composite. The diagnosis shows gate 1's columns and points at the chatter."""
    res = {"fall_rate": 0.0, "servo": {"hf_max": 0.7},
           "commands": {"fwd_1": {"track_vref": 0.05, "turn_wref": 0.0},
                        "turn_l": {"track_vref": 0.1, "turn_wref": 0.2}}}
    loud = gen(1, 90)
    loud["gate1"] = t.gate1_summary(res)
    assert loud["gate1"] == {"fall_rate": 0.0, "track": 0.2, "chatter": 0.7, "fails": 1}
    quiet = gen(0, 70)
    quiet["gate1"] = t.gate1_summary({**res, "fall_rate": 0.02, "servo": {"hf_max": 0.2}})
    assert quiet["gate1"]["fails"] == 1 and max([quiet, loud], key=t.rank) is quiet
    assert max([gen(0, 70), gen(1, 90)], key=t.rank)["composite"] == 90       # no gate 1: the composite alone
    md = t.diagnosis([quiet, loud], "stall")
    assert "g1 chatter" in md and "| 0.7 |" in md and t.HINTS["chatter"] in md and "gen 0" in md

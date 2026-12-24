#!/usr/bin/env python3
"""One long training run that stops itself when it stops improving, and says why.

The run trains from a detached git worktree at --tag (never from the checkout being edited): optionally
--distill-iters iterations with a teacher, then one continuous PPO run (optimizer and normalizer kept). Every
--gen-iters iterations (a generation) it scores the latest policy with eval_yuhou_policy (ten criteria, the same
tag's code) and a quick gate 1 (eval_gates, --gate1-episodes per command: falls, tracking, chatter) and appends
runs/<name>/campaign/generations.jsonl; the best policy (rank()) is kept as best.onnx. It stops,
kills the trainer and writes diagnosis.md when:
  stall       the composite has not beaten its best by --min-gain within --patience generations
  regression  one criterion is --drop points under its best for two generations running
  training    action std under 0.05 (exploration collapsed), clip fraction over 0.3 for a whole generation
              (steps too large), or the trainer died
It never changes a setting by itself: the diagnosis is for the owner to read.

    python3 train_campaign.py --tag feat/rl-eval-10 --name s6 -- --arch mlp --privileged-critic --perception \\
        --residual --domain-rand --dr-curriculum --dr-start 0.2 --cmd-curriculum --num-envs 64 --workers 9
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
RUNS = REPO / "software" / "ai" / "runs"
SCRIPTS = Path("software/ros2/src/humanoid_control/scripts")
sys.path.insert(0, str(HERE))
from eval_yuhou_policy import CRITERIA  # noqa: E402
from eval_gates import FALL_MAX, HF_MAX, TRACK_REF  # noqa: E402

HINTS = {   # symptom -> where to look first
    "dr": "the randomization curriculum never reached level 1: rewards or randomization too hard for the policy",
    "clip": "PPO clips > 0.3 of its samples: the learning rate is too large for this network",
    "std": "the action std collapsed: exploration is gone (entropy coefficient, log_std floor)",
    "push": "pushes: the push model (yuhou_rl_config RANDOMIZE push_*) or the reward for staying upright",
    "slope": "slopes: slope randomization (slope_prob, slope_deg) and the pitch-lean reward",
    "fall": "falls under random commands: compare the training fall rate with this one (sim-to-eval gap?)",
    "vx": "forward tracking: tracking weights against the posture and style terms (REWARD_TASK / STYLE)",
    "vy": "sidestep tracking: lat_vel weight, the sidestep share of sample_command",
    "wz": "turn tracking: ang_vel weight and the reference gait's turn plan",
    "slip": "foot slip: foot_slip weight, floor friction range, the swing reference",
    "chatter": "gate-1 command chatter above 5 Hz: action_smooth weight, the lr schedule (--desired-kl)",
    "gate1": "gate-1 falls or tracking: compare with the composite's fall / vx vy wz (random commands vs fixed)",
}


def gate1_summary(res):
    """The quick gate 1 (eval_gates.gate1 result) in a generation: fall rate, worst tracking (V_REF, turns W_REF),
    chatter (deg RMS above 5 Hz, policy part) and how many of the three break their gate threshold."""
    track = max(max(r["track_vref"], r["turn_wref"]) for r in res["commands"].values())
    g = {"fall_rate": res["fall_rate"], "track": round(track, 3), "chatter": round(res["servo"]["hf_max"], 3)}
    g["fails"] = int(g["fall_rate"] >= FALL_MAX) + int(track >= TRACK_REF) + int(g["chatter"] >= HF_MAX)
    return g


def rank(g):
    """Sort key of a generation, highest best: no chatter over the gate first, then the fewest gate-1 fails, then
    the composite, so a chattering generation never beats a smooth one (a generation without gate 1: composite)."""
    q = g.get("gate1")
    return (q is None or q["chatter"] < HF_MAX, -(q or {"fails": 0})["fails"], g["composite"])


def verdict(gens, patience=6, min_gain=2.0, drop=10.0):
    """Why to stop after these generations (dicts with composite, scores, clip, std), or None."""
    comp, mark = [g["composite"] for g in gens], 0         # mark: the last generation that gained min_gain
    for k, c in enumerate(comp):
        if c >= comp[mark] + min_gain:
            mark = k
    if len(gens) - 1 - mark >= patience:
        return f"stall: no composite gain of {min_gain} over generation {mark} ({comp[mark]}) in {patience}"
    if len(gens) >= 3:
        for c in CRITERIA:
            top = max(g["scores"][c] for g in gens[:-2])
            if all(g["scores"][c] < top - drop for g in gens[-2:]):
                return f"regression: {c} {gens[-1]['scores'][c]} is {drop}+ under its best {top}, twice"
    if gens[-1]["std"] < 0.05:
        return f"training: action std {gens[-1]['std']:.3f} collapsed"
    if gens[-1]["clip"] > 0.3:
        return f"training: clip fraction {gens[-1]['clip']:.2f} over a whole generation"
    return None


def diagnosis(gens, reason):
    """Markdown: why it stopped, every generation, first / best / last per criterion, and where to look."""
    head = "| gen | iter | composite | " + " | ".join(CRITERIA) + " | dr | train fall | clip | std | g1 fall | " \
        "g1 track | g1 chatter |"
    rows = [head, "|" + "---|" * (len(CRITERIA) + 10)]
    for g in gens:
        q = g.get("gate1") or {"fall_rate": "", "track": "", "chatter": ""}
        rows.append(f"| {g['gen']} | {g['iter']} | {g['composite']} | "
                    + " | ".join(str(g["scores"][c]) for c in CRITERIA)
                    + f" | {g['dr']:.2f} | {g['fall']:.2f} | {g['clip']:.2f} | {g['std']:.3f} | {q['fall_rate']} | "
                    f"{q['track']} | {q['chatter']} |")
    weak = sorted(CRITERIA, key=lambda c: gens[-1]["scores"][c])[:3]
    look = [HINTS[c] for c in weak if gens[-1]["scores"][c] < 90]
    if gens[-1]["dr"] < 1.0:
        look.insert(0, HINTS["dr"])
    if gens[-1]["clip"] > 0.25:
        look.append(HINTS["clip"])
    if gens[-1]["std"] < 0.1:
        look.append(HINTS["std"])
    q = gens[-1].get("gate1")
    if q and q["chatter"] >= HF_MAX:
        look.insert(0, HINTS["chatter"])
    if q and (q["fall_rate"] >= FALL_MAX or q["track"] >= TRACK_REF):
        look.append(HINTS["gate1"])
    best = max(gens, key=rank)
    span = [f"- {c}: first {gens[0]['scores'][c]}, best {max(g['scores'][c] for g in gens)}, "
            f"last {gens[-1]['scores'][c]}" for c in CRITERIA]
    return "\n".join([f"# Campaign stopped: {reason}", "", *rows, "",
                      f"Best (gate-1 chatter, gate-1 fails, composite): gen {best['gen']}", "",
                      "## Criteria", *span, "",
                      "## Where to look first", *[f"- {s}" for s in look or ["nothing stands out: read the table"]],
                      ""])


def train_stats(log, lo, hi):
    """Mean clip fraction and last action std, DR level and training fall rate over iterations (lo, hi]."""
    rows = [r for r in csv.DictReader(open(log)) if lo < int(r["iter"]) <= hi]
    falls = [float(r["fall_rate"]) for r in rows if r["fall_rate"]]   # empty when no episode ended
    return {"clip": float(np.mean([float(r["clip_frac"]) for r in rows])), "std": float(rows[-1]["action_std"]),
            "dr": float(rows[-1]["dr_level"]), "fall": float(np.mean(falls or [0.0]))}


def last_iter(log):
    try:
        return int(open(log).read().strip().splitlines()[-1].split(",")[0])
    except (OSError, IndexError, ValueError):
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="git tag (or commit) the run trains and is scored on")
    ap.add_argument("--name", required=True, help="run name: runs/<name>, worktree YuHou-runs/<name>")
    ap.add_argument("--gen-iters", type=int, default=500)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--min-gain", type=float, default=2.0)
    ap.add_argument("--drop", type=float, default=10.0)
    ap.add_argument("--generations", type=int, default=0, help="> 0: stop after this many (an A/B at equal budget)")
    ap.add_argument("--gate1-episodes", type=int, default=10, help="quick gate 1 per generation, episodes per command"
                    " (0: off, best by composite alone)")
    ap.add_argument("--teacher", help="ONNX to distill from first (runs/... path)")
    ap.add_argument("--distill-iters", type=int, default=300)
    ap.add_argument("train_args", nargs=argparse.REMAINDER, help="-- then train_yuhou_ppo.py arguments")
    args = ap.parse_args()
    targs = [a for a in args.train_args if a != "--"] + ["--version-tag", args.name]

    wt = REPO.parent / "YuHou-runs" / args.name
    if not wt.exists():
        subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q", "--detach", str(wt), args.tag], check=True)
        (wt / "software/ai/runs").symlink_to(RUNS)
    run, out = RUNS / args.name, RUNS / args.name / "campaign"
    out.mkdir(parents=True, exist_ok=True)
    log = run / "train_log.csv"
    train = [sys.executable, str(SCRIPTS / "train_yuhou_ppo.py")] + targs

    if args.teacher and last_iter(log) < args.distill_iters:
        subprocess.run(train + ["--iterations", str(args.distill_iters), "--teacher-onnx", args.teacher,
                                "--distill-coef", "1.0"], cwd=wt, check=True)
        shutil.copy(run / "ckpt_latest.pt", run / "ckpt_distilled.pt")
    resume = ["--resume-checkpoint", str(run / "ckpt_latest.pt")] if (run / "ckpt_latest.pt").exists() else []
    proc = subprocess.Popen(train + ["--iterations", "1000000"] + resume, cwd=wt,
                            stdout=open(run / "stdout.log", "a"), stderr=subprocess.STDOUT)
    hist = out / "generations.jsonl"
    gens = [json.loads(s) for s in open(hist)] if hist.exists() else []
    try:
        reason = watch(proc, wt, run, gens, args)
    except Exception as e:       # an eval that fails stops the campaign too, with the trainer
        reason = f"campaign error: {e!r}"
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=60)
    (out / "diagnosis.md").write_text(diagnosis(gens, reason) if gens else f"# Campaign stopped: {reason}\n")
    print(f"[campaign] stopped: {reason} -> {out / 'diagnosis.md'}", flush=True)


def watch(proc, wt, run, gens, args):
    """Score every generation until a stop rule fires; return its reason."""
    log, out = run / "train_log.csv", run / "campaign"
    nxt = (gens[-1]["iter"] if gens else last_iter(log)) + args.gen_iters
    reason = None
    while reason is None:
        time.sleep(30)
        if proc.poll() is not None:
            return f"training: the trainer exited with code {proc.returncode} (see stdout.log)"
        if last_iter(log) < nxt:
            continue
        snap = out / f"gen_{len(gens):03d}.onnx"
        shutil.copy(run / "policy_latest.onnx", snap)
        res = json.loads(subprocess.run([sys.executable, str(SCRIPTS / "eval_yuhou_policy.py"), str(snap)], cwd=wt,
                                        check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
        g = {"gen": len(gens), "iter": nxt, "composite": res["composite"], "scores": res["scores"],
             **train_stats(log, nxt - args.gen_iters, nxt)}
        if args.gate1_episodes > 0:     # exits 1 on a fail: read the JSON, not the code
            q = out / f"gen_{len(gens):03d}.gate1.json"
            subprocess.run([sys.executable, str(SCRIPTS / "eval_gates.py"), str(snap), "--episodes",
                            str(args.gate1_episodes), "--workers", "2", "--json", str(q)], cwd=wt, capture_output=True)
            g["gate1"] = gate1_summary(json.load(open(q)))
        gens.append(g)
        open(out / "generations.jsonl", "a").write(json.dumps(g) + "\n")
        best = max(gens, key=rank)
        if best is g:
            shutil.copy(snap, out / "best.onnx")
        print(f"[campaign] gen {g['gen']} iter {nxt}: composite {g['composite']} gate1 {g.get('gate1')} "
              f"(best gen {best['gen']}) dr {g['dr']:.2f} clip {g['clip']:.2f}", flush=True)
        reason = verdict(gens, args.patience, args.min_gain, args.drop)
        if reason is None and len(gens) == args.generations:
            reason = f"done: {args.generations} generations"
        nxt += args.gen_iters
    return reason


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()

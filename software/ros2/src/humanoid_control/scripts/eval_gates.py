#!/usr/bin/env python3
"""Gate evaluation of the sim-to-real roadmap (docs/rl/ROADMAP.md), on the current code.

Gate 1: each command of COMMANDS, EPISODES episodes of 10 s at randomization level 1 with the training pushes
(every 5-6 s), fixed seeds. Pass: falls < 1 %, tracking error < 0.1 m/s and < 0.3 V_REF (turns: < 0.3 W_REF), and
at command 0 no sole rises more than LIFT_MM above where it stood after the first second. Tracking compares the
episode's mean body-frame velocity (after the first second) with the command, RMS over episodes: the quasi-static
gait surges and stops within each 2.7 s step, so its instantaneous speed swings ~V_REF around any command.

    python3 eval_gates.py runs/s6_f2/policy_latest.onnx            # or "zero": the reference gait, action 0
    python3 eval_gates.py zero --episodes 20 --json out.json
"""
import argparse
import json
from multiprocessing import Pool
import os
import sys

import numpy as np

import yuhou_policy_io as io
import yuhou_rl_env as E

COMMANDS = {   # (vx, vy, wz) in V_REF, V_REF, W_REF
    "stand": (0.0, 0.0, 0.0), "fwd_0.5": (0.5, 0.0, 0.0), "fwd_1": (1.0, 0.0, 0.0), "fwd_1.5": (1.5, 0.0, 0.0),
    "back_1": (-1.0, 0.0, 0.0), "side_l": (0.0, 0.4, 0.0), "side_r": (0.0, -0.4, 0.0),
    "turn_l": (0.0, 0.0, 0.8), "turn_r": (0.0, 0.0, -0.8), "walk_turn": (0.8, 0.0, 0.3),
}
SCALE = np.array([io.V_REF, io.V_REF, io.W_REF])
EPISODES, STEPS, SETTLE_S, CHUNK = 100, 500, 1.0, 25
FALL_MAX, TRACK_MS, TRACK_REF, LIFT_MM = 0.01, 0.1, 0.3, 5.0


def policy(onnx):
    """obs -> action: an ONNX session, or zeros (the reference gait alone)."""
    if onnx == "zero":
        return None, {"residual": True, "straight_line": False, "perception": True, "action_scale": io.ACTION_SCALE}
    import onnxruntime as ort
    from yuhou_rl_node import read_policy_meta
    sess = ort.InferenceSession(onnx)
    return sess, read_policy_meta(sess)


def episodes(task):
    """Worker: run seeds of one command; return falls, the summed squared error of each episode's mean velocity
    (m/s, m/s, rad/s) and the episode count, the largest sole lift (mm) after the first second."""
    onnx, name, seeds, steps = task
    sess, meta = policy(onnx)
    env = E.YuHouEnv(domain_rand=True, perturb_prob=0.06, use_residual=meta["residual"], max_episode_steps=steps,
                     straight_line=meta["straight_line"], use_perception=meta["perception"],
                     action_scale=meta["action_scale"])
    cmd = np.array(COMMANDS[name]) * SCALE
    falls, err2, n, lift = 0, np.zeros(3), 0, 0.0
    for seed in seeds:
        np.random.seed(seed)
        obs, base, v = env.reset(command=cmd), None, []
        for t in range(steps):
            act = np.zeros(env.act_dim) if sess is None else \
                sess.run(None, {sess.get_inputs()[0].name: obs[None, :env.obs_dim].astype(np.float32)})[0][0]
            obs, _, term, trunc, _ = env.step(act)
            if (t + 1) * env.control_dt > SETTLE_S:
                soles = env.data.xpos[env.sole_ids, 2].copy()
                base = soles if base is None else base
                lift = max(lift, 1000.0 * float(np.max(soles - base)))
                R = env.data.xmat[env.base_id].reshape(3, 3)
                v.append(np.append((R.T @ env.data.qvel[env.va:env.va + 3])[:2],
                                   (R.T @ env.data.qvel[env.va + 3:env.va + 6])[2]))
            if term or trunc:
                falls += int(term)
                break
        if v and not term:
            err2 += (np.mean(v, axis=0) - env.command) ** 2
            n += 1
    return name, falls, err2, n, lift


def gate1(onnx, n_episodes=EPISODES, steps=STEPS, workers=None, seed=0):
    """Per command: fall rate, tracking RMS (m/s and V_REF; turns rad/s and W_REF), sole lift; and the verdict."""
    tasks = [(onnx, name, list(range(seed + s, seed + min(s + CHUNK, n_episodes))), steps)
             for name in COMMANDS for s in range(0, n_episodes, CHUNK)]
    with Pool(workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
        out = pool.map(episodes, tasks)
    rows = {}
    for name in COMMANDS:
        parts = [o for o in out if o[0] == name]
        falls, n = sum(p[1] for p in parts), sum(p[3] for p in parts)
        rms = np.sqrt(sum(p[2] for p in parts) / max(n, 1))
        lin = float(np.hypot(rms[0], rms[1]))
        rows[name] = {"falls": falls, "fall_rate": falls / n_episodes, "track_ms": lin, "track_vref": lin / io.V_REF,
                      "turn_wref": float(rms[2] / io.W_REF), "lift_mm": max(p[4] for p in parts)}
    fails = [f"{k}: falls {r['falls']}/{n_episodes}" for k, r in rows.items() if r["fall_rate"] >= FALL_MAX]
    fails += [f"{k}: tracking {r['track_ms']:.4f} m/s = {r['track_vref']:.2f} V_REF" for k, r in rows.items()
              if r["track_ms"] >= TRACK_MS or r["track_vref"] >= TRACK_REF]
    fails += [f"{k}: turn {r['turn_wref']:.2f} W_REF" for k, r in rows.items()
              if COMMANDS[k][2] and r["turn_wref"] >= TRACK_REF]
    if rows["stand"]["lift_mm"] >= LIFT_MM:
        fails.append(f"stand: a sole lifted {rows['stand']['lift_mm']:.1f} mm")
    return {"policy": onnx, "episodes": n_episodes, "seed": seed, "commands": rows, "pass": not fails,
            "fails": fails}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help='an .onnx file, or "zero" (the reference gait, action 0)')
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--json", help="also write the result here")
    args = ap.parse_args()
    res = gate1(args.policy, args.episodes, workers=args.workers or None)
    print(f"gate 1 {args.policy}: {'PASS' if res['pass'] else 'FAIL'}")
    print(f"{'command':<10} {'falls':>7} {'m/s':>8} {'V_REF':>6} {'W_REF':>6} {'lift mm':>8}")
    for k, r in res["commands"].items():
        print(f"{k:<10} {r['falls']:>7} {r['track_ms']:>8.4f} {r['track_vref']:>6.2f} {r['turn_wref']:>6.2f} "
              f"{r['lift_mm']:>8.1f}")
    for f in res["fails"]:
        print("  fail:", f)
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":       # set-iteration order reaches the physics: fix it
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

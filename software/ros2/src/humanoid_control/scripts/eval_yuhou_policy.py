#!/usr/bin/env python3
"""Fixed evaluation of trained policies: the yardstick between runs (the training reward is not one, its terms
change). Every policy gets the same seed, randomization level, pushes and commands: --episodes episodes of the
training env at --dr, actions = the actor mean. Reports per policy:
  fall_rate   episodes that ended in a fall
  track_rms   RMS error of the step-averaged base velocity (vx, vy, wz) the reward scores, in units of the reference
              gait's speed V_REF and turn rate W_REF, after the first second of each episode
  slip_mm_s   mean horizontal speed of a foot while it bears weight (both control steps over CONTACT_N)

Usage: python3 eval_yuhou_policy.py runs/s3_omni/policy_latest.onnx runs/s4_mlp512/policy_latest.onnx [--json f]
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yuhou_mujoco as mm  # noqa: E402
import yuhou_policy_io as io  # noqa: E402
import yuhou_rl_env as E  # noqa: E402
from yuhou_rl_node import read_policy_meta  # noqa: E402

CONTACT_N = 1.0         # N: a foot bears weight above this normal force (heel + toe pads)
SETTLE_S = 1.0          # s: tracking is scored after the first second of an episode


def feet(env):
    """(horizontal position, bears weight) of the left and right sole."""
    f = mm.foot_forces(env.model, env.data, env.prefix)
    return [(env.data.xpos[s][:2].copy(), f[2 * k] + f[2 * k + 1] > CONTACT_N) for k, s in enumerate(env.sole_ids)]


def evaluate(onnx_path, episodes=64, dr=1.0, perturb_prob=0.06, seed=0, steps=500):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    meta = read_policy_meta(sess)
    np.random.seed(seed)
    env = E.YuHouEnv(domain_rand=True, perturb_prob=perturb_prob, use_residual=meta["residual"],
                     straight_line=meta["straight_line"], use_perception=meta["perception"], max_episode_steps=steps)
    env.dr_level = dr
    dt, scale = env.control_dt, np.array([io.V_REF, io.V_REF, io.W_REF])
    falls, err2, n_err, slip, n_slip = 0, np.zeros(3), 0, 0.0, 0
    for _ in range(episodes):
        obs, prev = env.reset(), feet(env)
        for t in range(steps):
            act = sess.run(None, {sess.get_inputs()[0].name: obs[None, :env.obs_dim].astype(np.float32)})[0][0]
            obs, _, term, trunc, _ = env.step(act)
            if (t + 1) * dt > SETTLE_S:
                err2 += ((env.v_avg - env.command) / scale) ** 2
                n_err += 1
            cur = feet(env)
            for (p0, on0), (p1, on1) in zip(prev, cur):
                if on0 and on1:
                    slip += float(np.linalg.norm(p1 - p0)) / dt
                    n_slip += 1
            prev = cur
            if term or trunc:
                falls += int(term)
                break
    return {"policy": str(onnx_path), "episodes": episodes, "dr": dr, "seed": seed,
            "fall_rate": round(falls / episodes, 3),
            "track_rms": [round(float(v), 3) for v in np.sqrt(err2 / max(n_err, 1))],
            "slip_mm_s": round(1000.0 * slip / max(n_slip, 1), 2)}


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":       # the env iterates sets: without a fixed hash seed runs differ
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", nargs="+", help="policy ONNX files")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--dr", type=float, default=1.0, help="randomization level, fixed (training ramps it)")
    ap.add_argument("--perturb-prob", type=float, default=0.06, help="push chance per control step (train default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="also write the results to this file")
    args = ap.parse_args()
    out = [evaluate(p, args.episodes, args.dr, args.perturb_prob, args.seed) for p in args.onnx]
    for r in out:
        print(json.dumps(r))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

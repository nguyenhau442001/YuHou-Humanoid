#!/usr/bin/env python3
"""Watch a training run: N robots in one MuJoCo window walk the run's newest policy, reloaded each time the trainer
saves it, under the run's current randomization and command levels (train_log.csv) and the training command mix.
A fallen robot restarts on its own. The trainer is not touched: this is a separate process on one CPU core.

    mjpython src/humanoid_control/scripts/yuhou_watch.py s6_f2            # macOS needs mjpython for the viewer
    mjpython src/humanoid_control/scripts/yuhou_watch.py s6_f2 --n 9 --push 0.06 --speed 2
"""
import argparse
import csv
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

import yuhou_rl_env as E
from yuhou_rl_node import read_policy_meta

RUNS = Path(__file__).resolve().parents[5] / "software" / "ai" / "runs"


def levels(log):
    """(randomization level, command level) the trainer last logged; its dr_level runs 0-2 under --cmd-curriculum."""
    try:
        L = float(list(csv.DictReader(open(log)))[-1]["dr_level"])
    except (OSError, IndexError, KeyError, ValueError):
        return 1.0, 1.0
    return min(L, 1.0), float(np.clip(L - 1.0, 0.0, 1.0)) if L > 1.0 else 1.0


def load(onnx):
    """The policy, or None while the trainer is still writing the file."""
    try:
        return ort.InferenceSession(str(onnx))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run name under software/ai/runs, or a path to an .onnx")
    ap.add_argument("--n", type=int, default=16, help="robots, on a 1 m grid")
    ap.add_argument("--push", type=float, default=0.0, help="> 0: push each robot every 5-6 s, as --perturb-prob")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    args = ap.parse_args()
    onnx = Path(args.run) if args.run.endswith(".onnx") else RUNS / args.run / "policy_latest.onnx"
    log = onnx.parent / "train_log.csv"

    if not onnx.exists():
        raise SystemExit(f"no policy at {onnx}")
    while (sess := load(onnx)) is None:                # the trainer may be writing it right now
        time.sleep(1.0)
    stamp = onnx.stat().st_mtime
    meta = read_policy_meta(sess)
    scene = E.YuHouScene(args.n, domain_rand=True, perturb_prob=args.push, use_residual=meta["residual"],
                         straight_line=meta["straight_line"], use_perception=meta["perception"],
                         action_scale=meta["action_scale"], action_bound=meta["action_bound"], ref_gait=meta["gait"])
    obs, dim, checked = [o for o in scene.reset()], scene.env0.obs_dim, 0.0
    with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
        side = int(np.ceil(np.sqrt(args.n))) - 1
        viewer.cam.lookat[:] = [side / 2, side / 2, 0.15]
        viewer.cam.distance, viewer.cam.elevation = 1.2 + 0.9 * side, -25
        while viewer.is_running():
            t0 = time.time()
            if t0 - checked > 5.0:                       # new policy and curriculum levels, every 5 s
                checked = t0
                if onnx.stat().st_mtime != stamp and (new := load(onnx)) is not None:
                    sess, stamp = new, onnx.stat().st_mtime
                    print(f"[watch] reloaded {onnx.name} ({time.ctime(stamp)})", flush=True)
                dr, cmd = levels(log)
                for e in scene.envs:
                    e.dr_level, e.cmd_level = dr, cmd
            act = sess.run(None, {sess.get_inputs()[0].name: np.array([o[:dim] for o in obs], np.float32)})[0]
            for k, (o, _, term, trunc, _) in enumerate(scene.step(act)):
                obs[k] = scene.envs[k].reset() if term or trunc else o
            viewer.sync()
            time.sleep(max(0.0, scene.env0.control_dt / args.speed - (time.time() - t0)))


if __name__ == "__main__":
    main()

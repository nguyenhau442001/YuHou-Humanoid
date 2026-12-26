#!/usr/bin/env python3
"""Fixed evaluation of trained policies: the yardstick between runs (the training reward is not one, its terms
change). Every policy gets the same seed, randomization level, pushes and commands; actions = the actor mean.
Ten criteria, each scored 0-100, and their mean (composite):
  1-5  --episodes episodes of the training env at --dr, random commands:
       fall      100 x (1 - fall rate)
       vx vy wz  100 x (1 - RMS error) of the step-averaged base velocity the reward scores, in units of the
                 reference gait's speed V_REF and turn rate W_REF, after the first second of each episode
       slip      100 x (1 - foot slip / SLIP_REF): slip = mean horizontal speed of a foot while it bears weight
  6-10 the nominal robot (sensor noise on) walking straight at V_REF; score = % of episodes without a fall:
       push      a 0.1 s push at 2 s, 6 directions x PUSH_N
       ice       floor friction ICE_MU
       slope     SLOPE_DEG up and down
       payload   PAYLOAD_KG on the base
       sensor    one FSR pad dead (each in turn) and the slowest command latency
--ramps adds real ramps (a heightfield, yuhou_rl_terrain; gravity stays vertical), the nominal robot walking straight at
V_REF, % of episodes without a fall, reported apart ("ramps") so the composite stays comparable across runs:
       up_5 down_5 up_8 down_8   flat pad, ramp up or down along x, then flat on the top (bottom)
       cross_5 cross_8           a side slope fading in past the pad, rising to the left and right in turn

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
import sim_realism  # noqa: E402
import yuhou_rl_env as E  # noqa: E402
from yuhou_rl_node import read_policy_meta  # noqa: E402

CONTACT_N = 1.0         # N: a foot bears weight above this normal force (heel + toe pads)
SETTLE_S = 1.0          # s: tracking is scored after the first second of an episode
SLIP_REF = 40.0         # mm/s: the slip that scores 0
PUSH_N, ICE_MU, SLOPE_DEG, PAYLOAD_KG = (4.0, 7.0, 10.0), 0.3, 8.0, 0.25
RAMPS = {"up_5": ("ramp", 5.0, 1.0), "down_5": ("ramp", 5.0, -1.0), "up_8": ("ramp", 8.0, 1.0),
         "down_8": ("ramp", 8.0, -1.0), "cross_5": ("cross", 5.0, None), "cross_8": ("cross", 8.0, None)}
RAMP_EPISODES = 4
CRITERIA = ("fall", "vx", "vy", "wz", "slip", "push", "ice", "slope", "payload", "sensor")


def feet(env):
    """(horizontal position, bears weight) of the left and right sole."""
    f = mm.foot_forces(env.model, env.data, env.prefix)
    return [(env.data.xpos[s][:2].copy(), f[2 * k] + f[2 * k + 1] > CONTACT_N) for k, s in enumerate(env.sole_ids)]


def run(sess, env, episodes, steps, setup=None, command=None):
    """Episodes of env under the policy; setup(env, k) changes episode k after its reset. Returns falls, the summed
    squared tracking error and its count, the summed slip and its count."""
    dt, scale = env.control_dt, io.speed_scale()
    falls, err2, n_err, slip, n_slip = 0, np.zeros(3), 0, 0.0, 0
    hist = io.ObsHistory(sess.get_inputs()[0].shape[-1] // env.obs_dim, env.obs_dim)    # --history
    for k in range(episodes):
        obs = env.reset(command=command)
        hist.reset()
        if setup:
            setup(env, k)
        prev = feet(env)
        for t in range(steps):
            if setup and t == min(100, steps // 2) and getattr(env, "push", None) is not None:
                env.apply_perturbation(env.push, duration_steps=5)
            act = sess.run(None, {sess.get_inputs()[0].name: hist(obs[:env.obs_dim]).astype(np.float32)})[0][0]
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
    return falls, err2, n_err, slip, n_slip


def _push(env, k):
    a = 2 * np.pi * (k % 6) / 6
    env.push = PUSH_N[k // 6] * np.array([np.cos(a), np.sin(a), 0.0])


def _slope(env, k):
    s = np.radians(SLOPE_DEG if k % 2 else -SLOPE_DEG)
    env.model.opt.gravity[:] = [-9.81 * np.sin(s), 0.0, -9.81 * np.cos(s)]


def _sensor(env, k):
    env.real.fsr_dead[:] = np.arange(4) == k % 4
    env.real.latency = sim_realism.LATENCY[1]


SCENARIOS = {"push": (3 * 6, _push), "ice": (8, lambda env, k: env.set_friction(ICE_MU)), "slope": (8, _slope),
             "payload": (8, lambda env, k: env.model.body_mass.__setitem__(env.base_id, env.orig_mass + PAYLOAD_KG)),
             "sensor": (8, _sensor)}


def _ramp(kind, deg, sign):
    """Setup of a RAMPS scenario: one ramp up (or down) along x with no way back, or a side slope."""
    return lambda env, k: env.terrain.set(kind, deg, sign if sign is not None else (1.0 if k % 2 else -1.0),
                                          top=10.0)


def ramps(sess, kw, seed=0, steps=500, n=RAMP_EPISODES):
    """% of episodes without a fall in each RAMPS scenario."""
    out = {}
    for name, spec in RAMPS.items():
        np.random.seed(seed)
        env = E.YuHouEnv(domain_rand=False, realism=True, terrain=True, **kw)
        out[name] = round(100.0 * (1 - run(sess, env, n, steps, _ramp(*spec), np.array([io.V_REF, 0.0, 0.0]))[0] / n),
                          1)
    return out


def evaluate(onnx_path, episodes=64, dr=1.0, perturb_prob=0.06, seed=0, steps=500, scenario_episodes=None,
             with_ramps=False):
    """The ten criteria for one policy. scenario_episodes: cap the episodes of criteria 6-10 (tests). with_ramps:
    add the RAMPS scenarios ("ramps", not in the composite)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    meta = read_policy_meta(sess)
    kw = dict(use_residual=meta["residual"], straight_line=meta["straight_line"], use_perception=meta["perception"],
              action_scale=meta["action_scale"], action_bound=meta["action_bound"], max_episode_steps=steps,
              ref_gait=meta["gait"])
    np.random.seed(seed)
    env = E.YuHouEnv(domain_rand=True, perturb_prob=perturb_prob, **kw)
    env.dr_level = dr
    falls, err2, n_err, slip, n_slip = run(sess, env, episodes, steps)
    rms = np.sqrt(err2 / max(n_err, 1))
    slip_mm_s = 1000.0 * slip / max(n_slip, 1)
    scores = {"fall": 100.0 * (1 - falls / episodes), "slip": 100.0 * max(0.0, 1 - slip_mm_s / SLIP_REF),
              **{c: 100.0 * max(0.0, 1 - float(e)) for c, e in zip(("vx", "vy", "wz"), rms)}}
    for name, (n, setup) in SCENARIOS.items():
        n = min(n, scenario_episodes or n)
        np.random.seed(seed)
        env = E.YuHouEnv(domain_rand=False, realism=True, **kw)
        scores[name] = 100.0 * (1 - run(sess, env, n, steps, setup, np.array([io.V_REF, 0.0, 0.0]))[0] / n)
    scores = {c: round(scores[c], 1) for c in CRITERIA}
    extra = {"ramps": ramps(sess, kw, seed, steps, min(RAMP_EPISODES, scenario_episodes or RAMP_EPISODES))} \
        if with_ramps else {}
    return {"policy": str(onnx_path), "episodes": episodes, "dr": dr, "seed": seed,
            "composite": round(float(np.mean(list(scores.values()))), 1), "scores": scores,
            "fall_rate": round(falls / episodes, 3), "track_rms": [round(float(v), 3) for v in rms],
            "slip_mm_s": round(slip_mm_s, 2), **extra}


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
    ap.add_argument("--ramps", action="store_true", help="also walk the RAMPS scenarios (real ramps)")
    args = ap.parse_args()
    out = [evaluate(p, args.episodes, args.dr, args.perturb_prob, args.seed, with_ramps=args.ramps) for p in args.onnx]
    for r in out:
        print(json.dumps(r))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

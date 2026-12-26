#!/usr/bin/env python3
"""Gate evaluation of the sim-to-real roadmap (docs/rl/ROADMAP.md), on the current code.

Gate 1: each command of COMMANDS, EPISODES episodes of 10 s at randomization level 1 with the training pushes
(every 5-6 s), fixed seeds; each episode starts standing on the floor (no spawn drop: the robot starts from
FixStand, as in gate 3). Pass: falls < 1 %, tracking error < 0.1 m/s and < 0.3 V_REF (turns: < 0.3 W_REF), and
at command 0 no sole rises more than LIFT_MM above where it stood after the first second, outside a push and the
PUSH_CLEAR_S after it (owner, 2026-12-26: a 6-7 N push rocks the robot onto a foot edge). Tracking compares the
episode's mean body-frame velocity with the command, RMS over episodes; the mean is taken over whole gait cycles
from the first second on: the quasi-static gait surges and stops within each 2.7 s step, and its pelvis sways
+-3.5 cm sideways once a 5.4 s cycle, so a window ending mid-cycle reads ~0.4 V_REF of sideways speed.

    python3 eval_gates.py runs/s6_f2/policy_latest.onnx            # or "zero": the reference gait, action 0
    python3 eval_gates.py zero --episodes 20 --json out.json
    python3 eval_gates.py zero:dynamic                              # the dynamic reference gait (yuhou_dyngait)
    python3 eval_gates.py runs/s6_f2/policy_latest.onnx --gate 2      # the stress sweep

Gate 2: the gate-1 episodes with friction, link mass, CoM, latency and push ranges widened STRESS-fold. Pass: falls
< 10 % at 1.5x, and no cliff: the rise from 1.25x to 1.5x is at most max(2 x the rise from 1x to 1.25x, 3 points).
"""
import argparse
import json
from multiprocessing import Pool
import os
import sys

import mujoco
import numpy as np

import yuhou_policy_io as io
import yuhou_rl_env as E

COMMANDS = {   # (vx, vy, wz) in the policy's gait's V_REF, V_REF, W_REF, clipped to its envelope (command())
    "stand": (0.0, 0.0, 0.0), "fwd_0.5": (0.5, 0.0, 0.0), "fwd_1": (1.0, 0.0, 0.0), "fwd_1.5": (1.5, 0.0, 0.0),
    "back_1": (-1.0, 0.0, 0.0), "side_l": (0.0, 0.4, 0.0), "side_r": (0.0, -0.4, 0.0),
    "turn_l": (0.0, 0.0, 0.8), "turn_r": (0.0, 0.0, -0.8), "walk_turn": (0.8, 0.0, 0.3),
}
EPISODES, STEPS, SETTLE_S, CHUNK, PUSH_CLEAR_S = 100, 500, 1.0, 25, 1.0
FALL_MAX, TRACK_MS, TRACK_REF, LIFT_MM = 0.01, 0.1, 0.3, 5.0
STRESS, STRESS_FALL_MAX, CLIFF_PTS = (1.0, 1.25, 1.5), 0.10, 3.0
PEAK_MAX, MEAN_MAX, HF_HZ = 0.70, 0.30, 5.0     # servo health: |torque| / stall, peak and mean; chatter above 5 Hz
HF_MAX = 0.25      # chatter: deg RMS above HF_HZ of the policy's part of a joint command (command - reference
#                    gait); half the servo deadband (sim_realism). The reference itself carries ~0.25-0.6 deg there
#                    (corners between its smoothstep segments, the fast knee swing): reported, not gated.


def cycle_mean(v, dt):
    """Mean of v over the whole gait cycles from its start (all of v if shorter than one cycle)."""
    n = int(round(io.PHASE_PERIOD / dt))
    return np.mean(v[:len(v) // n * n] if len(v) >= n else v, axis=0)


def hf_share(targets, dt):
    """RMS (deg) of the content above HF_HZ, the worst joint (each joint detrended)."""
    x = np.asarray(targets) - np.linspace(targets[0], targets[-1], len(targets))
    f = np.fft.rfft(x, axis=0)
    f[np.fft.rfftfreq(len(x), dt) <= HF_HZ] = 0.0
    return float(np.degrees(np.sqrt(np.mean(np.fft.irfft(f, len(x), axis=0) ** 2, axis=0))).max())


def command(name):
    """COMMANDS[name] in m/s and rad/s of the active gait (io.set_gait), inside its envelope."""
    return io.clip_command(np.array(COMMANDS[name]) * io.speed_scale())


def policy(onnx):
    """obs -> action: an ONNX session, or zeros (the reference gait alone; "zero:dynamic" the dynamic gait), and
    its metadata; sets this process's gait to the policy's."""
    if onnx.startswith("zero"):
        sess, meta = None, {"residual": True, "straight_line": False, "perception": True,
                            "action_scale": io.ACTION_SCALE, "action_bound": 0.0, "gait": onnx[5:] or "quasi"}
    else:
        import onnxruntime as ort
        from yuhou_rl_node import read_policy_meta
        sess = ort.InferenceSession(onnx)
        meta = read_policy_meta(sess)
    io.set_gait(meta["gait"])
    return sess, meta


def episodes(task):
    """Worker: run seeds of one command; return falls, the summed squared error of each episode's mean velocity
    (m/s, m/s, rad/s) and the episode count, the largest sole lift (mm) after the first second of an episode that
    did not fall, outside pushes (PUSH_CLEAR_S); servo health:
    per joint the peak and summed |torque| / stall at 1 kHz with the sample count, the 99.9th percentile of the
    worst joint's load, and the commands' high-frequency share of each episode."""
    onnx, name, seeds, steps, stress = task
    sess, meta = policy(onnx)
    env = E.YuHouEnv(domain_rand=True, perturb_prob=0.06, use_residual=meta["residual"], max_episode_steps=steps,
                     straight_line=meta["straight_line"], use_perception=meta["perception"],
                     action_scale=meta["action_scale"], action_bound=meta["action_bound"], ref_gait=meta["gait"])
    env.stress = stress
    hist = io.ObsHistory(sess.get_inputs()[0].shape[-1] // env.obs_dim if sess else 1, env.obs_dim)   # --history
    cmd = command(name)
    falls, err2, n, lift = 0, np.zeros(3), 0, 0.0
    peak, load, ms, worst, hf = np.zeros(len(io.STALL_NM)), np.zeros(len(io.STALL_NM)), 0, [], []
    for seed in seeds:
        np.random.seed(seed)
        obs, base, v, targets, resid, up = env.reset(command=cmd, tilt_angle=(0.0, 0.0)), None, [], [], [], 0.0
        pushed = -STEPS
        hist.reset()
        for t in range(steps):
            act = np.zeros(env.act_dim) if sess is None else \
                sess.run(None, {sess.get_inputs()[0].name: hist(obs[:env.obs_dim]).astype(np.float32)})[0][0]
            env.act(act)
            if env.data.xfrc_applied[env.base_id, :3].any():
                pushed = t
            for _ in range(env.decimation):
                env.substep()
                mujoco.mj_step(env.model, env.data)
                tau = np.abs(env.data.actuator_force[env.all_act_ids]) / io.STALL_NM
                peak, load, ms = np.maximum(peak, tau), load + tau, ms + 1
                worst.append(tau.max())
            obs, _, term, trunc, _ = env.finish(act)
            targets.append(env.targets.copy())
            resid.append(env.targets - env.action_map.ref)
            if (t + 1) * env.control_dt > SETTLE_S:
                soles = env.data.xpos[env.sole_ids, 2].copy()
                base = soles if base is None else base
                if (t - pushed) * env.control_dt > PUSH_CLEAR_S:
                    up = max(up, 1000.0 * float(np.max(soles - base)))
                R = env.data.xmat[env.base_id].reshape(3, 3)
                v.append(np.append((R.T @ env.data.qvel[env.va:env.va + 3])[:2],
                                   (R.T @ env.data.qvel[env.va + 3:env.va + 6])[2]))
            if term or trunc:
                falls += int(term)
                break
        if v and not term:                                       # a fall counts once, as a fall
            err2 += (cycle_mean(v, env.control_dt) - env.command) ** 2
            n += 1
            lift = max(lift, up)
        hf.append((hf_share(resid, env.control_dt), hf_share(targets, env.control_dt)))
    return name, falls, err2, n, lift, peak, load, ms, float(np.percentile(worst, 99.9)), hf


def gate1(onnx, n_episodes=EPISODES, steps=STEPS, workers=None, seed=0, stress=1.0):
    """Per command: fall rate, tracking RMS (m/s and V_REF; turns rad/s and W_REF), sole lift; and the verdict."""
    policy(onnx)                # V_REF, W_REF of the policy's gait
    tasks = [(onnx, name, list(range(seed + s, seed + min(s + CHUNK, n_episodes))), steps, stress)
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
    servo = {"peak": np.max([o[5] for o in out], axis=0), "mean": sum(o[6] for o in out) / sum(o[7] for o in out),
             "p999": max(o[8] for o in out), "hf_max": float(np.max([h[0] for o in out for h in o[9]])),
             "hf_total": float(np.max([h[1] for o in out for h in o[9]]))}
    joints = io.gait.JOINTS
    servo = {"peak_max": float(servo["peak"].max()), "peak_joint": joints[int(servo["peak"].argmax())],
             "mean_max": float(servo["mean"].max()), "mean_joint": joints[int(servo["mean"].argmax())],
             "p999": servo["p999"], "hf_max": servo["hf_max"], "hf_total": servo["hf_total"]}
    fails = [f"{k}: falls {r['falls']}/{n_episodes}" for k, r in rows.items() if r["fall_rate"] >= FALL_MAX]
    fails += [f"{k}: tracking {r['track_ms']:.4f} m/s = {r['track_vref']:.2f} V_REF" for k, r in rows.items()
              if r["track_ms"] >= TRACK_MS or r["track_vref"] >= TRACK_REF]
    fails += [f"{k}: turn {r['turn_wref']:.2f} W_REF" for k, r in rows.items()
              if COMMANDS[k][2] and r["turn_wref"] >= TRACK_REF]
    if rows["stand"]["lift_mm"] >= LIFT_MM:
        fails.append(f"stand: a sole lifted {rows['stand']['lift_mm']:.1f} mm")
    if servo["peak_max"] >= PEAK_MAX:
        fails.append(f"servo peak {servo['peak_max']:.2f} stall ({servo['peak_joint']})")
    if servo["mean_max"] >= MEAN_MAX:
        fails.append(f"servo mean {servo['mean_max']:.2f} stall ({servo['mean_joint']})")
    if servo["hf_max"] >= HF_MAX:
        fails.append(f"command chatter: {servo['hf_max']:.2f} deg RMS above {HF_HZ:g} Hz")
    return {"policy": onnx, "episodes": n_episodes, "seed": seed, "commands": rows, "servo": servo,
            "fall_rate": sum(r["falls"] for r in rows.values()) / (n_episodes * len(rows)),
            "pass": not fails, "fails": fails}


def gate2(onnx, n_episodes=EPISODES, steps=STEPS, workers=None, seed=0):
    """Fall rate over every command at each STRESS level; pass: < STRESS_FALL_MAX at the widest, no cliff."""
    falls = [gate1(onnx, n_episodes, steps, workers, seed, k)["fall_rate"] for k in STRESS]
    rise = [100 * (b - a) for a, b in zip(falls, falls[1:])]
    fails = [f"falls {100 * falls[-1]:.1f} % at {STRESS[-1]}x"] if falls[-1] >= STRESS_FALL_MAX else []
    if rise[-1] > max(2 * rise[-2], CLIFF_PTS):
        fails.append(f"cliff: +{rise[-1]:.1f} points from {STRESS[-2]}x to {STRESS[-1]}x after +{rise[-2]:.1f}")
    return {"policy": onnx, "stress": list(STRESS), "fall_rate": falls, "pass": not fails, "fails": fails}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help='an .onnx file, or "zero" (the reference gait, action 0)')
    ap.add_argument("--gate", type=int, default=1, choices=(1, 2))
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--json", help="also write the result here")
    args = ap.parse_args()
    if args.gate == 2:
        res = gate2(args.policy, args.episodes, workers=args.workers or None)
        print(f"gate 2 {args.policy}: {'PASS' if res['pass'] else 'FAIL'}")
        for k, f in zip(res["stress"], res["fall_rate"]):
            print(f"  stress {k:.2f}x: falls {100 * f:.1f} %")
        for f in res["fails"]:
            print("  fail:", f)
        if args.json:
            json.dump(res, open(args.json, "w"), indent=1)
        sys.exit(0 if res["pass"] else 1)
    res = gate1(args.policy, args.episodes, workers=args.workers or None)
    print(f"gate 1 {args.policy}: {'PASS' if res['pass'] else 'FAIL'}")
    print(f"{'command':<10} {'falls':>7} {'m/s':>8} {'V_REF':>6} {'W_REF':>6} {'lift mm':>8}")
    for k, r in res["commands"].items():
        print(f"{k:<10} {r['falls']:>7} {r['track_ms']:>8.4f} {r['track_vref']:>6.2f} {r['turn_wref']:>6.2f} "
              f"{r['lift_mm']:>8.1f}")
    sv = res["servo"]
    print(f"servo: peak {sv['peak_max']:.2f} ({sv['peak_joint']}), p99.9 {sv['p999']:.2f}, mean {sv['mean_max']:.2f}"
          f" ({sv['mean_joint']}) of stall; above {HF_HZ:g} Hz: policy part {sv['hf_max']:.3f}, whole command"
          f" {sv['hf_total']:.3f} deg RMS (worst episode and joint)")
    for f in res["fails"]:
        print("  fail:", f)
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":       # set-iteration order reaches the physics: fix it
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

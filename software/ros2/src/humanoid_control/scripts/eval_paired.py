#!/usr/bin/env python3
"""Paired comparison of two policies with common random numbers (CRN): every episode seed gives both policies the
same robot, floor, sensor noise, push (time, direction, force, length) and hurdles, so a seed that is hard for one is
hard for the other and the fall-rate difference has less variance than two independent samples (Law and Kelton,
Simulation Modeling and Analysis, ch. 11; Glasserman and Yao 1992). The gate-1 episodes (eval_gates) on its distinct
commands; pushes and hurdles draw from their own streams, so a hurdle met by one policy alone (a state-dependent draw)
does not shift the other draws. Decision: exact McNemar on the discordant episodes (eval_stats).

    python3 eval_paired.py A.onnx B.onnx --episodes 100 --workers 2 --json out.json
"""
import argparse
import json
from multiprocessing import Pool
import os
import sys

import mujoco
import numpy as np

import eval_gates as G
import eval_stats as S
import yuhou_policy_io as io
from yuhou_rl_config import RANDOMIZE as R
import yuhou_rl_env as E


class CrnEnv(E.YuHouEnv):
    """YuHouEnv whose pushes and hurdles draw from per-seed streams of their own; logs each push."""

    def crn(self, seed):
        self.push_rng = np.random.RandomState([seed, 1])
        self.hurdle_state = np.random.RandomState([seed, 2]).get_state()
        self.push_at, self.pushes = int(round(self.push_rng.uniform(*R["push_interval_s"]) / self.control_dt)), []

    def _disturb(self):
        if self.step_count >= self.push_at:       # the distribution of Randomize._disturb's force push
            r, k = self.push_rng, self.dr_level * self.stress * self.push_scale
            ang, mag, n = r.uniform(0, 2 * np.pi), r.uniform(*R["push_n"]) * k, r.randint(*R["push_steps"])
            self.perturb_force, self.perturb_steps_left = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0]), n
            self.push_at = self.step_count + int(round(r.uniform(*R["push_interval_s"]) / self.control_dt))
            xm = self.data.xmat[self.base_id].reshape(3, 3)
            yaw = np.arctan2(xm[1, 0], xm[0, 0])
            self.pushes.append({"t": self.step_count, "deg_body": float(np.degrees(ang - yaw) % 360), "N": float(mag),
                                "steps": n})
        g, p = np.random.get_state(), self.perturb_prob
        np.random.set_state(self.hurdle_state)
        self.perturb_prob = 0.0                   # Randomize._disturb: the force and the hurdles, no push draw
        super()._disturb()
        self.perturb_prob, self.hurdle_state = p, np.random.get_state()
        np.random.set_state(g)


def episodes(task):
    """Worker: one policy, one command, its seeds; per episode (seed, fell, fall step, squared tracking error of
    the cycle-mean velocity, the soles' heights and push log)."""
    onnx, name, seeds, steps, real2, emf, kp = task
    sess, meta = G.policy(onnx)
    env = CrnEnv(domain_rand=True, perturb_prob=0.06, use_residual=meta["residual"], max_episode_steps=steps,
                 straight_line=meta["straight_line"], use_perception=meta["perception"],
                 action_scale=meta["action_scale"], action_bound=meta["action_bound"], ref_gait=meta["gait"],
                 realism2=real2, servo_emf=emf, kp_scale=kp and (kp, kp))
    hist = io.ObsHistory(sess.get_inputs()[0].shape[-1] // env.obs_dim, env.obs_dim)
    cmd, out = G.command(name), []
    for seed in seeds:
        np.random.seed(seed)
        obs, v = env.reset(command=cmd, tilt_angle=(0.0, 0.0)), []
        env.crn(seed)
        hist.reset()
        term = False
        for t in range(steps):
            act = sess.run(None, {sess.get_inputs()[0].name: hist(obs[:env.obs_dim]).astype(np.float32)})[0][0]
            if env.step_count >= env.push_at:    # stance at the push: FSR heel + toe, left and right (obs 52..55)
                fsr = obs[52:56]
            env.act(act)
            for _ in range(env.decimation):
                env.substep()
                mujoco.mj_step(env.model, env.data)
            obs, _, term, trunc, _ = env.finish(act)
            if env.pushes and "fsr" not in env.pushes[-1]:
                env.pushes[-1]["fsr"] = [float(fsr[0] + fsr[1]), float(fsr[2] + fsr[3])]
            if (t + 1) * env.control_dt > G.SETTLE_S:
                Rm = env.data.xmat[env.base_id].reshape(3, 3)
                v.append(np.append((Rm.T @ env.data.qvel[env.va:env.va + 3])[:2],
                                   env.data.qvel[env.va + 5]))
            if term or trunc:
                break
        err = None if term or not v else float(np.sum((G.cycle_mean(v, env.control_dt) - env.command) ** 2))
        out.append({"seed": seed, "fell": bool(term), "t": t + 1, "err2": err,
                    "pushes": env.pushes})
    return onnx, name, out


def distinct_commands():
    """COMMANDS whose clipped command differs from every earlier one (fwd_1.5 clips to fwd_1 on the dynamic gait)."""
    seen, names = [], []
    for k in G.COMMANDS:
        c = tuple(np.round(G.command(k), 6))
        if c not in seen:
            seen.append(c)
            names.append(k)
    return names


def compare(a, b, n, steps, workers, seed0=0, chunk=10, real2=False, emf=False, kp=None):
    G.policy(a)
    names = distinct_commands()
    tasks = [(p, k, list(range(seed0 + s, seed0 + min(s + chunk, n))), steps, real2, emf, kp)
             for k in names for s in range(0, n, chunk) for p in (a, b)]
    with Pool(workers) as pool:
        res = pool.map(episodes, tasks)
    ep = {(p, k): [] for p in (a, b) for k in names}
    for p, k, o in res:
        ep[(p, k)] += o
    rows, fa, fb = {}, [], []
    for k in names:
        xa, xb = (np.array([e["fell"] for e in ep[(p, k)]]) for p in (a, b))
        fa += list(xa)
        fb += list(xb)
        rows[k] = {"falls_a": int(xa.sum()), "falls_b": int(xb.sum()), "both": int((xa & xb).sum()),
                   "a_only": int((xa & ~xb).sum()), "b_only": int((~xa & xb).sum())}
    xa, xb = np.array(fa, float), np.array(fb, float)
    var_ind = xa.var() + xb.var()
    var_pair = (xa - xb).var()
    bb, cc = int(((xa == 1) & (xb == 0)).sum()), int(((xa == 0) & (xb == 1)).sum())
    ea = np.array([e["err2"] for k in names for e in ep[(a, k)]], dtype=object)
    eb = np.array([e["err2"] for k in names for e in ep[(b, k)]], dtype=object)
    ok = np.array([x is not None and y is not None for x, y in zip(ea, eb)])
    da, db = np.sqrt(ea[ok].astype(float)), np.sqrt(eb[ok].astype(float))
    trk = {"rmse_a": float(np.sqrt(np.mean(da ** 2))), "rmse_b": float(np.sqrt(np.mean(db ** 2))),
           "mean_diff": float(np.mean(da - db)), "se_paired": float(np.std(da - db, ddof=1) / np.sqrt(ok.sum())),
           "se_indep": float(np.sqrt((np.var(da, ddof=1) + np.var(db, ddof=1)) / ok.sum())),
           "corr": float(np.corrcoef(da, db)[0, 1])}
    falls = {p: [dict(command=k, **e) for k in names for e in ep[(p, k)] if e["fell"]] for p in (a, b)}
    n_all = len(xa)
    return {"a": a, "b": b, "episodes_per_command": n, "commands": names, "n": n_all, "rows": rows,
            "falls_a": int(xa.sum()), "falls_b": int(xb.sum()), "a_only": bb, "b_only": cc,
            "both": int((xa * xb).sum()), "mcnemar_p": S.mcnemar(bb, cc),
            "cp95_a": S.cp_upper(int(xa.sum()), n_all), "cp95_b": S.cp_upper(int(xb.sum()), n_all),
            "var_reduction": float(var_ind / var_pair) if var_pair > 0 else None, "tracking": trk,
            "fall_episodes": falls}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--episodes", type=int, default=100, help="per distinct command")
    ap.add_argument("--steps", type=int, default=G.STEPS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--realism2", action="store_true", help="the training's servo path (PWM frame, sensor delay)")
    ap.add_argument("--servo-emf", action="store_true", help="servo back-EMF and rotor inertia (sim_realism emf)")
    ap.add_argument("--kp-scale", type=float, help="fixed servo stiffness factor on every joint")
    ap.add_argument("--json")
    args = ap.parse_args()
    r = compare(args.a, args.b, args.episodes, args.steps, args.workers, args.seed, real2=args.realism2,
                emf=args.servo_emf, kp=args.kp_scale)
    print(f"{'command':<10} {'A':>4} {'B':>4} {'both':>5} {'A only':>7} {'B only':>7}")
    for k, x in r["rows"].items():
        print(f"{k:<10} {x['falls_a']:>4} {x['falls_b']:>4} {x['both']:>5} {x['a_only']:>7} {x['b_only']:>7}")
    t = r["tracking"]
    print(f"falls A {r['falls_a']}/{r['n']} (95 % upper {r['cp95_a']:.4f}), B {r['falls_b']}/{r['n']} "
          f"({r['cp95_b']:.4f}); discordant A-only {r['a_only']} B-only {r['b_only']}, McNemar p {r['mcnemar_p']:.3f};"
          f" CRN variance reduction x{r['var_reduction'] or float('nan'):.2f}")
    print(f"tracking RMSE A {t['rmse_a']:.4f} B {t['rmse_b']:.4f} m/s; paired mean diff {t['mean_diff']:+.4f} "
          f"(SE paired {t['se_paired']:.4f}, independent {t['se_indep']:.4f}, corr {t['corr']:.2f})")
    for p, fl in r["fall_episodes"].items():
        for e in fl:
            pu = e["pushes"][-1] if e["pushes"] else {}
            print(f"  fall {os.path.basename(os.path.dirname(os.path.dirname(p)))} {e['command']} seed {e['seed']} "
                  f"t {e['t'] * 0.02:.2f} s push {pu.get('N', 0):.1f} N at {pu.get('t', 0) * 0.02:.2f} s "
                  f"{pu.get('deg_body', 0):.0f} deg body, FSR L/R {pu.get('fsr')}")
    if args.json:
        json.dump(r, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":       # set-iteration order reaches the physics: fix it
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

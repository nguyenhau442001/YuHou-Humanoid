#!/usr/bin/env python3
"""Falsification of a policy over its disturbance parameters by the cross-entropy method for rare events (Rubinstein
1997; de Boer et al. 2005), as adaptive importance sampling in AV testing (O'Kelly et al. 2018), then an unbiased
importance-sampling estimate of the fall rate under the nominal distribution P_F.

theta, each factor in [0, 1] and uniform under P_F (the gate-1 ranges, every factor on, one push an episode):
push direction in the body frame, push force (RANDOMIZE push_n), push time 5-6 s (> one 0.9 s gait cycle: every
phase), push length 2-4 control steps, floor slope +-10 deg about y, floor friction 0.2-1.2, payload 0-0.25 kg,
IMU and pot delay 5-15 ms. Everything else (the robot's draws, sensor noise) stays random by seed.
Proposal: 0.2 P_F + 0.8 x a product of Beta densities (defensive mixture, Hesterberg 1995: weights <= 5), the angle
re-centred on the elites' circular mean. Score: the largest torso tilt (deg) from the push on; a fall scores 90.
CE: --iters rounds of --batch episodes, elite share RHO, smoothing ALPHA; then --final episodes from the last
proposal give p = mean(fall x P_F / q) and its standard error.

    python3 eval_falsify.py policy.onnx --command side_l --workers 2 --json out.json
"""
import argparse
import json
from multiprocessing import Pool
import os
import sys

import mujoco
import numpy as np

import eval_gates as G
from eval_paired import CrnEnv
import yuhou_policy_io as io
from yuhou_rl_config import RANDOMIZE as R

NAMES = ("dir_deg", "push_n", "push_s", "push_steps", "slope_deg", "friction", "payload_kg", "delay_ms")
RHO, ALPHA, MIX = 0.2, 0.7, 0.2
_W = {}


def physical(u, offset):
    lo, hi = R["push_n"]
    return {"dir_deg": (offset + 360 * u[0]) % 360, "push_n": lo + (hi - lo) * u[1], "push_s": 5.0 + u[2],
            "push_steps": 2 + min(int(3 * u[3]), 2), "slope_deg": -10 + 20 * u[4], "friction": 0.2 + u[5],
            "payload_kg": 0.25 * u[6], "delay_ms": 5 + 10 * u[7]}


class ForcedEnv(CrnEnv):
    def force(self, th):
        """After reset: this episode's theta instead of its draws."""
        self.th = th
        self.set_friction(th["friction"])
        s = np.radians(th["slope_deg"])
        self.model.opt.gravity[:] = [-9.81 * np.sin(s), 0.0, -9.81 * np.cos(s)]
        self.model.body_mass[self.base_id] = self.orig_mass + th["payload_kg"]
        self.obs_delay = int(round(th["delay_ms"] / 1000 / self.model.opt.timestep))
        self.push_at = int(round(th["push_s"] / self.control_dt))

    def _disturb(self):
        if self.step_count == self.push_at:
            xm = self.data.xmat[self.base_id].reshape(3, 3)
            a = np.radians(self.th["dir_deg"]) + np.arctan2(xm[1, 0], xm[0, 0])
            self.perturb_force = self.th["push_n"] * np.array([np.cos(a), np.sin(a), 0.0])
            self.perturb_steps_left = self.th["push_steps"]
        g = np.random.get_state()
        np.random.set_state(self.hurdle_state)
        self.perturb_prob, p = 0.0, self.perturb_prob
        super(CrnEnv, self)._disturb()
        self.perturb_prob, self.hurdle_state = p, np.random.get_state()
        np.random.set_state(g)


def episode(task):
    """Worker: one episode at theta; (fell, score, gait clock angle at the push, FSR left and right at the push)."""
    onnx, name, seed, th = task
    if onnx not in _W:
        sess, meta = G.policy(onnx)
        env = ForcedEnv(domain_rand=True, perturb_prob=0.06, use_residual=meta["residual"],
                        max_episode_steps=G.STEPS, straight_line=meta["straight_line"],
                        use_perception=meta["perception"], action_scale=meta["action_scale"],
                        action_bound=meta["action_bound"], ref_gait=meta["gait"], realism2=True)
        _W[onnx] = sess, env, io.ObsHistory(sess.get_inputs()[0].shape[-1] // env.obs_dim, env.obs_dim)
    sess, env, hist = _W[onnx]
    np.random.seed(seed)
    obs = env.reset(command=G.command(name), tilt_angle=(0.0, 0.0))
    env.crn(seed)
    env.force(th)
    hist.reset()
    tilt, clock, fsr = 0.0, None, None
    for t in range(G.STEPS):
        if t == env.push_at:
            clock = float(np.degrees(np.arctan2(obs[50], obs[51])))
            fsr = [float(obs[52] + obs[53]), float(obs[54] + obs[55])]
        act = sess.run(None, {sess.get_inputs()[0].name: hist(obs[:env.obs_dim]).astype(np.float32)})[0][0]
        env.act(act)
        for _ in range(env.decimation):
            env.substep()
            mujoco.mj_step(env.model, env.data)
        obs, _, term, trunc, _ = env.finish(act)
        if t >= env.push_at:
            tilt = max(tilt, float(np.degrees(np.arccos(np.clip(env.data.xmat[env.base_id][8], -1, 1)))))
        if term or trunc:
            break
    return bool(term), 90.0 if term else tilt, clock, fsr


def beta_fit(u, w, old):
    """Weighted method-of-moments Beta per dimension, smoothed toward old (a, b)."""
    m = np.average(u, axis=0, weights=w)
    v = np.maximum(np.average((u - m) ** 2, axis=0, weights=w), 1e-4)
    c = np.maximum(m * (1 - m) / v - 1, 0.5)
    return ALPHA * np.stack([m * c, (1 - m) * c]) + (1 - ALPHA) * old


def q_pdf(u, ab):
    from scipy import stats
    return MIX + (1 - MIX) * np.prod(stats.beta.pdf(u, ab[0], ab[1]), axis=1)


def sample(rng, n, ab):
    u = rng.beta(ab[0], ab[1], (n, len(NAMES)))
    uni = rng.random(n) < MIX
    u[uni] = rng.random((uni.sum(), len(NAMES)))
    return np.clip(u, 1e-6, 1 - 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--command", default="side_l", choices=list(G.COMMANDS))
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--final", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--also", help="a second policy run on the final samples and seeds (paired IS difference)")
    ap.add_argument("--json")
    a = ap.parse_args()
    G.policy(a.policy)
    rng, ab, offset, log, seed = np.random.default_rng(0), np.ones((2, len(NAMES))), 0.0, [], 20000
    with Pool(a.workers) as pool:
        def run(u, off, tag, pol=a.policy):
            nonlocal seed
            th = [physical(x, off) for x in u]
            out = pool.map(episode, [(pol, a.command, seed + i, t) for i, t in enumerate(th)])
            seed += len(u) if pol == a.policy else 0
            log.extend({"stage": tag, **t, "fell": o[0], "score": o[1], "clock_deg": o[2], "fsr": o[3]}
                       for t, o in zip(th, out))
            return np.array([o[0] for o in out]), np.array([o[1] for o in out])
        for it in range(a.iters):
            u = sample(rng, a.batch, ab)
            fell, score = run(u, offset, f"ce{it}")
            w = 1.0 / q_pdf(u, ab)
            el = score >= np.quantile(score, 1 - RHO)
            ang = np.radians(offset + 360 * u[el, 0])
            new = np.degrees(np.arctan2(np.average(np.sin(ang), weights=w[el]),
                                        np.average(np.cos(ang), weights=w[el]))) - 180
            u[:, 0] = ((offset + 360 * u[:, 0] - new) % 360) / 360
            offset = new
            ab = beta_fit(u[el], w[el], ab)
            print(f"ce {it}: falls {fell.sum()}/{a.batch}, elite score >= {score[el].min():.1f} deg, means "
                  + ", ".join(f"{k} {v:.2f}" for k, v in physical(ab[0] / ab.sum(0), offset).items()), flush=True)
        u = sample(rng, a.final, ab)
        s0 = seed
        fell, _ = run(u, offset, "final")
        z = fell / q_pdf(u, ab)
        p, se = float(z.mean()), float(z.std(ddof=1) / np.sqrt(a.final))
        if a.also:
            seed = s0
            fb, _ = run(u, offset, "final_also", a.also)
            zb = fb / q_pdf(u, ab)
            d = z - zb
            print(f"also {a.also}: P_F(fall) {zb.mean():.4f} +- {zb.std(ddof=1) / np.sqrt(a.final):.4f}; paired "
                  f"difference {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(a.final):.4f} (falls {fell.sum()} vs "
                  f"{fb.sum()}, A only {int((fell & ~fb).sum())}, B only {int((~fell & fb).sum())})")
    print(f"IS estimate of P_F(fall) {p:.4f} +- {se:.4f} (1 SE) from {fell.sum()} falls in {a.final}; plain MC needs "
          f"~{int(p * (1 - p) / max(se, 1e-9) ** 2)} episodes for the same SE")
    res = {"policy": a.policy, "command": a.command, "p_fall": p, "se": se, "beta": ab.tolist(), "offset": offset,
           "episodes": log}
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

#!/usr/bin/env python3
"""Scorecard: report-only criteria beyond gate 1 (eval_gates) and the composite (eval_yuhou_policy); no pass / fail.
Each command of eval_gates.COMMANDS walks --episodes episodes of 10 s at gate 1's randomization level (no pushes by
default: steady-walk measures), plus a command step 0 -> fwd_1 -> 0. BANDS: proposed pass bands and their source.

    python3 eval_scorecard.py runs/s22_foot180/campaign/gen_000.onnx --workers 2 --json out.json [--sim-dt 0.004]
"""
import argparse
import json
from multiprocessing import Pool
import os
import sys

import mujoco
import numpy as np

import eval_gates as G
import yuhou_gait as gait
import yuhou_mujoco as mm
import yuhou_policy_io as io
import yuhou_rl_env as E
from yuhou_rl_config import CONTACT_N
from yuhou_rl_reward import TORQUE_SOFT

LIFT_ON = 0.003              # m: the reference plans a foot in swing above the other by this (dyngait lift 15 mm)
FSR_MAX = 20.0               # N: FSR402 top of range (sim_realism)
T_TRIP_C = 60.0              # deg C: firmware servo case trip (software/core/config.h)
LEG_A_200MS = 4.35           # A: per-leg 200 ms mean the power design is sized on (power_calc.md, x 1.4 < 7.5 A trip)
STEP_ON, STEP_OFF = 2.0, 6.0     # s: the step episode commands fwd_1 between these times, 0 outside
BANDS = {   # key: (op, value, source); proposed, report-only
    "rmse_vx_vref": ("<", 0.3, "gate-1 0.3 V_REF on a one-cycle moving mean"),
    "rmse_vy_vref": ("<", 0.3, "as vx"), "rmse_wz_wref": ("<", 0.3, "as vx, W_REF"),
    "heading_drift_deg_s": ("<", 0.5, "no magnetometer: heading holds by the gait alone"),
    "turn_err_pct": ("<", 30.0, "gate-1 0.3 W_REF"),
    "rise_s": ("<", 2 * 0.9, "two gait cycles"), "stop_s": ("<", 2 * 0.9, "two gait cycles"),
    "cot_mech": ("<", 1.6, "ASIMO c_mt (Collins 2005)"),
    "torque_over_soft_pct": ("<", 0.1, "legged_gym soft_torque_limit 0.8 (TORQUE_SOFT)"),
    "temp_ss_c": ("<", T_TRIP_C - 10, "firmware T_TRIP_C 60 minus 10 K"),
    "leg_a_200ms": ("<", LEG_A_200MS, "power_calc.md RL basis"),
    "legs_a_200ms": ("<", 2 * LEG_A_200MS * 0.75, "power_calc.md both legs x coincidence 0.75"),
    "pad_peak_n": ("<", FSR_MAX, "FSR402 range"), "foot_peak_bw": ("<", 2.0, "human walking GRF < 1.3 BW"),
    "limit_margin_pct": (">", 5.0, "legged_gym soft_dof_pos_limit 0.9"),
    "vel_peak_w0": ("<", 0.9, "legged_gym soft_dof_vel_limit, torque-speed curve"),
    "clearance_mm": (">", 10.0, "2/3 of dyngait lift 15 mm (Humanoid-Gym feet_clearance)"),
    "clearance_min_mm": (">", 5.0, "obstacle-free swing"),
    "slip_mm_s": ("<", 10.0, "0.25 of the composite's SLIP_REF"),
    "stride_cv_pct": ("<", 3.0, "human stride-time CV (Hausdorff 2005)"),
    "si_time_pct": ("<", 10.0, "symmetry index (Robinson 1987)"), "si_length_pct": ("<", 10.0, "as time"),
    "roll_rms_deg": ("<", 3.0, "legged_gym orientation"), "pitch_rms_deg": ("<", 3.0, "as roll"),
    "height_std_mm": ("<", 5.0, "legged_gym base_height"),
    "contact_match_pct": (">", 90.0, "walk-these-ways contact schedule"),
}
MAXK = ("leg_a_200ms", "legs_a_200ms", "pad_peak_n", "foot_peak_bw", "pad_sat_pct")
MINK = ("clearance_min_mm",)


def planned_swing(ref, roll):
    """Per foot (l, r): the reference pose plans it in swing (above the other sole by LIFT_ON)."""
    T = gait.MODEL.fk(dict(zip(gait.JOINTS, ref)), ("l_sole", "r_sole"))
    dz = (gait.Rx(roll) @ (T["l_sole"][1] - T["r_sole"][1]))[2]
    return dz > LIFT_ON, -dz > LIFT_ON


def rollout(env, sess, hist, cmd, steps, schedule=None):
    """One episode; per physics step torque, joint speed and pad forces, per control step the rest."""
    m = env.model
    dadr = np.array([m.jnt_dofadr[m.joint(env.prefix + j).id] for j in gait.JOINTS])
    boxes = [[g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == m.body(
        f"{env.prefix}{k}_ankle_roll_link").id] for k in "lr"]       # the foot's collision boxes
    obs, fast, slow, fell = env.reset(command=cmd, tilt_angle=(0.0, 0.0)), [], [], False
    hist.reset()
    for t in range(steps):
        if schedule:
            env.command = schedule(t * env.control_dt)
        act = np.zeros(env.act_dim) if sess is None else \
            sess.run(None, {sess.get_inputs()[0].name: hist(obs[:env.obs_dim]).astype(np.float32)})[0][0]
        env.act(act)
        for _ in range(env.decimation):
            env.substep()
            mujoco.mj_step(env.model, env.data)
            d = env.data
            fast.append(np.concatenate([d.actuator_force[env.all_act_ids], d.qvel[dadr],
                                        mm.foot_forces(env.model, d, env.prefix)]))
        obs, _, term, trunc, _ = env.finish(act)
        b, R = d.xpos[env.base_id], d.xmat[env.base_id].reshape(3, 3)
        pads, low = fast[-1][-4:], [min(d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g, 6:]) @ m.geom_size[g] for g in gb)
                                    for gb in boxes]      # lowest point of each sole (flat floor)
        slow.append(np.concatenate([b, d.qvel[env.va:env.va + 3], R.T @ d.qvel[env.va:env.va + 3],
                                    R.T @ d.qvel[env.va + 3:env.va + 6], [np.arctan2(R[2, 1], R[2, 2]),
                                    -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])],
                                    d.xpos[env.sole_ids, :2].ravel(), low, [pads[:2].sum() > CONTACT_N,
                                    pads[2:].sum() > CONTACT_N], planned_swing(env.action_map.ref,
                                    env.action_map.ref_roll), d.qpos[env.all_joint_qadr], act[:12], env.command]))
        if term or trunc:
            fell = bool(term)
            break
    return np.array(fast), np.array(slow), fell


def debounce(c, n=3):
    """Contact state that changes only after n control steps (60 ms) of the new reading."""
    out, state, run = np.empty_like(c), c[0], 0
    for i, x in enumerate(c):
        run = run + 1 if x != state else 0
        if run >= n:
            state, run = x, 0
        out[i] = state
    return out


def moving_mean(x, n):
    c = np.cumsum(np.concatenate([np.zeros_like(x[:1]), x]), axis=0)
    return (c[n:] - c[:-n]) / n


def episode_metrics(env, fast, slow, dt_fast):
    """Criteria of one episode that did not fall (columns as rollout packs them)."""
    dt, mass = env.control_dt, float(env.model.body_subtreemass[env.base_id])
    n_set, ncyc = int(G.SETTLE_S / dt), int(round(io.PHASE_PERIOD / dt))
    s, f = slow[n_set:], fast[int(G.SETTLE_S / dt_fast):]
    pos, vb, rpy, xy, low, plan = s[:, 0:3], s[:, 6:9], s[:, 12:15], s[:, 15:19], s[:, 19:21], s[:, 23:25] > .5
    raw = s[:, 21:23] > .5                       # bears weight (heel + toe pads), and debounced for gait events
    on = np.column_stack([debounce(raw[:, k]) for k in range(2)])
    q, act, cmd = s[:, 25:45], s[:, 45:57], s[-1, 57:60]
    tau, qd, pads = f[:, :20], f[:, 20:40], f[:, 40:44]
    scale, out = io.speed_scale(), {}
    vb = np.column_stack([vb[:, :2], s[:, 11]])
    err = moving_mean(vb, ncyc) - cmd if len(vb) > ncyc else vb - cmd
    out.update({f"rmse_{k}_{u}": float(np.sqrt(np.mean(err[:, i] ** 2)) / scale[i])
                for i, (k, u) in enumerate((("vx", "vref"), ("vy", "vref"), ("wz", "wref")))})
    yaw = np.unwrap(rpy[:, 2])
    T = len(yaw) * dt
    if cmd[2] == 0:
        out["heading_drift_deg_s"] = float(np.degrees(abs(yaw[-1] - yaw[0])) / T)
    else:
        out["turn_err_pct"] = float(100 * abs((yaw[-1] - yaw[0]) / (cmd[2] * T) - 1))
    p_mech = np.maximum(tau * qd, 0.0).sum(1)
    i_j = io.IDLE_A + io.STALL_A_PER_NM * np.abs(tau)
    w = int(round(0.2 / dt_fast))
    legs = [np.array([j in io.LEG_JOINTS and j[0] == side for j in gait.JOINTS]) for side in "lr"]
    dist = float(np.linalg.norm(pos[-1, :2] - pos[0, :2]))
    if np.hypot(cmd[0], cmd[1]) > 0 and dist > 0.05:
        out["cot_mech"] = float(p_mech.sum() * dt_fast / (mass * 9.81 * dist))
        out["cot_servo"] = float(io.SERVO_V * i_j.sum(1).sum() * dt_fast / (io.UBEC_EFF * mass * 9.81 * dist))
    u = np.abs(tau) / io.STALL_NM
    rng = env.model.jnt_range[[env.model.joint(env.prefix + j).id for j in gait.JOINTS]]
    w0 = env.real.w0 if env.real else np.full(20, np.inf)
    n10 = int(round(0.01 / dt_fast))
    pads = moving_mean(pads, n10)        # 10 ms means (pads, joint speed): impact loading, not solver spikes
    out.update(power_mech_w=float(p_mech.mean()), power_servo_w=float(io.SERVO_V * i_j.sum(1).mean()),
               torque_j=u.max(0), over_soft_j=100 * (u > TORQUE_SOFT).mean(0),
               temp_j=io.T_AMB + io.R_TH * io.P_STALL_W * (u ** 2).mean(0),      # io.ThermalModel, every joint
               vel_w0_j=(moving_mean(np.abs(qd), n10) / w0).max(0),
               margin_j=100 * np.minimum(q - rng[:, 0], rng[:, 1] - q).min(0) / (rng[:, 1] - rng[:, 0]),
               leg_a_200ms=float(max(moving_mean(i_j[:, m].sum(1), w).max() for m in legs)),
               legs_a_200ms=float(moving_mean(i_j[:, legs[0] | legs[1]].sum(1), w).max()),
               pad_peak_n=float(pads.max()), pad_sat_pct=float(100 * (pads >= FSR_MAX).mean()),
               foot_peak_bw=float(max(pads[:, :2].sum(1).max(), pads[:, 2:].sum(1).max()) / (mass * 9.81)))
    apex, strides, lengths = [], [[], []], [[], []]
    for k in range(2):
        z, c = low[:, k], on[:, k]
        edges = np.flatnonzero(np.diff(c.astype(int)))
        offs, tds = edges[c[edges]] + 1, edges[~c[edges]] + 1     # lift-off: on -> off; touch-down: off -> on
        for a in offs:
            b = tds[tds > a]
            if len(b) and b[0] - a > 2:
                apex.append(1000 * z[a:b[0]].max())
        strides[k] = np.diff(tds) * dt
        lengths[k] = np.linalg.norm(np.diff(xy[tds, 2 * k:2 * k + 2], axis=0), axis=1)
    slip = [np.linalg.norm(np.diff(xy[:, 2 * k:2 * k + 2], axis=0), axis=1)[raw[1:, k] & raw[:-1, k]] / dt
            for k in range(2)]
    out["slip_mm_s"] = float(1000 * np.mean(np.concatenate(slip))) if sum(map(len, slip)) else 0.0
    if np.any(np.abs(cmd) > 0):
        st = np.concatenate(strides)
        si = lambda a, b: float(200 * abs(a - b) / (a + b)) if a + b > 0 else np.nan      # noqa: E731
        if len(st) > 2 and min(map(len, strides)) and cmd[0] and not cmd[1] and not cmd[2]:    # straight walking
            out.update(stride_cv_pct=float(100 * st.std() / st.mean()),
                       si_time_pct=si(*map(np.mean, strides)), si_length_pct=si(*map(np.mean, lengths)))
        if apex:
            out.update(clearance_mm=float(np.mean(apex)), clearance_min_mm=float(np.min(apex)))
        out["contact_match_pct"] = float(100 * np.mean(raw == ~plan))
    acc = np.diff(s[:, 3:6], axis=0) / dt
    out.update(roll_rms_deg=float(np.degrees(np.sqrt(np.mean(rpy[:, 0] ** 2)))),
               pitch_rms_deg=float(np.degrees(np.sqrt(np.mean(rpy[:, 1] ** 2)))),
               height_std_mm=float(1000 * pos[:, 2].std()), ang_vel_xy_rms=float(np.sqrt(np.mean(s[:, 9:11] ** 2))),
               base_acc_rms=float(np.sqrt(np.mean(np.sum(acc ** 2, 1)))),
               base_jerk_rms=float(np.sqrt(np.mean(np.sum((np.diff(acc, axis=0) / dt) ** 2, 1)))),
               action_rate_rms=float(np.sqrt(np.mean(np.diff(act, axis=0) ** 2))))
    return out


def merge(rows):
    """Rows of criteria -> one: per joint (_j) the worst joint-wise, MAXK / MINK the worst, the rest the mean."""
    out = {}
    for k in sorted({k for r in rows for k in r}):
        v = [np.asarray(r[k], float) for r in rows if k in r and np.all(np.isfinite(r[k]))]
        if v:
            red = np.min if k in MINK or k == "margin_j" else np.max if k in MAXK or k.endswith("_j") else np.mean
            x = red(v, axis=0)
            out[k] = x.tolist() if x.ndim else float(x)
    return out


def worker(task):
    onnx, name, seeds, steps, sim_dt = task
    sess, meta = G.policy(onnx)
    env = E.YuHouEnv(domain_rand=True, perturb_prob=0.0, use_residual=meta["residual"], max_episode_steps=steps,
                     straight_line=meta["straight_line"], use_perception=meta["perception"], sim_dt=sim_dt,
                     action_scale=meta["action_scale"], action_bound=meta["action_bound"], ref_gait=meta["gait"])
    hist = io.ObsHistory(sess.get_inputs()[0].shape[-1] // env.obs_dim if sess else 1, env.obs_dim)
    on = G.command("fwd_1")
    schedule = (lambda t: on if STEP_ON <= t < STEP_OFF else np.zeros(3)) if name == "step" else None
    rows, falls = [], 0
    for seed in seeds:
        np.random.seed(seed)
        fast, slow, fell = rollout(env, sess, hist, np.zeros(3) if schedule else G.command(name), steps, schedule)
        falls += fell
        if fell:
            continue
        if schedule:
            n = int(round(io.PHASE_PERIOD / env.control_dt))      # one-cycle trailing mean, at the window's end
            v, t = moving_mean(slow[:, 6], n), (np.arange(len(slow) - n + 1) + n) * env.control_dt
            up = np.flatnonzero((t >= STEP_ON) & (v >= 0.9 * on[0]))
            moving = np.flatnonzero((t >= STEP_OFF) & (np.abs(v) > 0.1 * io.V_REF))
            rows.append({"rise_s": float(t[up[0]] - STEP_ON) if len(up) else np.inf,
                         "stop_s": float(t[moving[-1]] - STEP_OFF) if len(moving) else 0.0})
        else:
            rows.append(episode_metrics(env, fast, slow, env.model.opt.timestep))
    return name, falls, len(seeds), rows


def scorecard(onnx, episodes=6, steps=G.STEPS, workers=2, sim_dt=0.0, seed=0):
    """Per command and summary (walking commands; CoT at fwd_1; the worst joint of the legs), with BANDS flags."""
    names = list(G.COMMANDS) + ["step"]
    tasks = [(onnx, n, list(range(seed, seed + episodes)), steps, sim_dt) for n in names]
    with Pool(workers) as pool:
        out = pool.map(worker, tasks)
    per = {n: {"falls": f, "episodes": e, **merge(r)} for n, f, e, r in out}
    walk = {k: v for k, v in merge([per[n] for n in names if n not in ("stand", "step")]).items()
            if not k.endswith("_j")}
    total = {**walk, **{k: per["step"][k] for k in ("rise_s", "stop_s") if k in per["step"]},
             "falls": sum(p["falls"] for p in per.values()), "episodes": sum(p["episodes"] for p in per.values())}
    for k in ("cot_mech", "cot_servo", "power_mech_w", "power_servo_w"):
        if k in per["fwd_1"]:
            total[k] = per["fwd_1"][k]           # cost of transport at the gait's reference speed
    for k in ("pad_peak_n", "foot_peak_bw", "leg_a_200ms", "legs_a_200ms"):
        total[k] = max(p.get(k, 0.0) for p in per.values())
    legs = [i for i, j in enumerate(gait.JOINTS) if j in io.LEG_JOINTS]   # the arms rest on their shoulder-roll stop
    for k, j, red in (("torque_peak", "torque_j", np.argmax), ("torque_over_soft_pct", "over_soft_j", np.argmax),
                      ("temp_ss_c", "temp_j", np.argmax), ("vel_peak_w0", "vel_w0_j", np.argmax),
                      ("limit_margin_pct", "margin_j", np.argmin)):
        x = merge([{j: p[j]} for p in per.values() if j in p])[j]
        i = legs[int(red(np.asarray(x)[legs]))]
        total[k], total[k + "_joint"] = float(x[i]), gait.JOINTS[i]
    total["stand_height_std_mm"] = per["stand"].get("height_std_mm", np.nan)
    flags = {k: ("ok" if (total[k] < v if op == "<" else total[k] > v) else "OUT") for k, (op, v, _) in BANDS.items()
             if k in total}
    return {"policy": onnx, "sim_dt": sim_dt or 0.001, "episodes": episodes, "seed": seed, "summary": total,
            "flags": flags, "commands": per}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", nargs="+")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sim-dt", type=float, default=0.0)
    ap.add_argument("--json")
    args = ap.parse_args()
    res = [scorecard(p, args.episodes, workers=args.workers, sim_dt=args.sim_dt) for p in args.policy]
    fmt = lambda v: f"{v:>16}" if isinstance(v, str) else f"{v:>16.3f}"      # noqa: E731
    for k in sorted(set().union(*(r["summary"] for r in res))):
        band = BANDS.get(k)
        print(f"{k:<24}" + "".join(fmt(r["summary"].get(k, np.nan)) + f" {r['flags'].get(k, ''):<3}" for r in res)
              + (f"  {band[0]} {band[1]:g} ({band[2]})" if band else ""))
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

#!/usr/bin/env python3
"""The policy with its gravity observation from yuhou_attitude.GravityFilter, as on the robot, against the training
sensor model (true gravity + white noise), on gate 1's seeds, commands and pushes.

The filter reads a simulated MPU6050: the MuJoCo accelerometer and gyro at imu_link, rotated by the episode's
mounting tilt and gyro bias (sim_realism), plus accelerometer noise and bias, through the 44 Hz DLPF the firmware
sets (first order), sampled at 200 Hz and clipped to the sensor's range. Arms:
  truth    obs[0..2] as in training; shadow filters run open loop beside it (their error, not their effect)
  filter   obs[0..2] = the filter's latest estimate
Reported per arm: fall rate, tracking RMS of the cycle-mean velocity (eval_gates), cost of transport
(sum |tau qdot| / (m g |v|)), and the filter's tilt error against the truth the policy was trained on.

    python3 eval_attitude.py ../../../../ai/runs/s22_foot180/campaign/gen_000.onnx --episodes 10 --workers 2
"""
import argparse
import json
from multiprocessing import Pool

import mujoco
import numpy as np

import eval_gates as G
import yuhou_attitude as A
import yuhou_rl_env as E

ACC_NOISE, ACC_BIAS = 0.05, 0.05            # m/s^2: MPU6050 white noise at 44 Hz, residual offset after calibration
DLPF_HZ, IMU_EVERY = 44.0, 5                # firmware DLPF_CFG 3; one sample per 5 ms control-task cycle
SHADOW = {"default": {}, "kp0.3": {"kp": 0.3}, "kp3": {"kp": 3.0}, "ki0": {"ki": 0.0}, "gate15": {"gate": 0.15},
          "gate40": {"gate": 0.4}, "range8g": {"acc_range": 8 * A.G0, "gyro_range": np.radians(1000.0)}}
FED = "default"                             # the filter arm's estimate


def run(task):
    onnx, arm, name, seeds, steps, stress = task
    sess, meta = G.policy(onnx)
    env = E.YuHouEnv(domain_rand=True, perturb_prob=0.06, use_residual=meta["residual"], max_episode_steps=steps,
                     straight_line=meta["straight_line"], use_perception=meta["perception"],
                     action_scale=meta["action_scale"], action_bound=meta["action_bound"], ref_gait=meta["gait"])
    env.stress = stress
    m, d, cmd = env.model, env.data, G.command(name)
    acc, gyr = env.imu_sens["imu_acc"], env.imu_sens["imu_gyro"]
    mass = sum(m.body_mass[b] for b in range(m.nbody))
    dadr = m.jnt_dofadr[m.actuator_trnid[env.all_act_ids, 0]]          # each actuator's joint velocity
    a_lp = (m.opt.timestep * 2 * np.pi * DLPF_HZ) / (1 + m.opt.timestep * 2 * np.pi * DLPF_HZ)
    out = dict(falls=0, err2=np.zeros(3), n=0, cot=[], err={k: [] for k in SHADOW}, obs_err=[])
    for seed in seeds:
        np.random.seed(seed)
        rng = np.random.default_rng(1000 + seed)
        obs = env.reset(command=cmd, tilt_angle=(0.0, 0.0))
        filt = {k: A.GravityFilter(**kw) for k, kw in SHADOW.items()}
        f_bias, lp_f, lp_w, v, work, term = rng.uniform(-ACC_BIAS, ACC_BIAS, 3), None, None, [], 0.0, False
        R_imu = env.real.imu_rot
        for fl in filt.values():          # converged during FixStand, as on the robot (it stands still >= 2 s)
            fl.reset(g=R_imu @ env._imu_gravity())
        for t in range(steps):
            if arm == "filter" and filt[FED].started:
                obs = obs.copy()
                obs[0:3] = filt[FED].g
            act = sess.run(None, {sess.get_inputs()[0].name: obs[None].astype(np.float32)})[0][0]
            env.act(act)
            for k in range(env.decimation):
                env.substep()
                mujoco.mj_step(m, d)
                f = R_imu @ d.sensordata[acc] + f_bias + rng.normal(0, ACC_NOISE, 3)
                w = R_imu @ d.sensordata[gyr] + env.real.bias
                lp_f = f if lp_f is None else lp_f + a_lp * (f - lp_f)
                lp_w = w if lp_w is None else lp_w + a_lp * (w - lp_w)
                work += m.opt.timestep * float(np.sum(np.abs(d.actuator_force[env.all_act_ids] *
                                                             d.qvel[dadr])))
                if (t * env.decimation + k) % IMU_EVERY == 0:
                    g_true = R_imu @ env._imu_gravity()
                    for key, fl in filt.items():
                        out["err"][key].append(A.tilt_error_deg(fl.update(lp_f, lp_w, IMU_EVERY * m.opt.timestep),
                                                                g_true))
            obs, _, term, trunc, _ = env.finish(act)
            fed = filt[FED].g if arm == "filter" else obs[0:3]         # what the policy reads next
            out["obs_err"].append(A.tilt_error_deg(fed, R_imu @ env._imu_gravity()))
            if (t + 1) * env.control_dt > G.SETTLE_S:
                R = d.xmat[env.base_id].reshape(3, 3)
                v.append(np.append((R.T @ d.qvel[env.va:env.va + 3])[:2], (R.T @ d.qvel[env.va + 3:env.va + 6])[2]))
            if term or trunc:
                out["falls"] += int(term)
                break
        if v and not term:
            mean_v = G.cycle_mean(v, env.control_dt)
            out["err2"] += (mean_v - env.command) ** 2
            out["n"] += 1
            speed = float(np.hypot(*mean_v[:2]))
            if speed > 0.02:
                out["cot"].append(work / ((t + 1) * env.control_dt) / (mass * 9.81 * speed))
    return arm, name, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--steps", type=int, default=G.STEPS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--commands", default=",".join(G.COMMANDS))
    ap.add_argument("--arms", default="truth,filter")
    ap.add_argument("--stress", type=float, default=1.0, help="gate 2's widened randomization")
    ap.add_argument("--json")
    a = ap.parse_args()
    names = a.commands.split(",")
    tasks = [(a.policy, arm, n, list(range(a.episodes)), a.steps, a.stress) for arm in a.arms.split(",") for n in names]
    with Pool(a.workers) as pool:
        res = pool.map(run, tasks)
    report = {}
    for arm in a.arms.split(","):
        rows = [o for r, _, o in res if r == arm]
        falls, n = sum(o["falls"] for o in rows), sum(o["n"] for o in rows)
        rms = np.sqrt(sum(o["err2"] for o in rows) / max(n, 1))
        err = {k: np.concatenate([o["err"][k] for o in rows]) for k in SHADOW}
        obs_err = np.concatenate([o["obs_err"] for o in rows])
        report[arm] = {"falls": falls, "episodes": a.episodes * len(names), "track_ms": float(np.hypot(*rms[:2])),
                       "turn_rads": float(rms[2]), "cot": float(np.mean(sum((o["cot"] for o in rows), []) or [0])),
                       "obs_tilt_err_deg": [float(np.sqrt(np.mean(obs_err ** 2))), float(np.percentile(obs_err, 99))],
                       "filter_tilt_err_deg": {k: [float(np.sqrt(np.mean(e ** 2))), float(np.percentile(e, 99)),
                                                   float(e.max())] for k, e in err.items()}}
        r = report[arm]
        print(f"{arm:<7} falls {falls}/{r['episodes']}  track {r['track_ms']:.4f} m/s  turn {r['turn_rads']:.4f} rad/s"
              f"  CoT {r['cot']:.2f}  obs tilt err RMS/p99 {r['obs_tilt_err_deg'][0]:.2f}/"
              f"{r['obs_tilt_err_deg'][1]:.2f} deg")
        for k, (rm, p99, mx) in r["filter_tilt_err_deg"].items():
            print(f"        filter {k:<8} tilt err RMS {rm:.2f}  p99 {p99:.2f}  max {mx:.2f} deg")
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    import os
    import sys
    if os.environ.get("PYTHONHASHSEED") != "0":       # as eval_gates: set-iteration order reaches the physics
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

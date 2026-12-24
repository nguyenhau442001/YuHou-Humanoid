#!/usr/bin/env python3
"""Gate 3 without ROS: the policy runs as on the robot, at 50 Hz wall clock, in a process apart from the physics.

Two processes per pair, joined by a pipe:
  sim         MuJoCo at real time (1 kHz), the gate-1 randomization and pushes, the servo latency model; sends the
              sensor readings (YuHouEnv.sensors: the noisy pots, IMU, FSR, ToF) every SENSOR_MS, applies the joint
              targets when they arrive
  controller  yuhou_fsm.RobotFSM (autostart: PASSIVE -> FIXSTAND -> POLICY) around yuhou_rl_node.PolicyRunner, on
              its own 50 Hz timer, reading the newest sensors: the node's code without rclpy
So the policy meets real scheduling: timer jitter, pipe latency, sensors and commands that do not line up.
An episode is FixStand, then POLICY_S of policy; it scores like gate 1 (falls, mean-velocity tracking).

    python3 sim2sim_rt.py runs/s6_f2/policy_latest.onnx --episodes 100 --pairs 4
"""
import argparse
import json
from multiprocessing import Pipe, Process, Queue
import os
import sys
import tempfile
import time
import traceback

import numpy as np

import eval_gates as G
import yuhou_rl_env as E

SENSOR_MS, POLICY_S = 5, 10.0


def zero_onnx(path, obs_dim=64, act_dim=32):
    """An ONNX policy that always outputs 0 (the reference gait alone), with the trainer's metadata."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    g = helper.make_graph([helper.make_node("MatMul", ["obs", "W"], ["action"])], "zero",
                          [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", obs_dim])],
                          [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", act_dim])],
                          [numpy_helper.from_array(np.zeros((obs_dim, act_dim), np.float32), "W")])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for k, v in G.io.policy_meta(True, False, True).items():
        p = model.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(model, str(path))
    return str(path)


def guarded(name, *args):
    """Process body: sim or controller by name; a crash reaches the parent through the queue (the last argument)
    instead of a hang."""
    try:
        globals()[name](*args)
    except Exception:
        args[-1].put(("error", traceback.format_exc()))


def sim(conn, meta, jobs, policy_s, out):
    import mujoco
    env = E.YuHouEnv(domain_rand=True, perturb_prob=0.06, use_residual=meta["residual"], max_episode_steps=10**6,
                     straight_line=meta["straight_line"], use_perception=meta["perception"],
                     action_scale=meta["action_scale"], action_bound=meta["action_bound"], ref_gait=meta["gait"])
    per_ctrl = env.decimation
    for name, seed in jobs:
        np.random.seed(seed)
        env.reset(command=G.command(name), tilt_angle=(0.0, 0.0))    # standing, as gate 1
        conn.send(("reset", None))
        while conn.recv() is not None:                                  # drop the last episode's commands
            pass
        t0, k, policy_at, fell, v, lat, lag = time.perf_counter(), 0, None, False, [], [], 0.0
        while True:
            while time.perf_counter() < t0 + k * env.model.opt.timestep:
                pass
            lag = max(lag, time.perf_counter() - t0 - k * env.model.opt.timestep)
            if k % SENSOR_MS == 0:
                conn.send(("sensors", (time.perf_counter(), env.sensors())))
            while conn.poll():
                sent, q, state = conn.recv()
                lat.append(time.perf_counter() - sent)
                if env.real:
                    env.real.command(env.data.time, q)
                else:
                    env.data.ctrl[env.all_act_ids] = q
                if state == "policy" and policy_at is None:
                    policy_at = env.data.time
            if k % per_ctrl == 0:
                env._disturb()
                env.step_count += 1
            env.substep()
            mujoco.mj_step(env.model, env.data)
            k += 1
            R = env.data.xmat[env.base_id].reshape(3, 3)
            if env.data.xpos[env.base_id][2] < env.fall_height or R[2, 2] < 0.25:
                fell = True
                break
            if policy_at is not None:
                if env.data.time - policy_at > G.SETTLE_S:
                    v.append(np.append((R.T @ env.data.qvel[env.va:env.va + 3])[:2],
                                       (R.T @ env.data.qvel[env.va + 3:env.va + 6])[2]))
                if env.data.time - policy_at > policy_s:
                    break
            if env.data.time > policy_s + 10.0:                         # never reached POLICY
                break
        out.put((name, fell, policy_at is not None, (np.mean(v, axis=0) - env.command).tolist() if v else None,
                 float(np.mean(lat)) if lat else None, float(np.percentile(lat, 99)) if lat else None, lag))
    conn.send(("done", None))


def controller(conn, onnx, out):
    import onnxruntime as ort
    from yuhou_fsm import RobotFSM
    from yuhou_rl_node import PolicyRunner
    runner = PolicyRunner(ort.InferenceSession(onnx))
    dt, periods, kind = runner.meta["control_dt"], [], conn.recv()[0]
    while kind == "reset":                                              # one episode: a fresh robot
        fsm, s, stamp, kind = RobotFSM(runner, dt), None, None, None
        conn.send(None)
        t_next = time.perf_counter()
        while kind is None:
            while kind is None and conn.poll():
                k, msg = conn.recv()
                if k == "sensors":
                    stamp, s = msg
                else:
                    kind = k                                            # the next "reset", or "done"
            if kind is None and s is not None:
                fsm.autostart()
                q, _ = fsm.step(s)
                conn.send((stamp, q, fsm.state))
            t_next += dt
            now = time.perf_counter()
            periods.append(now)
            time.sleep(max(0.0, t_next - now))
    out.put(("periods", np.diff(periods)[np.diff(periods) < 1.0].tolist()))


def gate3(onnx, n_episodes=G.EPISODES, pairs=4, seed=0, commands=tuple(G.COMMANDS), policy_s=POLICY_S):
    if onnx == "zero":
        onnx = zero_onnx(os.path.join(tempfile.mkdtemp(), "zero.onnx"))
    sess, meta = G.policy(onnx)
    jobs = [(name, seed + s) for name in commands for s in range(n_episodes)]
    out, procs = Queue(), []
    for p in range(pairs):
        a, b = Pipe()
        procs += [Process(target=guarded, args=("sim", a, meta, jobs[p::pairs], policy_s, out)),
                  Process(target=guarded, args=("controller", b, onnx, out))]
    for pr in procs:
        pr.start()
    res, periods = [], []
    while len(res) < len(jobs) or len(periods) < pairs:
        r = out.get()
        if r[0] == "error":
            for pr in procs:
                pr.terminate()
            raise RuntimeError(r[1])
        (periods.extend(r[1]) if r[0] == "periods" else res.append(r))
    for pr in procs:
        pr.join()
    rows = {}
    for name in commands:
        rs = [r for r in res if r[0] == name]
        err = np.array([r[3] for r in rs if r[3] is not None and not r[1]]) if any(not r[1] for r in rs) else None
        rms = np.sqrt(np.mean(err ** 2, axis=0)) if err is not None and len(err) else np.full(3, np.nan)
        rows[name] = {"falls": sum(r[1] for r in rs), "fall_rate": sum(r[1] for r in rs) / len(rs),
                      "reached_policy": sum(r[2] for r in rs), "track_vref": float(np.hypot(*rms[:2]) / G.io.V_REF),
                      "turn_wref": float(rms[2] / G.io.W_REF)}
    lat, lat99 = [r[4] for r in res if r[4] is not None], [r[5] for r in res if r[5] is not None]
    p = np.array(periods)
    return {"policy": onnx, "episodes": n_episodes, "commands": rows,
            "fall_rate": sum(r["falls"] for r in rows.values()) / len(jobs),
            "latency_ms": {"mean": 1000 * float(np.mean(lat)), "p99_worst": 1000 * float(np.max(lat99))},
            "period_ms": {"mean": 1000 * float(p.mean()), "p99": 1000 * float(np.percentile(p, 99)),
                          "max": 1000 * float(p.max())}, "sim_lag_ms_max": 1000 * max(r[6] for r in res)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help='an .onnx file, or "zero"')
    ap.add_argument("--episodes", type=int, default=G.EPISODES)
    ap.add_argument("--pairs", type=int, default=4, help="sim + controller process pairs in parallel")
    ap.add_argument("--gate1", help="gate-1 JSON of the same policy: report the fall-rate gap (< 2 points passes)")
    ap.add_argument("--json")
    args = ap.parse_args()
    res = gate3(args.policy, args.episodes, args.pairs)
    print(f"sim2sim {args.policy}: falls {100 * res['fall_rate']:.1f} %, control period {res['period_ms']}, "
          f"sensor-to-command latency {res['latency_ms']}, physics behind real time at most "
          f"{res['sim_lag_ms_max']:.1f} ms")
    for k, r in res["commands"].items():
        print(f"  {k:<10} falls {r['falls']:>3}  track {r['track_vref']:.2f} V_REF  turn {r['turn_wref']:.2f} W_REF"
              f"  reached policy {r['reached_policy']}")
    ok = True
    if args.gate1:
        g1 = json.load(open(args.gate1))
        gap = 100 * abs(res["fall_rate"] - g1["fall_rate"])
        ok = gap < 2.0
        print(f"gate 3: fall-rate gap {gap:.1f} points vs gate 1: {'PASS' if ok else 'FAIL'}")
        res["gap_points"] = gap
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

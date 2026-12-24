#!/usr/bin/env python3
"""The dynamic gait (yuhou_dyngait): its planned servo loads, and the gait walked open loop in the RL twin (action
0, sim_realism on: torque-speed curve, friction, backlash, deadband, latency).

    python3 software/ai/sim/dyngait/check_dyngait.py --envelope            # step time x step length grid
    python3 software/ai/sim/dyngait/check_dyngait.py --validate [--frames DIR]
    python3 software/ai/sim/dyngait/check_dyngait.py --knee                # knee and pelvis height through a cycle

Planned (no sim): torque per leg joint from the LIPM ground force through the ZMP (yuhou_gait.hold_torques under
the tilted gravity g - a_CoM; the swing leg's own inertia left out) and joint speed, against the catalogue
torque-speed line derated by DERATE: U = max over the cycle of |tau| / stall' + |dq| / w0' (feasible below 1).
Simulated: fell, achieved speed against the command (steady part), servo effort against stall (p99, RMS; rated
continuous = stall / 3 as in check_mujoco), sole slip while loaded, share of single support on one pad row only
(the foot tipping on its toe or heel edge). dr: "off", "servo" (sim_realism's mass, CoM, servo gain, friction,
backlash and latency draws) or "full" (the training's domain randomization: floor friction, slope, drop, payload,
torque sag, hurdles; no pushes).
"""
import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yuhou_dyngait as dg  # noqa: E402
import mujoco  # noqa: E402
import sim_realism  # noqa: E402
import yuhou_rl_env as rl  # noqa: E402

gait = dg.gait
J = gait.JOINTS
GROUPS = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
W0 = sim_realism.urdf_velocity(gait.URDF, J)
STALL = np.array([gait.MODEL.joints[j]["effort"] for j in J])
DERATE = 0.85            # torque and speed at the servo terminals vs catalogue (rail sag, wiring, wear)   MEASURE
LOADED_N = 3.0           # sole normal force above which a foot counts as loaded


def group_max(a):
    return {gr: float(max(a[J.index("l_" + gr)], a[J.index("r_" + gr)])) for gr in GROUPS}


def planned(params, command, dt=0.01):
    """Peak planned torque (N.m) and speed (rad/s) per joint group over two steady cycles, and U."""
    g = dg.DynGait(**params)
    cmd, ts = g.clip(command), np.arange(g.t_lead + 2 * g.T, g.t_lead + 6 * g.T, dt)
    q, tau = [], []
    for t in ts:
        s = t - g.t_lead
        qq = g.targets(t, cmd, sag=False)
        feet, wl = g.feet(cmd, s)
        a = g.w ** 2 * (g.com(cmd, s) - g.zmp(cmd, s)[0])               # LIPM CoM acceleration
        ge = np.array([-a[0], -a[1], -9.81])
        v = np.cross(ge, [0.0, 0.0, -1.0])                               # rotate g - a onto -z
        R = np.eye(3) if np.linalg.norm(v) < 1e-12 else gait._rot(v / np.linalg.norm(v), math.asin(
            min(1.0, np.linalg.norm(v) / np.linalg.norm(ge))))
        Rb = gait.Rz(float(g.body(cmd, s)[2]))
        h = gait.MODEL.hold_torques(gait.MODEL.fk(qq), R @ Rb, {"l": wl, "r": 1 - wl})
        q.append([qq[j] for j in J])
        tau.append([abs(h.get(j, 0.0)) * np.linalg.norm(ge) / 9.81 for j in J])
    q, tau = np.array(q), np.array(tau)
    dq = np.abs(np.gradient(q, dt, axis=0))
    u = (tau / (DERATE * STALL) + dq / (DERATE * W0))[:, :12].max(0)
    return {"tau": group_max(tau.max(0)), "tau_rms": group_max(np.sqrt((tau ** 2).mean(0))),
            "dq": group_max(dq.max(0)), "U": group_max(u)}


def knee_cycle(params, command, dt=0.005):
    """Planned left knee (deg) over a steady cycle by phase (Perry's: loading response = first double support,
    mid / terminal stance = single support, pre-swing = second double support, swing), and the pelvis height above
    the floor (m: the lowest sole edge under the pelvis)."""
    g = dg.DynGait(**params)
    cmd, out, z = g.clip(command), {k: [] for k in ("loading", "single", "pre-swing", "swing")}, []
    for t in np.arange(g.t_lead + 4 * g.T, g.t_lead + 6 * g.T, dt):
        u = (t - g.t_lead) / g.T % 2                                   # left stance in [0, 1), swing after ds
        q = g.targets(t, cmd, sag=False)
        out["loading" if u < g.ds else "single" if u < 1 else "pre-swing" if u < 1 + g.ds else "swing"].append(
            math.degrees(q["l_knee"]))
        T = gait.MODEL.fk(q)
        z.append(-min((T[f"{sd}_sole"][1] + T[f"{sd}_sole"][0] @ [e, 0, 0])[2] for sd in "lr"
                      for e in (-dg.HALF_FOOT, dg.HALF_FOOT)))
    return {k: (min(v), max(v)) for k, v in out.items()}, (min(z), max(z))


def contact_slip(m, d, feet):
    """Per loaded foot: force-weighted tangential speed of its floor contacts (m/s)."""
    out, f6, v6 = [], np.zeros(6), np.zeros(6)
    for b in feet:
        fs, vs = 0.0, 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if b not in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                continue
            mujoco.mj_contactForce(m, d, k, f6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            vp = v6[3:] + np.cross(v6[:3], c.pos - d.xpos[b])
            fs, vs = fs + abs(f6[0]), vs + abs(f6[0]) * np.linalg.norm(vp[:2])
        if fs > LOADED_N:
            out.append(vs / fs)
    return out


def rollout(params, command, seconds=8.0, dr="off", seed=0, frames=None):
    np.random.seed(seed)
    g = dg.DynGait(**params)
    env = rl.YuHouEnv(domain_rand=dr == "full", realism=True, max_episode_steps=10 ** 6)
    env.perturb_prob = 0.0
    env.action_map = GaitMap(g)
    env.reset(command=command)
    m, d = env.model, env.data
    if dr == "servo":
        env.real.randomize(m, True)
        mujoco.mj_forward(m, d)
    stall = m.actuator_forcerange[env.all_act_ids, 1]
    feet = [m.body(f"{s}_ankle_roll_link").id for s in "lr"]
    t0 = g.t_lead + 2 * g.T                       # steady from here (two steps to get going)
    eff, slip, edge, ss, pose0, fell, yaw, ylast, plast, path = [], [], 0, 0, None, None, 0.0, 0.0, None, np.zeros(2)
    ren = mujoco.Renderer(m, 360, 480) if frames is not None else None
    cam = mujoco.MjvCamera()
    for i in range(int(seconds / env.control_dt)):
        env.act(np.zeros(env.act_dim))
        for k in range(env.decimation):
            env.substep()
            mujoco.mj_step(m, d)
            if d.time >= t0 and k % 4 == 0:
                eff.append(np.abs(d.actuator_force[env.all_act_ids]) / stall)
                slip += contact_slip(m, d, feet)
                ff = rl.mm.foot_forces(m, d).reshape(2, 2)
                down = ff.sum(1) > LOADED_N
                if down.sum() == 1:
                    ss += 1
                    edge += int(ff[down.argmax()].min() < 0.5)
        _, _, term, _, _ = env.finish(np.zeros(env.act_dim))
        y, p = yaw_of(d.xmat[env.base_id].reshape(3, 3)), d.xpos[env.base_id][:2].copy()
        dy = (y - ylast + math.pi) % (2 * math.pi) - math.pi
        if pose0 is not None:                     # path in the heading frame, step by step (curved walks)
            c, sn = math.cos(ylast + dy / 2), math.sin(ylast + dy / 2)
            path += [c * (p[0] - plast[0]) + sn * (p[1] - plast[1]), -sn * (p[0] - plast[0]) + c * (p[1] - plast[1])]
        yaw, ylast, plast = yaw + dy, y, p                                               # unwrapped heading
        if pose0 is None and d.time >= t0:
            pose0 = (d.time, yaw)
        if ren is not None and i % 5 == 0:
            cam.lookat[:] = d.xpos[env.base_id]
            cam.distance, cam.azimuth, cam.elevation = 0.9, 90.0, -5.0         # side view: the knees
            ren.update_scene(d, cam)
            frames.append(ren.render())
        if term:
            fell = round(d.time, 2)
            break
    out = {"fell": fell, "cmd": g.clip(command)}
    if pose0 is not None and fell is None:
        dt = d.time - pose0[0]
        out["v"] = (path[0] / dt, path[1] / dt, (yaw - pose0[1]) / dt)
    if eff:
        e = np.array(eff)
        out["p99"], out["rms"] = group_max(np.percentile(e, 99, 0)), group_max(np.sqrt((e ** 2).mean(0)))
        out["slip"] = (1000 * float(np.mean(slip)), 1000 * float(np.percentile(slip, 95))) if slip else (0, 0)
        out["edge"] = edge / max(ss, 1)
    return out


class GaitMap:
    """Stands in for io.ActionMap: the reference itself (the policy's action is 0)."""

    def __init__(self, g):
        self.g, self.q_nominal = g, np.array([gait.crouch_pose(1.0)[0][j] for j in J])
        self.ref, self.ref_roll = self.q_nominal.copy(), 0.0

    def reset(self):
        pass

    def __call__(self, action, t, command):
        q = self.g.targets(t, command)
        self.ref = np.array([q[j] for j in J])
        return self.ref.copy()


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def _job(a):
    return a, (planned(*a[:2]) if a[3] == "plan" else rollout(*a))


def run_all(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs))


def fmt(r):
    if r["fell"] is not None:
        return f"FELL at {r['fell']:.1f} s"
    v = r.get("v", (0, 0, 0))
    return (f"v {v[0]:+.3f} {v[1]:+.3f} m/s {v[2]:+.2f} rad/s | p99/stall "
            + " ".join(f"{k[:5]} {r['p99'][k]:.2f}" for k in GROUPS[1:])
            + " | rms/stall " + " ".join(f"{r['rms'][k]:.2f}" for k in ("hip_roll", "knee", "ankle_pitch"))
            + f" | slip {r['slip'][0]:.0f}/{r['slip'][1]:.0f} mm/s | edge {100 * r['edge']:.0f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envelope", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--frames", help="folder for a frame strip and GIF of the validation walk")
    ap.add_argument("--knee", action="store_true")
    ap.add_argument("--seeds", type=int, default=3, help="randomized runs per point")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 5))
    args = ap.parse_args()
    if args.knee:
        stand = gait.crouch_pose(1.0, sag=False)[0]
        zs = -min(gait.MODEL.fk(stand)[f"{sd}_sole"][1][2] for sd in "lr")
        print(f"stand pose: knee {math.degrees(stand['l_knee']):.1f} deg, pelvis {zs:.3f} m")
        for c in [(dg.V_MAX, 0.0, 0.0), (0.5 * dg.V_MAX, 0.0, 0.0), (0.0, 0.0, 0.0)]:
            k, z = knee_cycle({}, c)
            print(f"cmd {c[0]:+.3f}: knee deg " + ", ".join(f"{n} {a:.1f}-{b:.1f}" for n, (a, b) in k.items())
                  + f" | pelvis {z[0]:.3f}-{z[1]:.3f} m")
    if args.envelope:
        grid = [(T, L) for T in (0.3, 0.35, 0.4, 0.45, 0.5, 0.6) for L in (0.06, 0.08, 0.10, 0.12, 0.15)]
        jobs = [(dict(t_step=T, step_max=L), (L / T, 0.0, 0.0), 8.0, dr, s) for T, L in grid
                for dr, s in [("plan", 0), ("off", 0)] + [("servo", k) for k in range(args.seeds)]]
        res = dict(((a[0]["t_step"], a[0]["step_max"], a[3], a[4]), r) for a, r in run_all(jobs, args.workers))
        print("T s   L m   v m/s | planned U hp/kn/ap/hr, tau N.m kn/hr/ap, dq rad/s hp/kn/ap | sim falls, "
              "v/cmd, slip mm/s, edge %")
        for T, L in grid:
            p = res[(T, L, "plan", 0)]
            runs = [res[(T, L, "off", 0)]] + [res[(T, L, "servo", k)] for k in range(args.seeds)]
            ok = [r for r in runs if r["fell"] is None and "v" in r]
            vr = [r["v"][0] / (L / T) for r in ok]
            print(f"{T:.2f} {L:.2f} {L / T:.3f} | U " + "/".join(f"{p['U'][k]:.2f}" for k in GROUPS[2:5])
                  + f" {p['U']['hip_roll']:.2f}, tau {p['tau']['knee']:.2f}/{p['tau']['hip_roll']:.2f}/"
                  f"{p['tau']['ankle_pitch']:.2f}, dq " + "/".join(f"{p['dq'][k]:.1f}" for k in GROUPS[2:5])
                  + f" | {len(runs) - len(ok)}/{len(runs)}, " + (f"{min(vr):.2f}-{max(vr):.2f}, " if vr else "-, ")
                  + (f"{np.mean([r['slip'][0] for r in ok]):.0f}, {100 * np.mean([r['edge'] for r in ok]):.0f}"
                     if ok else "-"))
    if args.validate:
        V = dg.V_MAX
        cmds = [(V, 0, 0), (0.5 * V, 0, 0), (-0.4 * V, 0, 0), (0, 0, 0), (0, 0.07, 0), (0, -0.07, 0),
                (0, 0, 0.6), (0, 0, -0.6), (0.5 * V, 0, 0.3)]
        jobs = [({}, c, 10.0, dr, s) for c in cmds
                for dr, s in [("off", 0)] + [(m, k) for m in ("servo", "full") for k in range(args.seeds)]]
        for (p, c, _, dr, s), r in run_all(jobs, args.workers):
            print(f"cmd {c[0]:+.3f} {c[1]:+.3f} {c[2]:+.2f} {dr:5s} {s}: {fmt(r)}")
    if args.frames:
        from PIL import Image
        frames = []
        rollout({}, (dg.V_MAX, 0.0, 0.0), 6.0, "off", 0, frames)
        out = Path(args.frames)
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(frames[30:46:2], axis=1)).save(out / "dyngait_strip.png")
        Image.fromarray(frames[0]).save(out / "dyngait_walk.gif", save_all=True,
                                        append_images=[Image.fromarray(f) for f in frames[1:]], duration=100, loop=0)
        print(f"wrote {out / 'dyngait_strip.png'} and {out / 'dyngait_walk.gif'}")


if __name__ == "__main__":
    main()

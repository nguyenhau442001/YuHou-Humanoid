#!/usr/bin/env python3
"""Foot-length benchmark of YuHou-00 in MuJoCo: the same robot, gait, gains, friction, timestep and pushes, only the
sole length changes (extended equally front and back, ankle axes where they are).

    python3 software/ai/sim/foot_benchmark_yuhou00.py --out OUT          # all tests, CSV + JSON + figures
    python3 software/ai/sim/foot_benchmark_yuhou00.py --out OUT --quick  # fewer trials, a smoke run

Groups:  A = only the contact box grows (mass, CoM and inertia of the robot unchanged)
         B = the box grows and the printed sole grows with it: PLA plate 3 mm + TPU 3 mm, 56.4 mm wide, solid
             (0.41 g per mm of length, per foot), as two slabs at the toe and heel ends
Tests:   1 static   stand 5 s, CoM and CoP inside the sole, no slip
         2 push     standing (the drive's stand pose, servos hold it), 100 ms push on base_link along +x / -x,
                    largest force that does not fall (bisection); peak torso pitch, recovery time
         3 stop     reference gait through Teleop's 1 s ramp: walk forward or turn left for a random time, release
                    the stick (X), hold 5 s; fall, peak pitch, foot slip, capture point vs sole at the stop
         4 repeat   20 trials per push level, initial joints +-1 deg and the push start +-50 ms (seeded, the same
                    seeds for every foot): fall rate vs force
Fall: base tilt > 45 deg or base height < 60 % of standing.
"""
import argparse
import csv
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mujoco"))
sys.path.insert(0, str(HERE.parents[2] / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou00_drive as drv  # noqa: E402
import yuhou00_mujoco as mm  # noqa: E402
import yuhou00_teleop as tele  # noqa: E402

LENGTHS = (96, 120, 140)               # mm; the CAD sole (leg.SOLE) is 120 since 2026-12-13, 96 before
SOLE_G_PER_MM = 56.4 * (3 * 1.24e-3 + 3 * 1.21e-3)   # PLA plate + TPU sole, g per mm of length
PUSH_S = 0.10
HOLD_S = 6.0
STAND_Z = None


def model_xml(length_mm, group):
    spec = mujoco.MjSpec.from_string(mm.cad_mjcf())
    for s in "lr":
        body = spec.body(f"{s}_ankle_roll_link")
        box = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX][0]
        base_half = box.size[0]                              # the CAD sole, as the twin was generated
        dl = (length_mm / 1000.0 - 2 * base_half) / 2        # added at each end
        box.size = [base_half + dl, box.size[1], box.size[2]]
        if group == "B" and dl > 0:                          # a shorter sole keeps the CAD sole's mass
            m = SOLE_G_PER_MM * dl * 1000 / 1000.0          # kg per end
            bottom = box.pos[2] - box.size[2]
            for k, sx in enumerate((1, -1)):
                x = box.pos[0] + sx * (base_half + dl / 2)
                b = body.add_body(name=f"{s}_sole_ext{k}", pos=[x, box.pos[1], bottom + 0.003])
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[dl / 2, box.size[1], 0.003], mass=m,
                           contype=0, conaffinity=0, group=4)  # inertia from the slab; no contact (the box has it)
    spec.compile()
    return spec.to_xml()


class Bench:
    def __init__(self, length_mm, group):
        self.d = drv.Drive(sim=mm.YuHou00Sim(model_xml(length_mm, group)))
        self.sim, self.m = self.d.sim, self.d.sim.model
        self.feet = {s: self.m.body(f"{s}_ankle_roll_link").id for s in "lr"}
        self.box = {s: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b
                        and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX][0] for s, b in self.feet.items()}
        self.floor = self.m.geom("floor").id
        self.mass = float(self.m.body_subtreemass[self.sim.base])

    # ------------------------------------------------------------- state
    def pitch(self):
        return -math.asin(max(-1.0, min(1.0, self.sim.data.xmat[self.sim.base][6])))

    def com(self):
        return self.sim.data.subtree_com[self.sim.base].copy()

    def cop(self):
        d, f6, num, fz = self.sim.data, np.zeros(6), np.zeros(2), 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if self.floor not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(self.m, d, k, f6)
            num += f6[0] * c.pos[:2]
            fz += f6[0]
        return num / fz if fz > 1e-6 else np.full(2, np.nan)

    def sole_x(self, heading=0.0):
        """Toe and heel of the feet on the floor along the heading (world x when 0): the support polygon's front
        and back, as coordinates along that direction."""
        d, xs, u = self.sim.data, [], np.array([math.cos(heading), math.sin(heading), 0.0])
        for s, g in self.box.items():
            R, p, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], self.m.geom_size[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    c = p + R @ np.array([sx * h[0], sy * h[1], -h[2]])
                    if c[2] < 0.004:
                        xs.append(float(c @ u))
        return (max(xs), min(xs)) if xs else (np.nan, np.nan)

    def fallen(self):
        return self.sim.tilt() > math.radians(45) or self.sim.base_pose()[0][2] < 0.6 * self.z0

    def stand(self, rng=None):
        self.d.reset()
        if rng is not None:
            q = self.sim.data.qpos
            q[self.sim.qadr] += rng.uniform(-1, 1, len(self.sim.qadr)) * math.radians(1.0)
            mujoco.mj_forward(self.m, self.sim.data)
        for _ in range(int(1.0 / self.d.ctrl.dt)):
            self.d.tick((0.0, 0.0, 0.0))
        self.z0 = self.sim.base_pose()[0][2]
        self.p0 = self.pitch()

    # ------------------------------------------------------------- tests
    def static(self, seconds=5.0):
        self.stand()
        foot0 = {s: self.sim.data.xpos[b].copy() for s, b in self.feet.items()}
        com_in, cop_in = True, True
        for _ in range(int(seconds / self.d.ctrl.dt)):
            self.d.tick((0.0, 0.0, 0.0))
            toe, heel = self.sole_x()
            com_in &= heel < self.com()[0] < toe
            cop_in &= heel <= self.cop()[0] <= toe
        slip = max(np.linalg.norm((self.sim.data.xpos[b] - foot0[s])[:2]) for s, b in self.feet.items())
        toe, heel = self.sole_x()
        return dict(stands=not self.fallen(), com_inside=bool(com_in), cop_inside=bool(cop_in),
                    slip_mm=1e3 * slip, com_x_mm=1e3 * self.com()[0], toe_margin_mm=1e3 * (toe - self.com()[0]),
                    heel_margin_mm=1e3 * (self.com()[0] - heel), mass_kg=self.mass)

    def push(self, force, sign, rng=None, log=False):
        """force N along sign*x for PUSH_S; returns survived, peak pitch (deg), recovery (s), trace."""
        self.stand(rng)
        if rng is not None:
            for _ in range(int(rng.uniform(0, 0.05) / self.d.ctrl.dt) + 1):
                self.d.tick((0.0, 0.0, 0.0))
        dt, n_push = self.d.ctrl.dt, int(round(PUSH_S / self.d.ctrl.dt))
        trace, peak, quiet, t_rec = [], 0.0, 0.0, None
        prev = self.com()
        for i in range(int((PUSH_S + HOLD_S) / dt)):
            self.sim.data.xfrc_applied[self.sim.base, 0] = sign * force if i < n_push else 0.0
            self.d.tick((0.0, 0.0, 0.0))
            p = self.pitch() - self.p0
            peak = max(peak, abs(p))
            com = self.com()
            v = (com - prev) / dt
            prev = com
            if log:
                w = math.sqrt(9.81 / max(com[2], 0.05))
                trace.append((i * dt, math.degrees(p), com[0], self.cop()[0], com[0] + v[0] / w, *self.sole_x()))
            if self.fallen():
                return False, math.degrees(peak), None, trace
            if i >= n_push:
                still = abs(p) < math.radians(1.0) and abs(self.sim.data.qvel[4]) < 0.05
                quiet = quiet + dt if still else 0.0
                if quiet >= 0.3 and t_rec is None:
                    t_rec = (i + 1) * dt - PUSH_S - 0.3
        self.sim.data.xfrc_applied[:] = 0.0
        return True, math.degrees(peak), t_rec, trace

    def max_push(self, sign, hi=60.0, iters=11):
        lo = 0.0
        for _ in range(iters):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.push(mid, sign)[0] else (lo, mid)
        ok, peak, t_rec, _ = self.push(lo, sign)
        return dict(force_N=lo, impulse_Ns=lo * PUSH_S, peak_pitch_deg=peak, recovery_s=t_rec)

    def stop(self, mode, t_move, rng):
        """mode 'walk' (vx V_REF) or 'turn' (wz 0.75 max, as Left x3); release after t_move s, hold 5 s."""
        self.stand(rng)
        cfg = dict(tele.DEFAULTS)
        tp, dt = tele.Teleop(cfg), self.d.ctrl.dt
        axes = [0.0] * 6
        axes[cfg["axis_vx" if mode == "walk" else "axis_wz"]] = 2 / 3 if mode == "walk" else 0.75
        btn = [0] * 21
        btn[cfg["deadman"]] = 1
        yaw0, t, peak, peak_w, stop_t, at_stop = self._yaw(), 0.0, 0.0, 0.0, None, None
        foot_hist = None
        prev, prev_target, jump, clash = self.com(), None, 0.0, 0
        legs = {s: {g for g in range(self.m.ngeom) if self.m.body(self.m.geom_bodyid[g]).name[:2] == f"{s}_"}
                for s in "lr"}
        while t < t_move + 6.0:
            tp.on_joy(axes if t < t_move else [0.0] * 6, btn, t)
            cmd = tp.tick(t, dt)
            self.d.tick(cmd)
            t += dt
            com = self.com()
            v = (com - prev) / dt
            prev = com
            target = self.sim.target.copy()
            if prev_target is not None and t > t_move:
                jump = max(jump, float(np.max(np.abs(target - prev_target))))
            prev_target = target
            d = self.sim.data
            clash += any((d.contact[k].geom1 in legs["l"] and d.contact[k].geom2 in legs["r"]) or
                         (d.contact[k].geom1 in legs["r"] and d.contact[k].geom2 in legs["l"]) for k in range(d.ncon))
            if t >= t_move:
                peak = max(peak, abs(self.pitch() - self.p0))
                peak_w = max(peak_w, float(np.linalg.norm(self.sim.data.qvel[3:6])))
                if stop_t is None and not drv.moving(cmd):
                    stop_t = t
                    foot_hist = {s: self.sim.data.xpos[b].copy() for s, b in self.feet.items()}
                    w = math.sqrt(9.81 / com[2])
                    hd = self._yaw()
                    toe, heel = self.sole_x(hd)
                    cp = float((com + v / w) @ np.array([math.cos(hd), math.sin(hd), 0.0]))
                    at_stop = dict(cp_toe_margin_mm=1e3 * (toe - cp), cp_heel_margin_mm=1e3 * (cp - heel))
            if self.fallen():
                break
        slip = (max(np.linalg.norm((self.sim.data.xpos[b] - foot_hist[s])[:2]) for s, b in self.feet.items())
                if foot_hist else np.nan)
        fall = self.fallen()
        rec = dict(mode=mode, t_move=t_move, fell=fall, fell_before_stop=bool(fall and stop_t is None),
                   leg_clash_s=clash * dt, yaw_deg=math.degrees(self._yaw() - yaw0),
                   peak_pitch_deg=math.degrees(peak), peak_w=peak_w, slip_mm=1e3 * slip,
                   fall_dir=("fwd" if self.pitch() - self.p0 > 0 else "back") if fall else "",
                   target_jump_deg=math.degrees(jump), stop_time=(stop_t or np.nan) - t_move)
        rec.update(at_stop or {})
        return rec

    def _yaw(self):
        R = self.sim.data.xmat[self.sim.base].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])


# ------------------------------------------------------------------ jobs (one process per job)
def job(args):
    kind, L, g, *rest = args
    b = Bench(L, g)
    if kind == "static":
        return kind, L, g, b.static()
    if kind == "maxpush":
        return kind, L, g, {"sign": rest[0], **b.max_push(rest[0])}
    if kind == "repeat":
        sign, f, seed = rest
        ok, peak, t_rec, _ = b.push(f, sign, np.random.default_rng(seed))
        return kind, L, g, dict(sign=sign, force_N=f, seed=seed, fell=not ok, peak_pitch_deg=peak, recovery_s=t_rec)
    if kind == "stop":
        mode, t_move, seed = rest
        return kind, L, g, {"seed": seed, **b.stop(mode, t_move, np.random.default_rng(seed))}
    if kind == "trace":
        sign, f = rest
        return kind, L, g, {"sign": sign, "force_N": f, "trace": b.push(f, sign, log=True)[3]}
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    n = 3 if a.quick else a.trials
    groups = ("A", "B")
    rng = np.random.default_rng(0)
    t_walk = rng.uniform(4.0, 12.0, n)              # walk 4-12 s, then stop: every phase of the step cycle
    t_turn = rng.uniform(4.0, 20.0, n)              # turn 4-20 s (the reference gait turns at most 60 deg)
    jobs = [("static", L, g) for L in LENGTHS for g in groups]
    jobs += [("maxpush", L, g, s) for L in LENGTHS for g in groups for s in (1, -1)]
    jobs += [("stop", L, g, "walk", float(t), i) for L in LENGTHS for g in groups for i, t in enumerate(t_walk)]
    jobs += [("stop", L, g, "turn", float(t), 100 + i) for L in LENGTHS for g in groups for i, t in enumerate(t_turn)]
    a.out.mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs) as p:
        res = p.map(job, jobs, chunksize=1)
        mp = {(L, g, r["sign"]): r["force_N"] for k, L, g, r in res if k == "maxpush"}
        top = max(mp.values())
        levels = {s: np.round(np.linspace(0.3, 1.3, 11) * max(v for (_, _, sg), v in mp.items() if sg == s), 2)
                  for s in (1, -1)}
        rep = [("repeat", L, g, s, float(f), 1000 + i) for L in LENGTHS for g in groups for s in (1, -1)
               for f in levels[s] for i in range(n)]
        res += p.map(job, rep, chunksize=4)
        res += p.map(job, [("trace", L, "A", s, float(0.9 * mp[(96, "A", s)])) for L in LENGTHS for s in (1, -1)])
    rows = {}
    for k, L, g, r in res:
        rows.setdefault(k, []).append({"length_mm": L, "group": g, **r})
    for k, rs in rows.items():
        if k == "trace":
            continue
        with open(a.out / f"{k}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    (a.out / "traces.json").write_text(json.dumps(rows["trace"]))
    print(f"done: {len(res)} runs, largest max push {top:.1f} N -> {a.out}")


if __name__ == "__main__":
    main()

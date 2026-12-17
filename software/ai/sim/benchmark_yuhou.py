#!/usr/bin/env python3
"""Quantitative benchmark of the YuHou controller in MuJoCo: joint tracking RMSE, cost of transport and the largest
push the robot survives standing, written as JSON and a figure. Today's controller is the yuhou_gait trajectory
through the bridge's position servos (the baseline); a trained policy goes through the same metrics once it exists.
Control-loop jitter is a board measurement (m0-accept on the STM32F411), not a simulation number: not reported here.

    python3 software/ai/sim/benchmark_yuhou.py               # docs/engineering/benchmark/yuhou_baseline.{json,png}

Definitions:
  tracking RMSE   per joint, commanded target vs joint angle, over the walk (deg)
  cost of transport   positive mechanical work of all servos / (m g distance), over the walk
  push impulse    horizontal impulse on base_link over 50 ms, standing, largest that does not fall (bisection, N s),
                  per direction (0 = forward, 90 = left)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou_mujoco as mm  # noqa: E402

gait = mm.gait
OUT = REPO / "docs" / "engineering" / "benchmark"
FALLEN_Z = 0.6 * (gait.SOLE + gait.ROLL_DOWN + gait.H0)
PUSH_S = 0.05


def fallen(sim):
    return sim.base_pose()[0][2] < FALLEN_Z or sim.tilt() > math.radians(45)


def walk(sim, start_delay=2.0):
    sim.reset()
    sim.step(1000)
    times, positions = gait.trajectory_points(50.0, start_delay)
    sim.set_trajectory(gait.JOINTS, times, positions)
    start = sim.base_pose()[0]
    err, work = [], 0.0
    for _ in range(int((start_delay + gait.T_END + 1.0) / mm.TIMESTEP)):
        target = sim.current_target()
        sim.step()
        err.append(target - sim.joint_positions())
        work += np.clip(sim.joint_efforts() * sim.joint_velocities(), 0, None).sum() * mm.TIMESTEP
    dist = float(np.linalg.norm((sim.base_pose()[0] - start)[:2]))
    mass = float(sim.model.body_subtreemass[sim.base])
    rmse = np.degrees(np.sqrt((np.array(err) ** 2).mean(0)))
    return {"fell": fallen(sim), "distance_m": dist, "cot": work / (mass * 9.81 * dist),
            "rmse_deg": dict(zip(gait.JOINTS, rmse.round(3).tolist())), "mass_kg": mass}


def survives(sim, impulse, angle_deg, hold=2.0):
    sim.reset()                                               # straight legs, as before the gait starts
    sim.step(1000)
    f = impulse / PUSH_S * np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg)), 0.0])
    sim.data.xfrc_applied[sim.base, :3] = f
    sim.step(int(PUSH_S / mm.TIMESTEP))
    sim.data.xfrc_applied[sim.base, :3] = 0.0
    for _ in range(int(hold / 0.01)):
        sim.step(10)
        if fallen(sim):
            return False
    return True


def max_push(sim, angle_deg, hi=2.0, iters=10):
    lo = 0.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if survives(sim, mid, angle_deg) else (lo, mid)
    return lo


def io_legs():
    return [j for j in gait.JOINTS if any(k in j for k in ("hip", "knee", "ankle"))]


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 4))
    a, b = fig.add_subplot(1, 3, (1, 2)), fig.add_subplot(1, 3, 3, projection="polar")
    legs = [j for j in gait.JOINTS if j.startswith("l_") and any(k in j for k in ("hip", "knee", "ankle"))]
    a.barh([j[2:] for j in legs], [r["walk"]["rmse_deg"][j] for j in legs], color="#4C78A8")
    a.set_xlabel("tracking RMSE, deg (left leg)")
    a.set_title(f"walk: {r['walk']['distance_m'] * 1e3:.0f} mm, CoT {r['walk']['cot']:.1f}")
    ang = np.radians(list(r["push_Ns"]) + [list(r["push_Ns"])[0]])
    val = list(r["push_Ns"].values()) + [list(r["push_Ns"].values())[0]]
    b.plot(ang, val, "o-", color="#E45756")
    b.set_title("largest push survived, N s", pad=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    sim = mm.YuHouSim(mm.cad_mjcf())
    r = {"controller": "yuhou_gait baseline (position servos)", "walk": walk(sim),
         "push_Ns": {d: round(max_push(sim, d), 3) for d in (0, 45, 90, 135, 180, 225, 270, 315)},
         "jitter": "board only (m0-accept), pending"}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "yuhou_baseline.json").write_text(json.dumps(r, indent=2) + "\n")
    figure(r, a.out / "yuhou_baseline.png")
    w = r["walk"]
    print(f"walk: fell {w['fell']}, {w['distance_m'] * 1e3:.0f} mm, CoT {w['cot']:.2f}, "
          f"leg RMSE max {max(w['rmse_deg'][j] for j in io_legs()):.2f} deg")
    print("push survived (N s): " + ", ".join(f"{d}°: {v}" for d, v in r["push_Ns"].items()))
    return 1 if w["fell"] else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""YuHou-00 leg servo sizing: the torque each leg joint needs against the servo hardware.py puts there.

Needed = SF x the larger of two loads, worst of left and right:
  static  hold torque at every instant of the demo plan (yuhou00_gait), with the pelvis lean the gait uses and
          without it (a controller that does not lean, e.g. an RL policy, loads the stance hip roll more)
  walk    99th percentile servo effort over the demo walked in MuJoCo (check_mujoco.run)
for the robot today and with the planned waist yaw and shoulder yaws (+FUTURE_G on the torso).
Margin = catalogue stall at the 6 V rail / needed.

    python3 software/ai/sim/mujoco/servo_sizing.py                                   # table
    python3 software/ai/sim/mujoco/servo_sizing.py --check                           # exit 1 if a margin is short
    python3 software/ai/sim/mujoco/servo_sizing.py --servo hip_roll=DS3225 --check   # what if (stall only)
"""
import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yuhou00_mjcf import REPO, mm  # noqa: E402
import check_mujoco as cm  # noqa: E402

sys.path.insert(0, str(REPO / "hardware" / "mechanical"))
import hardware as hw  # noqa: E402

gait = mm.gait
G = 9.80665
SF = 2.5            # dynamic factor on static and sim loads (DECISIONS 2026-12-11)
FUTURE_G = 110.0    # waist yaw + two shoulder yaws (DECISIONS 2026-12-11), lumped at the torso CoM
MIN_MARGIN = 1.10   # catalogue stall at 6 V is interpolated, not measured (hardware.UNMEASURED): keep 10 % for it
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]


def kgcm(nm):
    return nm * 100 / G


@contextmanager
def robot(extra_kg=0.0, lean=None):
    """The gait's model with extra_kg on the torso and the pelvis lean set to `lean` (None: as planned)."""
    M, old = gait.MODEL, gait.LEAN
    M.mass["base_link"] += extra_kg
    M.total += extra_kg
    gait.LEAN = old if lean is None else lean
    try:
        yield
    finally:
        M.mass["base_link"] -= extra_kg
        M.total -= extra_kg
        gait.LEAN = old


def hold_at(com, yaw, feet, upper):
    """Hold torque (N.m) per joint at one planned instant; the same pose and load split as yuhou00_gait.pose."""
    a, b = np.array(feet["l"][:2]), np.array(feet["r"][:2])
    d = a - b
    f = float(np.clip(2 * np.dot(np.asarray(com) - (a + b) / 2, d) / np.dot(d, d), -1.0, 1.0))
    z = gait.SOLE + gait.ROLL_DOWN + gait.H0 - (gait.H0 - gait.H0_LEANED) * abs(f)
    _, _, T, Rb = gait.whole_body(com, z, yaw, -gait.LEAN * f, feet, upper)
    down = [s for s, ft in feet.items() if ft[2] < 1e-6]
    load = {down[0]: 1.0} if len(down) == 1 else {"l": (1 + f) / 2, "r": (1 - f) / 2}
    return gait.MODEL.hold_torques(T, Rb, load)


def static_worst(rate=10.0):
    """Largest |hold torque| (N.m) per joint over the demo plan, sampled at `rate` Hz."""
    worst = dict.fromkeys(gait.JOINTS, 0.0)
    for T, fn in gait.Plan().segs:
        for u in np.linspace(0.0, 1.0, max(2, int(T * rate) + 1)):
            for j, t in hold_at(*fn(u)).items():
                if j in worst:
                    worst[j] = max(worst[j], abs(t))
    return worst


def walk_peak(extra_kg=0.0):
    """p99 |effort| (N.m) per joint over the demo in MuJoCo, and whether the robot fell."""
    sim = mm.YuHou00Sim(mm.cad_mjcf())
    sim.model.body_mass[sim.base] += extra_kg
    r = cm.run(sim)
    return r["p99_Nm"], r["fell"] is not None


def needed(loads):
    """SF x the worst load (N.m) per leg joint key, over the load dicts given and both sides."""
    return {k: SF * max(ld[f"{s}_{k}"] for ld in loads for s in "lr") for k in LEG}


def margins(need, servo):
    """Stall / needed per leg joint key; servo: {key: servo name}."""
    return {k: hw.SERVOS[servo[k]].stall_kgcm * G / 100 / need[k] for k in LEG}


def short(marg, min_margin=MIN_MARGIN):
    return [k for k in LEG if marg[k] < min_margin]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if a leg servo margin is under --min-margin")
    ap.add_argument("--min-margin", type=float, default=MIN_MARGIN)
    ap.add_argument("--servo", action="append", default=[], metavar="JOINT=SERVO",
                    help="try another servo, e.g. hip_roll=DS3225 (compares stall only, the sim is not rebuilt)")
    args = ap.parse_args()
    servo = {k: hw.JOINT_SERVO[k] for k in LEG}
    for s in args.servo:
        k, v = s.split("=")
        if k not in LEG or v not in hw.SERVOS:
            ap.error(f"--servo {s}: joint in {LEG}, servo in {sorted(hw.SERVOS)}")
        servo[k] = v
    need = {}
    for label, extra in (("today", 0.0), (f"+{FUTURE_G:.0f} g", FUTURE_G / 1000)):
        with robot(extra):
            lean = static_worst()
            walk, fell = walk_peak(extra)
        with robot(extra, lean=0.0):
            flat = static_worst()
        if fell:
            print(f"{label}: the robot fell in MuJoCo, its walk loads are not a valid peak")
        need[label] = needed([lean, flat, walk])
    worst = {k: max(n[k] for n in need.values()) for k in LEG}
    marg = margins(worst, servo)
    print(f"Needed torque = {SF:g} x max(static with and without lean, MuJoCo walk p99), kg.cm, worst of L/R")
    print(f"{'joint':12s} {'servo':7s} {'stall':>6s} " + " ".join(f"{c:>8s}" for c in need) + f" {'margin':>7s}")
    for k in LEG:
        sv = hw.SERVOS[servo[k]]
        print(f"{k:12s} {sv.name:7s} {sv.stall_kgcm:6.1f} " + " ".join(f"{kgcm(n[k]):8.1f}" for n in need.values())
              + f" {marg[k]:7.2f}")
    bad = short(marg, args.min_margin)
    lim = f"{args.min_margin:.2f}"
    print(f"short of margin {lim}: {', '.join(bad)}" if bad else f"all margins >= {lim}")
    return 1 if args.check and bad else 0


if __name__ == "__main__":
    sys.exit(main())

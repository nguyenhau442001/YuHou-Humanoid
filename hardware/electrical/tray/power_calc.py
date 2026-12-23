"""Tray step 4: servo power for leg v4 (DS3218, HPS-4518SG, MG92B): currents, trips, fuses, UBECs, wire, battery.

Every input is named with its source; every rule is an assert, so a value that breaks one stops the script.
Walking currents come from the MuJoCo twin (the CAD URDF and the gait that runs on the robot): each servo draws
its idle current plus its stall current scaled by torque / stall torque. That model has no acceleration or
back-EMF current, so the leg branches are also sized on the RL policy's per-leg currents (critic review) times
K_REAL for real servos; the measured P0 / P1 currents replace both as soon as they exist.

    python3 hardware/electrical/tray/power_calc.py      # writes power_calc.md next to this file
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "hardware" / "mechanical"))
sys.path.insert(0, str(REPO / "software" / "ai" / "sim" / "mujoco"))
import hardware as hw  # noqa: E402

# ------------------------------------------------------------------ inputs
V_RAIL = 6.0                       # servo rail, UBEC output
V_BAT = 7.4                        # 2S nominal
UBEC_A, UBEC_BURST_A, UBEC_EFF = 8.0, 15.0, 0.90   # Hobbywing 6 V 8 A UBEC listing: continuous, 1 s burst, efficiency
ARM_UBEC_A, ARM_UBEC_BURST_A = 3.0, 5.0            # Hobbywing UBEC 3A (5/6 V jumper at 6 V) for arms + neck (ASSUMED)
I_IDLE = 0.01                      # A per servo holding no load
I_TRIP, T_TRIP = 7.5, 0.200        # software/core/config.h I_TRIP_A, I_TRIP_MS (per leg branch; every sample above
#                                    the limit for the whole window, controller.cpp debounce)
T_LATENCY = 0.015                  # 5 ms loop + 8.8 ms INA226 averaging (4 x (1.1 + 1.1) ms): trip time T_TRIP + this
I_ALL, T_ALL = 13.0, 0.200         # config.h I_BATT_TRIP_A, I_BATT_TRIP_MS (new): battery lead = all servos + logic
INA_RANGE = 0.08192 / 0.005        # INA226 full scale 81.92 mV on R005 (branch INA226s, changed from R010)
INA_BATT_RANGE = 0.08192 / 0.005   # battery-lead INA226 on R005: sees every single fault unclipped
FUSE = {"left leg": (7.5, 68.0), "right leg": (7.5, 68.0), "arms + neck": (4.0, 17.0), "battery": (15.0, 270.0)}
# (rating A, minimum melting I2t A2s): Littelfuse MINI 297 fast-acting datasheet (5 A 25, 4 A 17, 7.5 A 68, 15 A 270);
# the minimum, so an upstream device that clears below it never melts this fuse
I2T_TYP_FACTOR = 1.2               # typical / minimum melting I2t, 297 series (7.5 A: 82 typ / 68 min)
LOGIC_A = 0.95                     # A from the battery at the logic peak (battery_select.py LOGIC_W)
PACK_MAH, USABLE = 2800.0, 0.85                     # battery_pack.py: 2S1P Molicel P28A, depth of discharge used
PACK = {"cell (Molicel P28A)": 35.0, "BMS (2S 20 A)": 20.0, "XT30PW dock connector": 15.0}   # A continuous
RL_P99, RL_MAX200 = 3.2, 4.35      # A per leg, RL policy in the twin: p99 and largest 200 ms mean (critic review,
#                                    2026-12-23, DS3218 / DS3225; HPS A per N·m 1.22 vs 1.27 / 1.16, so about the same)
K_REAL = 1.4                       # real hobby servo current vs the twin's torque model
MARGIN_RL = 1.2                    # rating / (RL load x K_REAL): that load already carries the real-servo allowance
JR_A, MR30_A = 3.0, 15.0           # A per contact: JR / Dupont 2.54 mm servo plug (typical, ASSUMED); Amass MR30
#                                    3-pin (Amass listing 15 A continuous, ASSUMED)
R_PATH = (0.065, 0.115)            # Ω, cells + BMS + fuse + switch + XT30 + lead (estimate range, MEASURE)
V_EMPTY = 6.6                      # 2S rest voltage at 0 % (config.h 3.30 V per cell)
K_PESSIMISTIC = 1.5                # real hobby servos vs the torque-only model (the P0 measurement replaces it)
DERATE = 2.0                       # every part in the power path: rating >= 2 x its pessimistic normal peak
BUCK_A = 3.0                       # 5 V buck, continuous
LOGIC_5V_PEAK_A = 1.23             # battery_select.py logic peak at 5 V
WIRE = {"22 AWG": 7.0, "20 AWG": 11.0, "18 AWG": 16.0}   # A, silicone wire in free air, short runs (chassis rating)

LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
ARMS = ["shoulder_pitch", "shoulder_roll", "elbow"]


def servo(joint):
    key = joint[2:] if joint[:2] in ("l_", "r_") else joint
    return hw.SERVOS[hw.JOINT_SERVO[key]]


def branches():
    return {"left leg": [f"l_{j}" for j in LEG], "right leg": [f"r_{j}" for j in LEG],
            "arms + neck": [f"{s}_{j}" for s in "lr" for j in ARMS] + ["neck_yaw", "head_pitch"]}


def walking_currents():
    """Branch currents over the demo (crouch, 8 steps, 60° turn, wave) in the MuJoCo twin, sampled at 200 Hz."""
    from check_mujoco import mm
    gait = mm.gait
    sim = mm.YuHouSim(mm.cad_mjcf())
    sim.reset()
    sim.step(1000)
    t, p = gait.trajectory_points(50.0, 2.0)
    sim.set_trajectory(gait.JOINTS, t, p)
    stall = np.abs(sim.model.actuator_forcerange[sim.act, 1])
    amps_per_nm = np.array([servo(j).stall_a / s for j, s in zip(gait.JOINTS, stall)])
    idx = {b: [gait.JOINTS.index(j) for j in js] for b, js in branches().items()}
    rec = {b: [] for b in idx}
    n = int((2.0 + gait.T_END + 1.0) / sim.model.opt.timestep)
    for i in range(n):
        sim.step()
        if i % 5 == 0:
            amps = I_IDLE + amps_per_nm * np.abs(sim.joint_efforts())
            for b, ix in idx.items():
                rec[b].append(amps[ix].sum())
    return {b: np.array(v) for b, v in rec.items()}


def main():
    rows, checks = [], []

    def check(name, ok, detail):
        checks.append((name, ok, detail))
        assert ok, f"{name}: {detail}"

    walk = walking_currents()
    total = sum(walk.values())
    stats = {b: dict(mean=v.mean(), rms=np.sqrt((v ** 2).mean()), p99=np.percentile(v, 99), peak=v.max())
             for b, v in list(walk.items()) + [("all servos", total)]}
    stalled = {b: sum(servo(j).stall_a for j in js) for b, js in branches().items()}
    leg = branches()["left leg"]
    hps = [j for j in leg if servo(j).stall_a > JR_A]                   # leg servos whose stall exceeds a JR plug
    rl_p99, rl_200 = K_REAL * RL_P99, K_REAL * RL_MAX200                # per leg, real-servo allowance included
    i_hps_fault = sum(servo(j).stall_a for j in hps) + rl_p99           # both big servos stalled, the rest walking
    t_clear = T_TRIP + T_LATENCY
    # the twin's coincidence: all-servo peak / sum of the branch peaks (legs do not peak together)
    coinc = stats["all servos"]["peak"] / sum(stats[b]["peak"] for b in branches())
    arm_pk = K_PESSIMISTIC * stats["arms + neck"]["peak"]
    all_walk = coinc * (2 * rl_200 + arm_pk)                            # all servos, largest 200 ms mean, estimate

    def batt(servo_a, v_bat=V_BAT):
        return servo_a * V_RAIL / (UBEC_EFF * v_bat) + LOGIC_A

    # firmware trip: above anything the policy does, inside the INA226 range, cleared before the fuse melts
    for b in ("left leg", "right leg"):
        s = stats[b]
        check(f"{b}: trip {I_TRIP:g} A at least 2 x the twin's walking peak", I_TRIP >= 2 * s["peak"],
              f"peak {s['peak']:.2f} A")
        rating, i2t = FUSE[b]
        check(f"{b}: fuse rating at least 2 x the twin's walking rms", rating >= 2 * s["rms"], f"rms {s['rms']:.2f} A")
        rows.append((b, f"{stalled[b]:.2f} A", f"{s['mean']:.2f}", f"{s['p99']:.2f}", f"{s['peak']:.2f}",
                     f"{rating:g} A", f"≈ {i2t / min(stalled[b], UBEC_BURST_A) ** 2 * 1000:.0f} ms"))
    rating, i2t = FUSE["left leg"]
    check(f"leg trip {I_TRIP:g} A no false trip: {MARGIN_RL:g} x the RL 200 ms max x {K_REAL:g}",
          I_TRIP >= MARGIN_RL * rl_200, f"{I_TRIP / rl_200:.2f} x ({rl_200:.2f} A)")
    check("leg trip inside 0.9 x the INA226 range", I_TRIP <= 0.9 * INA_RANGE, f"range {INA_RANGE:.2f} A")
    check("leg INA226 reads two stalled HPS-4518SG unclipped", i_hps_fault < INA_RANGE,
          f"{i_hps_fault:.1f} A vs {INA_RANGE:.2f} A")
    check("leg fault at the UBEC burst limit cleared by firmware before 0.8 x the fuse melting I²t",
          UBEC_BURST_A ** 2 * t_clear < 0.8 * i2t, f"{UBEC_BURST_A ** 2 * t_clear:.1f} A²s vs {i2t:g} A²s")
    check("leg fuse carries the trip current (held just under it indefinitely)", rating >= I_TRIP,
          f"{rating:g} A vs {I_TRIP:g} A")
    check(f"leg fuse at least {MARGIN_RL:g} x the RL p99 x {K_REAL:g} (rms bound)", rating >= MARGIN_RL * rl_p99,
          f"{rating / rl_p99:.2f} x ({rl_p99:.2f} A)")
    s = stats["arms + neck"]
    rating, i2t = FUSE["arms + neck"]
    check("arms + neck: fuse rating at least 2 x the walking rms", rating >= 2 * s["rms"], f"rms {s['rms']:.2f} A")
    rows.append(("arms + neck", f"{stalled['arms + neck']:.2f} A", f"{s['mean']:.2f}", f"{s['p99']:.2f}",
                 f"{s['peak']:.2f}", f"{rating:g} A", f"≈ {i2t / stalled['arms + neck'] ** 2 * 1000:.0f} ms"))

    # UBECs: one 8 A per leg, a 3 A one for the arms and neck, so each branch has its own source
    check("leg UBEC continuous rating carries the trip current", UBEC_A >= I_TRIP, f"{UBEC_A / I_TRIP:.2f} x")
    check(f"leg UBEC at least {MARGIN_RL:g} x the RL 200 ms max x {K_REAL:g}", UBEC_A >= MARGIN_RL * rl_200,
          f"{UBEC_A / rl_200:.2f} x ({rl_200:.2f} A)")
    check("leg UBEC burst carries two stalled HPS-4518SG for the trip time", UBEC_BURST_A >= i_hps_fault,
          f"{UBEC_BURST_A / i_hps_fault:.2f} x ({i_hps_fault:.1f} A)")

    # servo plugs: a big servo can sit at stall under the trip (alone it does not reach it), so its plug carries it
    for j in hps:
        check(f"{j[2:]} ({servo(j).name}) plug: MR30 at least 2 x the stall current", MR30_A >= 2 * servo(j).stall_a,
              f"{MR30_A / servo(j).stall_a:.1f} x; a JR plug would be {JR_A / servo(j).stall_a:.2f} x")
    for j in leg:
        if j not in hps:
            check(f"{j[2:]} ({servo(j).name}) stall inside a JR plug", servo(j).stall_a <= JR_A,
                  f"{JR_A / servo(j).stall_a:.1f} x")

    # battery: the all-servo limit on the battery lead keeps every part on the battery side inside its rating
    i_walk, i_peak = batt(stats["all servos"]["mean"]), batt(stats["all servos"]["peak"])
    i_rl, i_rl_empty = batt(all_walk), batt(all_walk, V_EMPTY)
    i_worst = batt(I_TRIP + rl_200 + arm_pk)                            # single fault: one leg at the trip
    i_burst = batt(UBEC_BURST_A + rl_200 + arm_pk)                      # one leg at the UBEC burst, until the trip
    runtime = PACK_MAH / 1000 * USABLE / i_walk * 60
    check(f"all-servo trip {I_ALL:g} A no false trip: {MARGIN_RL:g} x the RL estimate, empty pack",
          I_ALL >= MARGIN_RL * i_rl_empty, f"{I_ALL / i_rl_empty:.2f} x ({i_rl_empty:.2f} A)")
    check("all-servo trip inside 0.9 x the battery INA226 range", I_ALL <= 0.9 * INA_BATT_RANGE,
          f"range {INA_BATT_RANGE:.2f} A")
    check("battery fuse carries the all-servo trip current", FUSE["battery"][0] >= I_ALL,
          f"{FUSE['battery'][0] / I_ALL:.2f} x")
    check("battery fuse holds a single fault", i_worst <= FUSE["battery"][0], f"{i_worst:.1f} A")
    check("selective: leg fault at the UBEC burst cleared by firmware before the battery fuse melts",
          i_burst ** 2 * t_clear < 0.5 * FUSE["battery"][1],
          f"{i_burst ** 2 * t_clear:.0f} A²s vs {FUSE['battery'][1]:g} A²s")
    leg_clear = FUSE["left leg"][1] * I2T_TYP_FACTOR * 2.0          # melting + arcing, about twice the melt
    check("selective: leg fuse clears before the battery fuse melts", leg_clear < FUSE["battery"][1],
          f"{leg_clear:.0f} A²s vs {FUSE['battery'][1]:g} A²s")

    gauge = {b: next(g for g, a in WIRE.items() if a >= FUSE[b][0]) for b in FUSE}

    # Rule 1, derating. Leg and battery parts: MARGIN_RL on the RL load x K_REAL (200 ms max for parts that react
    # in under a second, p99 as the rms bound for fuses and wire). Arms: DERATE on the twin's peak x K_PESSIMISTIC.
    bat_pk = max(i_rl, batt(K_PESSIMISTIC * stats["all servos"]["peak"]))
    derate = [("UBEC 8 A, per leg", UBEC_A, rl_200, MARGIN_RL),
              ("INA226 range, leg branch (R005)", INA_RANGE, rl_200, MARGIN_RL),
              ("fuse, leg branch", FUSE["left leg"][0], rl_p99, MARGIN_RL),
              (f"wire, leg ({gauge['left leg']})", WIRE[gauge["left leg"]], rl_200, MARGIN_RL),
              ("UBEC 3 A, arms + neck", ARM_UBEC_A, arm_pk, DERATE),
              ("fuse, arms + neck", FUSE["arms + neck"][0], arm_pk, DERATE),
              (f"wire, arms + neck ({gauge['arms + neck']})", WIRE[gauge["arms + neck"]], arm_pk, DERATE),
              ("5 V buck (logic)", BUCK_A, LOGIC_5V_PEAK_A, DERATE),
              ("fuse, battery", FUSE["battery"][0], bat_pk, MARGIN_RL),
              (f"wire, battery ({gauge['battery']})", WIRE[gauge["battery"]], bat_pk, MARGIN_RL),
              ("INA226 range, battery (R005)", INA_BATT_RANGE, bat_pk, MARGIN_RL)]
    derate += [(n, a, bat_pk, MARGIN_RL) for n, a in PACK.items()]
    for n, rating, load, m in derate:
        check(f"derating: {n}", rating >= m * load, f"{rating / load:.1f} x ({load:.2f} A of {rating:g} A)")

    # fault carry: a part in series with a fuse carries the fuse rating until it opens
    for n, a in PACK.items():
        check(f"carries the battery fuse: {n}", a >= FUSE["battery"][0], f"{a:g} A vs {FUSE['battery'][0]:g} A")
    for b in FUSE:
        check(f"carries its fuse: wire {b}", WIRE[gauge[b]] >= FUSE[b][0], f"{gauge[b]} {WIRE[gauge[b]]:g} A")

    # start-up: the firmware enables one joint at a time (soft start), so a UBEC sees the standing load plus one
    # servo slewing at stall current; all at once would be every stall current together
    stand_a = K_PESSIMISTIC * 0.35 / 2                                  # battery_select.py standing, per UBEC
    soft = stand_a + max(servo(j).stall_a for j in leg)
    hard = {b: sum(servo(j).stall_a for j in js) for b, js in branches().items()}
    check("start-up with soft start stays under the leg trip", soft < I_TRIP, f"{soft:.2f} A vs {I_TRIP:g} A")

    # sag: battery terminal voltage = rest voltage - current x path resistance
    sag = [(n, i, i * R_PATH[0], i * R_PATH[1]) for n, i in
           (("walking, RL estimate x 1.4, empty pack", i_rl_empty), ("all-servo trip", I_ALL),
            ("one leg at the UBEC burst, until the trip", i_burst))]

    a = stats["all servos"]
    out = ["# Servo power for leg v4", "",
           "Generated by `hardware/electrical/tray/power_calc.py`; do not edit by hand. Twin currents: the MuJoCo "
           "twin's demo gait with each servo at idle current + stall current × torque / stall torque. RL currents: "
           f"the RL policy's per-leg p99 {RL_P99:g} A and largest 200 ms mean {RL_MAX200:g} A (critic review, "
           f"2026-12-23) × {K_REAL:g} for real servos. P0 and P1 measurements replace both.", "",
           "## Servo stall currents (design values, `hardware.py` `stall_a`, MEASURE)", "",
           "| Servo | Stall torque at 6 V | Stall current | A per N·m | Joints |", "| --- | --- | --- | --- | --- |"]
    for name in sorted({hw.JOINT_SERVO[k] for k in hw.JOINT_SERVO}):
        t = hw.SERVOS[name]
        js = ", ".join(k for k, v in hw.JOINT_SERVO.items() if v == name)
        a_nm = t.stall_a / (t.stall_kgcm * 0.0980665)
        out.append(f"| {name} | {t.stall_kgcm:g} kg·cm | {t.stall_a:g} A | {a_nm:.2f} | {js} |")
    out += ["", "HPS-4518SG: Hiwonder lists 3.5–5.8 A stall over 5–8.4 V; 4.7 A at 6 V is scaled (ASSUMED).", "",
            "## Branches (twin, demo gait)", "",
            "| Branch | All servos stalled | Walking mean (A) | Walking p99 (A) | Walking peak (A) | Fuse | "
            "Fuse opens with all stalled (leg: at the UBEC burst) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    out += [f"| {' | '.join(r)} |" for r in rows]
    out += ["", f"All servos together while walking: mean {a['mean']:.2f} A, p99 {a['p99']:.2f} A, "
            f"peak {a['peak']:.2f} A.", "",
            "## Leg branch, per leg", "",
            "| Load | Current |", "| --- | --- |",
            f"| RL p99 × {K_REAL:g} | {rl_p99:.2f} A |", f"| RL largest 200 ms mean × {K_REAL:g} | {rl_200:.2f} A |",
            f"| Two HPS-4518SG stalled, the rest at the RL p99 | {i_hps_fault:.1f} A |",
            f"| Every servo stalled | {stalled['left leg']:.1f} A (the UBEC limits it to {UBEC_BURST_A:g} A) |", "",
            f"Firmware trip per leg: **{I_TRIP:g} A for {T_TRIP * 1000:.0f} ms** (`I_TRIP_A`, `I_TRIP_MS`; every "
            f"sample above the limit for the whole window). {I_TRIP / rl_200:.2f} × the RL 200 ms max, so walking "
            f"does not trip it; {UBEC_A / I_TRIP:.2f} × under the UBEC's continuous rating and equal to the fuse "
            "rating, so the firmware never lets the leg hold more than either carries. Two stalled HPS-4518SG "
            f"({i_hps_fault:.1f} A) trip it in {t_clear * 1000:.0f} ms. One stalled HPS-4518SG alone stays under it "
            "and is left to the jam and temperature checks; its plug is sized for that.", "",
            f"INA226 on every branch: shunt R010 → **R005**, range {INA_RANGE:.2f} A: the trip sits at "
            f"{I_TRIP / INA_RANGE * 100:.0f} % of range and two stalled HPS-4518SG read unclipped. Shunt loss at the "
            f"fuse rating {FUSE['left leg'][0] ** 2 * 0.005:.2f} W (2512).", "",
            f"Servo plugs: an HPS-4518SG stalls at {servo(hps[0]).stall_a:g} A, over the {JR_A:g} A of a JR / Dupont "
            f"contact. The four HPS-4518SG get an **Amass MR30** 3-pin plug ({MR30_A:g} A, PWM on the third pin) in "
            "place of the JR plug, and any extension is 22 AWG or heavier. DS3218 (2.5 A) and MG92B keep JR plugs.", "",
            "## UBECs", "",
            f"One 6 V {UBEC_A:g} A UBEC per leg (kept) and a 6 V {ARM_UBEC_A:g} A UBEC for the arms and neck: every "
            f"branch has its own source. The leg UBEC carries the trip current ({UBEC_A / I_TRIP:.2f} ×), the RL "
            f"200 ms max ({UBEC_A / rl_200:.2f} ×), and two stalled HPS-4518SG on its {UBEC_BURST_A:g} A burst "
            f"rating until the trip ({UBEC_BURST_A / i_hps_fault:.2f} ×). Every leg servo stalled "
            f"({stalled['left leg']:.1f} A) is over the burst: the UBEC limits, the rail sags and the under-voltage "
            "or over-current trip cuts. The thin figure is continuous: a leg held just under the trip runs the UBEC at "
            f"{I_TRIP / UBEC_A * 100:.0f} %, where its own thermal cut is the next layer. If P0 shows the 200 ms max "
            "above 5.5 A, the upgrade is a Pololu D24V150F6 (6 V, 15 A typical, 4.5–40 V in, US$89.95, pololu.com "
            "item 2882, about 2.4M VND each before shipping).", "",
            "## Battery", "",
            "| | Battery current |", "| --- | --- |",
            f"| Walking, twin mean | {i_walk:.2f} A |", f"| Walking, twin peak | {i_peak:.2f} A |",
            f"| Walking, RL 200 ms max × {K_REAL:g} (both legs × twin coincidence {coinc:.2f}) | {i_rl:.2f} A "
            f"({i_rl_empty:.2f} A at an empty pack) |",
            f"| All-servo trip (battery lead) | {I_ALL:g} A |",
            f"| Single fault (one leg at its trip, the rest at the RL max) | {i_worst:.1f} A |",
            f"| One leg at the UBEC burst, until the trip | {i_burst:.1f} A |", "",
            f"All-servo limit: **{I_ALL:g} A for {T_ALL * 1000:.0f} ms on the battery-lead INA226** (new "
            f"`I_BATT_TRIP_A`, `I_BATT_TRIP_MS`; servos and logic), {I_ALL / i_rl_empty:.2f} × the RL estimate at an "
            f"empty pack and {FUSE['battery'][0] / I_ALL:.2f} × under the {FUSE['battery'][0]:g} A battery fuse, the "
            f"{PACK['XT30PW dock connector']:g} A XT30 and the 16.38 A R005 range. The estimate assumes the legs peak "
            "together as little as in the twin; the next RL review logs the all-servo 200 ms max to confirm it.", "",
            "Sag at the battery terminals (path "
            f"{R_PATH[0] * 1000:.0f}–{R_PATH[1] * 1000:.0f} mΩ, estimate):", "",
            "| Case | Battery A | Sag (V) | Full pack 8.4 V → | Empty pack 6.6 V → |",
            "| --- | --- | --- | --- | --- |"]
    out += [f"| {n} | {i:.1f} | {lo:.2f}–{hi:.2f} | {8.4 - hi:.2f}–{8.4 - lo:.2f} V | {V_EMPTY - hi:.2f}–"
            f"{V_EMPTY - lo:.2f} V |" for n, i, lo, hi in sag]
    out += ["", "Near empty the terminals dip under 6.0 V (3.0 V a cell) for as long as the load lasts: under "
            "`BATT_CUT_MS` (500 ms) for a step, but the 6 V UBECs drop out there, so walking on the last few percent "
            "can trip the rail under-voltage (`V_MIN_V`).", "",
            f"Pack 2S1P {PACK_MAH:.0f} mAh (battery_pack.py): about **{runtime:.0f} min** of walking at "
            f"{USABLE * 100:.0f} % depth of discharge, logic included ({LOGIC_A:g} A), twin currents; "
            f"{runtime / K_PESSIMISTIC:.0f} min or more with the servo current x {K_PESSIMISTIC:g}.", "",
            "## Electrical safety: equal margins", "",
            f"Rule 1, derating. Leg and battery parts: rating ≥ {MARGIN_RL:g} × the RL load × {K_REAL:g} (200 ms max; "
            f"p99 as the rms bound for fuses). Arms, neck and logic: rating ≥ {DERATE:g} × the twin's peak × "
            f"{K_PESSIMISTIC:g}. The RL figures replace the twin's for the legs because the twin's demo gait reads "
            "about 60 % of what the policy draws.", "",
            "| Part | Rating (A) | Load (A) | Margin | Required |", "| --- | --- | --- | --- | --- |"]
    out += [f"| {n} | {r:g} | {ld:.2f} | {r / ld:.1f} x | {m:g} x |"
            for n, r, ld, m in sorted(derate, key=lambda d: d[1] / d[2])]
    out += ["", "Rule 2, selectivity: protection opens in layers, smallest and fastest first, so a fault takes out its "
            "own branch only: servo jam → firmware leg trip "
            f"({I_TRIP:g} A, {T_TRIP * 1000:.0f} ms) → all-servo trip ({I_ALL:g} A) → branch fuse → UBEC current "
            f"limit → battery fuse ({FUSE['battery'][0]:g} A) → BMS → cell CID. Fuse I²t: Littelfuse MINI 297 "
            "minimum melting values.", "",
            "Rule 3, isolation: the 5 V buck for the Radxa and the STM32 (5 V logic → Schottky → Black Pill, "
            "mainboard/architecture.md) takes the battery directly, after the battery "
            "fuse and before any servo branch, so a dead servo rail leaves the controller alive to crouch the "
            "rest.", "",
            f"Start-up: with the soft start (one joint at a time) a leg UBEC sees {soft:.1f} A, under the trip; all "
            f"servos at once would draw {hard['left leg']:.1f} A from each leg UBEC (burst rating {UBEC_BURST_A:g} A) "
            f"and {hard['arms + neck']:.1f} A from the arm UBEC ({ARM_UBEC_A:g} A): the soft start is mandatory. "
            "Hip roll and knee are two steps apart in the enable order, so a slew longer than two steps overlaps "
            "two HPS-4518SG.", "",
            "## Wire (silicone, short runs)", "", "| Branch | Fuse | Smallest wire |", "| --- | --- | --- |"]
    out += [f"| {b} | {FUSE[b][0]:g} A | {gauge[b]} |" for b in FUSE]
    out += ["", "## Checks", "", "| Check | Result | Value |", "| --- | --- | --- |"]
    out += [f"| {n} | {'pass' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]
    (HERE / "power_calc.md").write_text("\n".join(out) + "\n")
    print(f"{len(checks)} checks pass; wrote {(HERE / 'power_calc.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()

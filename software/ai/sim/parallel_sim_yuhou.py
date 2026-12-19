#!/usr/bin/env python3
"""Parallel-physics throughput of the YuHou twin on this machine: N copies stand 2 s, then run the first 5 s of the
yuhou_gait demo (crouch, first steps) through the position servos, targets at 200 Hz, physics at 1 kHz.

    python3 software/ai/sim/parallel_sim_yuhou.py                    # MuJoCo native, CPU threads
    uv run --locked --with genesis-world python software/ai/sim/parallel_sim_yuhou.py --genesis   # + Genesis

Writes docs/engineering/benchmark/parallel_sim.json. Definitions:
  throughput   N_env x physics steps / wall-clock s (env-steps/s); RTF per env = simulated s / wall-clock s
  MuJoCo       mujoco.rollout on every CPU thread, called once per 5 ms control step (the RL pattern: a policy
               would read the states and write the next targets between calls)
  Genesis      Apple Metal backend (CUDA elsewhere), one scene.step() of 5 substeps per control step; with --genesis
               one env first runs next to MuJoCo: joint, base and foot-floor contact differences
  cpu_cores    process CPU time / wall time; gpu_util_max: IOAccelerator "Device Utilization %" (macOS only)
"""
import argparse
import json
import os
import platform
import re
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou_mujoco as mm  # noqa: E402

gait = mm.gait
XML = REPO / "software" / "ai" / "sim" / "mujoco" / "yuhou.xml"
OUT = REPO / "docs" / "engineering" / "benchmark" / "parallel_sim.json"
DT, CTRL_HZ, STAND_S, WALK_S = 0.001, 200, 2.0, 5.0
DEC = round(1 / DT / CTRL_HZ)                               # physics steps per control step
RSS_PER_MB = 2 ** 20 if sys.platform == "darwin" else 2 ** 10     # ru_maxrss: bytes / KiB
FEET = ("l_ankle_roll_link", "r_ankle_roll_link")                 # bodies of the foot contact boxes
FALLEN_Z = 0.17                                             # base_link height (m); standing 0.29


def target_table():
    """(rows, 20) joint targets at 200 Hz: STAND_S at the start pose, then WALK_S of the demo."""
    q0 = [gait.targets(0.0)[j] for j in gait.JOINTS]
    walk = [[gait.targets(i / CTRL_HZ)[j] for j in gait.JOINTS] for i in range(int(WALK_S * CTRL_HZ))]
    return np.array([q0] * int(STAND_S * CTRL_HZ) + walk)


class Meter:
    """Wall time, process CPU cores used and (macOS) peak GPU utilisation over a `with` block."""
    def __enter__(self):
        self.gpu, self.done = [], threading.Event()
        threading.Thread(target=self._poll, daemon=True).start()
        self.cpu0, self.t0 = sum(os.times()[:2]), time.perf_counter()
        return self

    def _poll(self):
        while sys.platform == "darwin" and not self.done.wait(0.5):
            out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True)
            self.gpu += [int(v) for v in re.findall(r'"Device Utilization %"=(\d+)', out.stdout)]

    def __exit__(self, *_):
        self.wall = time.perf_counter() - self.t0
        self.cores = (sum(os.times()[:2]) - self.cpu0) / self.wall
        self.done.set()


def result(engine, n, steps, met, z):
    return {"engine": engine, "n_envs": n, "wall_s": round(met.wall, 2), "rtf_per_env": round(steps * DT / met.wall, 3),
            "throughput_env_steps_s": round(n * steps / met.wall), "cpu_cores": round(met.cores, 1),
            "gpu_util_max": max(met.gpu, default=None), "fallen": int((np.asarray(z) < FALLEN_Z).sum()),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_PER_MB)}


def mujoco_runs(tab, sizes):
    sim = mm.YuHouSim(str(XML))
    sim.reset()
    m, full = sim.model, mujoco.mjtState.mjSTATE_FULLPHYSICS
    x0 = np.zeros(mujoco.mj_stateSize(m, full))
    mujoco.mj_getState(m, sim.data, x0, full)
    datas = [mujoco.MjData(m) for _ in range(os.cpu_count())]
    out = []
    with rollout.Rollout(nthread=len(datas)) as r:
        for n in sizes:
            x, u = np.tile(x0, (n, 1)), np.zeros((n, DEC, m.nu))
            with Meter() as met:
                for row in tab:
                    u[:, :, sim.act] = row
                    x = r.rollout(m, datas, x, u)[0][:, -1]
            out.append(result("mujoco-cpu", n, len(tab) * DEC, met, x[:, 1 + 2]))   # state: time, qpos...
            print(out[-1], flush=True)
    return out


def contact_summary(n):
    """n: (samples, 2) floor contact points of the left and right foot."""
    on = n > 0
    return {"points_per_foot_l_r": n.mean(0).round(2).tolist(), "double_support": round(float(on.all(1).mean()), 3),
            "single_support": round(float((on.sum(1) == 1).mean()), 3), "no_foot": round(float((~on).all(1).mean()), 3)}


def mujoco_reference(tab):
    """One env stepped in Python: the start state, then joint angles, base xyz, foot-floor contacts at 200 Hz."""
    sim = mm.YuHouSim(str(XML))
    sim.reset()
    m, d = sim.model, sim.data
    floor, feet = m.geom("floor").id, [m.body(f).id for f in FEET]
    qpos0, q, base, nfoot = d.qpos.copy(), [], [], []
    for row in tab:
        d.ctrl[sim.act] = row
        for _ in range(DEC):
            mujoco.mj_step(m, d)
        g = d.contact.geom[:d.ncon]
        on_floor, body = (g == floor).any(1), m.geom_bodyid[g]
        nfoot.append([(on_floor & (body == f).any(1)).sum() for f in feet])
        q.append(sim.joint_positions()), base.append(d.qpos[:3].copy())
    return qpos0, np.array(q), np.array(base), np.array(nfoot)


def genesis_runs(tab, sizes):
    import genesis as gs
    import torch
    gs.init(backend=gs.metal if sys.platform == "darwin" else gs.gpu, logging_level="error")
    qpos0, ref_q, ref_base, ref_feet = mujoco_reference(tab)
    targets = torch.tensor(tab, dtype=torch.float32, device=gs.device)
    out, check = [], None
    for n in [1] + sizes:
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT * DEC, substeps=DEC), show_viewer=False)
        robot = scene.add_entity(gs.morphs.MJCF(file=str(XML)))   # the MJCF's world body (floor) comes with it
        scene.build(n_envs=n)
        base = robot.get_link("base_link")
        dofs = [robot.get_joint(j).dofs_idx_local[0] for j in gait.JOINTS]
        floor, feet = robot.get_link("world").idx, [robot.get_link(f).idx for f in FEET]
        robot.set_qpos(torch.tensor(qpos0, dtype=torch.float32, device=gs.device).repeat(n, 1))
        q, xyz, nfoot = [], [], []
        with Meter() as met:
            for row in targets:
                robot.control_dofs_position(row.repeat(n, 1), dofs)
                scene.step()
                if check is None:                                 # the first scene: 1 env, logged against MuJoCo
                    q.append(robot.get_dofs_position(dofs)[0].cpu().numpy())
                    xyz.append(base.get_pos()[0].cpu().numpy())
                    c = robot.get_contacts()
                    v = c["valid_mask"][0]
                    la, lb = c["link_a"][0][v], c["link_b"][0][v]
                    nfoot.append([int((((la == floor) & (lb == f)) | ((lb == floor) & (la == f))).sum()) for f in feet])
            z = base.get_pos()[:, 2].cpu().numpy()
        if check is None:
            q, xyz, nfoot = np.array(q), np.array(xyz), np.array(nfoot)
            check = {"joint_rmse_deg": round(float(np.degrees(np.sqrt(((q - ref_q) ** 2).mean()))), 3),
                     "joint_maxerr_deg": round(float(np.degrees(np.abs(q - ref_q).max())), 2),
                     "base_xyz_maxdiff_mm": (1000 * np.abs(xyz - ref_base).max(0)).round(1).tolist(),
                     "feet_genesis": contact_summary(nfoot), "feet_mujoco": contact_summary(ref_feet),
                     "foot_touchdown_agreement_l_r": ((nfoot > 0) == (ref_feet > 0)).mean(0).round(3).tolist()}
            print("genesis vs mujoco, 1 env:", check, flush=True)
            continue
        out.append(result("genesis-metal" if sys.platform == "darwin" else "genesis-gpu", n, len(tab) * DEC, met, z))
        print(out[-1], flush=True)
    return out, check


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--envs", default="1,16,64,128,256,512,1024", help="MuJoCo batch sizes")
    ap.add_argument("--genesis", action="store_true", help="also run Genesis (needs genesis-world and torch)")
    ap.add_argument("--genesis-envs", default="16,64,128,256,512,1024,2048,4096")
    a = ap.parse_args()
    tab = target_table()
    chip = (subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            if sys.platform == "darwin" else platform.processor())
    report = {"host": {"chip": chip, "cpu_threads": os.cpu_count(), "mujoco": mujoco.__version__},
              "scenario": f"stand {STAND_S} s + {WALK_S} s of the yuhou_gait demo, targets {CTRL_HZ} Hz, dt {DT} s",
              "runs": mujoco_runs(tab, [int(n) for n in a.envs.split(",")])}
    if a.genesis:
        runs, report["genesis_vs_mujoco"] = genesis_runs(tab, [int(n) for n in a.genesis_envs.split(",")])
        report["runs"] += runs
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()

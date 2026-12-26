#!/usr/bin/env python3
"""Sim-to-real gap probe: gate 1 (eval_gates) of a policy under servo, command-path and IMU models the training env
does not have, each behind its own option, so the loss each one causes is measured apart. Nothing here changes
training; a model that costs a lot moves into sim_realism (and its range into the randomization) after the bench
(docs/rl/servo_sysid.md) has measured it.

Models (published practice each):
  armature  reflected rotor inertia J_m N^2 at every sim_dt (the training env raises it to 1e-3 only above 2.5 ms;
            the gate keeps the CAD's 2e-5). Identified as a first-class parameter by Duclusaud 2025 (BAM) and
            Grandia 2024 (Disney BDX); a hobby servo's 130-size rotor at N ~ 180 gives 1e-3 - 5e-3 kg m^2 (MEASURE).
  backemf   share f of the DC motor's back-EMF damping stall / w0 in the servo's linear range (H-bridge driving or
            braking): tau = stall (clip(kp e / stall, -1, 1) - f v / w0), the drive share saturating first (the
            joint can only be backdriven past w0 against the braking), Tan 2018 (Minitaur) actuator model. f = 0 is
            the twin's kv (0.0153 N.m.s/rad per N.m), f = 1 a servo that brakes in its deadband (MEASURE: E4).
  ramp      the MCU's 20 ms linear interpolation of each Traj point at 200 Hz (software/core/trajectory) before the
            PCA9685 frame samples it; latency then covers only the host and UART part (LAT_RAMP).
  quant     PCA9685 count: 4.88 us at 50 Hz = 0.44 deg on the legs (servo_sysid gap 1).
  gear      the gear play (BACKLASH, randomized as in sim_realism) inside the pot loop, not on the command
            (servo_sysid gap 4): see HobbyRealism.
  imu_tau   projected gravity from a complementary filter (Mahony 2008 without the integral term) of the noisy
            gyro and the accelerometer with time constant imu_tau (s), instead of true gravity plus white noise:
            walking accelerations tilt the estimate. The robot has no orientation filter yet; this is the simplest.

    python3 software/ai/sim/sim2real/servo_gap_yuhou.py software/ai/runs/s22_foot180/campaign/gen_000.onnx \
        --configs gate train hobby --episodes 10 --workers 2
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import eval_gates as G  # noqa: E402
import sim_realism  # noqa: E402
import yuhou_policy_io as io  # noqa: E402
import yuhou_rl_env as E  # noqa: E402

PCA_COUNT = np.radians(0.44)      # rad per PCA9685 count on the legs (servo_sysid gap 1)
RAMP, TICK = 0.020, 0.005         # MCU interpolation of a 20 ms Traj point, 200 Hz loop
LAT_RAMP = (0.003, 0.010)         # s, host inference + ROS + UART when the ramp and frame are modelled apart
ARM_LEG, ARM_YAW = 3e-3, 5e-4     # kg m^2: J_m N^2 estimates, 130-size rotor ~1e-7 at N ~ 180; MG92B (MEASURE)

# realism2, sim_dt (0: the model's 1 ms), armature (None: the env's rule; "est": ARM_LEG / ARM_YAW), backemf share,
# ramp, quant, imu_tau (0: off), gear (the play inside the pot loop)
BASE = dict(realism2=False, sim_dt=0.0, armature=None, backemf=0.0, ramp=False, quant=False, imu_tau=0.0,
            gear=False)
CONFIGS = {
    "gate": {},                                                     # what the campaign's gate 1 runs
    "train": dict(realism2=True, sim_dt=0.004),                     # what s22 trained on (armature 1e-3)
    "train1ms": dict(realism2=True, armature=1e-3),                 # the same at 1 ms
    "train_emf": dict(realism2=True, sim_dt=0.004, backemf=1.0),   # training's 4 ms with the speed cap
    "train_emf_arm": dict(realism2=True, sim_dt=0.004, backemf=1.0, armature="est"),
    "arm": dict(realism2=True, armature="est"),
    "emf_gate": dict(backemf=1.0),                                  # the gate's model with the speed cap
    "emf": dict(realism2=True, armature=1e-3, backemf=1.0),
    "emf_half": dict(realism2=True, armature=1e-3, backemf=0.5),
    "ramp": dict(realism2=True, armature=1e-3, ramp=True, quant=True),
    "imu": dict(realism2=True, armature=1e-3, imu_tau=0.5),
    "gear": dict(realism2=True, armature=1e-3, gear=True),
    "hobby": dict(realism2=True, armature="est", backemf=0.5, ramp=True, quant=True, gear=True),
    "hobby_imu": dict(realism2=True, armature="est", backemf=0.5, ramp=True, quant=True, gear=True, imu_tau=0.5),
}


class HobbyRealism(sim_realism.Realism):
    """sim_realism.Realism with the MCU ramp and PCA9685 quantization on the delivered command, and (gear) the gear
    play inside the pot loop instead of on the command: the pot sits on the output shaft, so the servo drives the
    motor side across the gap while the output gets no motor torque (massless motor at its no-load speed times the
    drive share; Nordin & Gutman 2002 dead-zone backlash). A load reversal lets the output flop across the play."""
    ramp, quant, gear, duty = False, False, False, False

    def reset(self, model, q_target, n_pots):
        super().reset(model, q_target, n_pots)
        self.seg = (-1.0, self.target.copy(), self.target.copy())     # ramp: start time, from, to
        self.gap = np.zeros(len(self.act))                             # motor side - output, in [-b/2, b/2]

    def ramp_at(self, t):
        t0, a, b = self.seg
        s = min(max((np.floor((t - t0) / TICK) + 1) * TICK / RAMP, 0.0), 1.0)
        return a + (b - a) * s

    def deliver(self, t):
        play = 0.0 if self.gear else self.backlash
        while self.queue and self.queue[0][0] <= t + 1e-9:
            t_in, cmd = self.queue.popleft()
            self.seg = (t_in, self.ramp_at(t_in), cmd) if self.ramp else (-1.0, cmd, cmd)
            if not self.frame:
                self.target = sim_realism.play(self.target, self.quantize(self.ramp_at(t)), play)
        if self.frame:
            k = np.floor((t - self.phase) / self.frame)
            if k != self.frame_k:
                self.frame_k = k
                self.target = sim_realism.play(self.target, self.quantize(self.ramp_at(t)), play)
        elif self.ramp:
            self.target = sim_realism.play(self.target, self.quantize(self.ramp_at(t)), play)

    def quantize(self, q):
        return np.round(q / PCA_COUNT) * PCA_COUNT if self.quant else q

    def drive(self, model, data):
        super().drive(model, data)
        act, dof, qadr = self.ix
        if self.duty:          # backemf: the drive share saturates before the back-EMF term is taken off it
            lim = self.stall / model.actuator_gainprm[act, 0]
            q = data.qpos[qadr]
            data.ctrl[act] = q + np.clip(data.ctrl[act] - q, -lim, lim)
        if not self.gear:
            return
        q, v, dt, half = data.qpos[qadr], data.qvel[dof], model.opt.timestep, self.backlash / 2
        drive = data.ctrl[act] - q                         # deadzoned error the servo drives on
        s = np.sign(drive)
        duty = np.minimum(np.abs(drive) * model.actuator_gainprm[act, 0] / self.stall, 1.0)
        # motor side speed at the output's scale: stopped in the deadband, with the output on its driving flank,
        # else crossing the gap at the no-load speed times the drive share
        vm = np.where(s == 0, 0.0, np.where(np.abs(self.gap - s * half) < 1e-9, v, s * self.w0 * duty))
        self.gap = np.clip(self.gap + (vm - v) * dt, -half, half)
        free = np.abs(self.gap) < half - 1e-9               # inside the play: no motor torque reaches the output
        fr = model.actuator_forcerange[act]
        fr[free] = 0.0
        model.actuator_forcerange[act] = fr


def patched_env(cfg):
    """A YuHouEnv class with cfg's models, for eval_gates.episodes (it builds E.YuHouEnv(...))."""
    base = E.YuHouEnv

    class Env(base):
        def __init__(self, **kw):
            super().__init__(realism2=cfg["realism2"], sim_dt=cfg["sim_dt"], **kw)
            m, dof = self.model, np.arange(6, self.model.nv)
            if cfg["armature"] == "est":
                yaw = [self.model.jnt_dofadr[self.model.joint(j).id] for j in ("l_hip_yaw", "r_hip_yaw")]
                m.dof_armature[self.leg_joint_dadr] = ARM_LEG
                m.dof_armature[yaw] = ARM_YAW
            elif cfg["armature"] is not None:
                m.dof_armature[dof] = np.maximum(m.dof_armature[dof], cfg["armature"])
            if cfg["backemf"]:
                r, ids = self.real, self.all_act_ids
                emf = cfg["backemf"] * r.stall / r.w0
                m.actuator_biasprm[ids, 2] = -np.maximum(-m.actuator_biasprm[ids, 2], emf)
            self.real.__class__ = HobbyRealism
            self.real.ramp, self.real.quant, self.real.gear = cfg["ramp"], cfg["quant"], cfg["gear"]
            self.real.duty = bool(cfg["backemf"])
            self.imu_tau, self.g_est = cfg["imu_tau"], None
            legs = [io.gait.JOINTS.index(j) for j in io.LEG_JOINTS]
            self.w0_leg = self.real.w0[legs]
            self.n10 = max(1, int(round(0.01 / self.model.opt.timestep)))

        def substep(self, k=None):
            super().substep(k)
            v = np.abs(self.data.qvel[self.leg_joint_dadr]) / self.w0_leg
            self.vring[self.nsub % self.n10] = v
            self.nsub += 1
            m = self.vring.mean(0)                      # 10 ms mean, as eval_scorecard's vel_peak_w0
            self.vpeak = np.maximum(self.vpeak, m)
            self.vover += m > 1.0

        def reset(self, **kw):
            obs = super().reset(**kw)
            if cfg["ramp"]:
                lo, hi = LAT_RAMP
                self.real.latency = float(np.random.uniform(lo, hi)) if self.domain_rand else float(np.mean(LAT_RAMP))
            self.g_est = None
            self.vring, self.nsub = np.zeros((self.n10, len(self.w0_leg))), 0
            self.vpeak, self.vover = np.zeros(len(self.w0_leg)), np.zeros(len(self.w0_leg))
            return self.filter_gravity(obs)

        def finish(self, action, defer=False):
            obs, rew, term, trunc, info = super().finish(action, defer)
            if (term or trunc) and os.environ.get("SERVO_GAP_STATS"):
                with open(os.environ["SERVO_GAP_STATS"], "a") as f:
                    f.write(json.dumps({"vpeak": self.vpeak.tolist(), "vover": (self.vover / self.nsub).tolist(),
                                        "fall": bool(term)}) + "\n")
            return self.filter_gravity(obs), rew, term, trunc, info

        def filter_gravity(self, obs):
            """obs[0:3] := complementary-filter gravity from obs gyro (noisy, biased) and the accelerometer."""
            if not self.imu_tau:
                return obs
            d, dt = self.data, self.control_dt
            acc = self.real.imu_rot @ d.sensordata[self.imu_sens["imu_acc"]] + np.random.normal(0, 0.3, 3)
            g_acc = -acc / max(np.linalg.norm(acc), 1e-6)
            if self.g_est is None:
                self.g_est = g_acc
            else:
                g = self.g_est - dt * np.cross(obs[3:6].astype(float), self.g_est)
                a = dt / (self.imu_tau + dt)
                g = (1 - a) * g + a * g_acc
                self.g_est = g / np.linalg.norm(g)
            obs = obs.copy()
            obs[0:3] = self.g_est
            return obs

    return Env


def init(cfg):
    E.YuHouEnv = patched_env(cfg)


def run(onnx, name, episodes, workers, seed=0):
    """eval_gates.gate1 under CONFIGS[name] (same seeds for every config: paired)."""
    cfg = {**BASE, **CONFIGS[name]}
    G.policy(onnx)
    tasks = [(onnx, c, list(range(seed + s, seed + min(s + G.CHUNK, episodes))), G.STEPS, 1.0)
             for c in G.COMMANDS for s in range(0, episodes, G.CHUNK)]
    stats = f"{os.environ.get('TMPDIR', '/tmp')}/servo_gap_{name}_{os.getpid()}.jsonl"
    open(stats, "w").close()
    os.environ["SERVO_GAP_STATS"] = stats
    with Pool(workers, initializer=init, initargs=(cfg,)) as pool:
        out = pool.map(G.episodes, tasks)
    rows = [json.loads(x) for x in open(stats)]
    os.remove(stats)
    vpeak = np.max([r["vpeak"] for r in rows], axis=0)
    vover = np.mean([r["vover"] for r in rows], axis=0)
    falls = {c: sum(o[1] for o in out if o[0] == c) for c in G.COMMANDS}
    track = {}
    for c in G.COMMANDS:
        parts = [o for o in out if o[0] == c]
        n = sum(p[3] for p in parts)
        rms = np.sqrt(sum(p[2] for p in parts) / max(n, 1))
        track[c] = float(rms[2] / io.W_REF) if G.COMMANDS[c][2] and not G.COMMANDS[c][0] else \
            float(np.hypot(rms[0], rms[1]) / io.V_REF)
    peak = np.max([o[5] for o in out], axis=0)
    mean = sum(o[6] for o in out) / sum(o[7] for o in out)
    hf = float(np.max([h[0] for o in out for h in o[9]]))
    j = io.gait.JOINTS
    return {"config": name, "cfg": cfg, "fall_rate": sum(falls.values()) / (episodes * len(G.COMMANDS)),
            "falls": falls, "track": track, "track_worst": max(track.values()),
            "peak": {j[i]: float(peak[i]) for i in np.argsort(-peak)[:3]},
            "mean": {j[i]: float(mean[i]) for i in np.argsort(-mean)[:3]},
            "p999": float(max(o[8] for o in out)), "chatter_deg": hf,
            "vel_peak_w0": {io.LEG_JOINTS[i]: float(vpeak[i]) for i in np.argsort(-vpeak)[:2]},
            "vel_over_w0_pct": {io.LEG_JOINTS[i]: float(100 * vover[i]) for i in np.argsort(-vover)[:2]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = []
    for name in a.configs:
        r = run(a.policy, name, a.episodes, a.workers)
        res.append(r)
        worst = max(r["track"], key=r["track"].get)
        print(f"{name:<10} falls {100 * r['fall_rate']:5.1f} %  worst track {r['track_worst']:.2f} ({worst})  "
              f"chatter {r['chatter_deg']:.2f} deg  |v|/w0 peak {r['vel_peak_w0']}  "
              f"time over w0 % {r['vel_over_w0_pct']}  "
              f"servo peak {r['peak']}  mean {r['mean']}", flush=True)
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
    main()

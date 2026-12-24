#!/usr/bin/env python3
"""YuHou dynamic reference gait: LIPM / ZMP walking at 0.45 s steps and up to 0.24 m/s, an alternative to
yuhou_gait's quasi-static 2.7 s steps (0.02 m/s). Planned on the same CAD robot (yuhou_gait.MODEL, leg_q,
hold_torques); check_dyngait.py gives the speed envelope and walks it in the twin.

Per command (vx, vy, wz), held constant: footsteps on the path the command integrates (one per t_step, each under
the body at the middle of its stance step); a ZMP that rolls heel to toe along the stance foot and moves to the next
foot in double support; the CoM is the bounded LIPM solution for that ZMP, x = ZMP convolved with
(w / 2) exp(-w |tau|) (infinite preview), so the pelvis sways only what the dynamics need (+-19 mm). The swing foot
follows a cubic path with a lift bump; optional toe-off / heel-strike pitch; the arms swing against the legs.
Joint angles: leg inverse kinematics from the pelvis (the LIPM mass at its stand-pose offset from the pelvis), plus
the servo sag feed-forward of yuhou_gait.

    reference(t, command)  12 leg commands in yuhou_policy_io.LEG_JOINTS order, like yuhou_policy_io.reference
    targets(t, command)    all 20 joints (dict), arms included

t counts from the stand pose (yuhou_gait.crouch_pose): the gait lowers the pelvis and starts stepping t_lead =
PHASE_PERIOD = 2 t_step later, left foot stance first, so the clock sin / cos(2 pi t / PHASE_PERIOD) is in phase.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "AGENTS.md").exists() or (p / ".git").exists())
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou_gait as gait  # noqa: E402

LEG_JOINTS = gait.JOINTS[:12]          # == yuhou_policy_io.LEG_JOINTS
Y = gait.HIP_Y                         # foot (ankle) lateral offset from the body path, m
HALF_FOOT = 0.070                      # sole box half length, centred under the ankle (yuhou.xml), m
H_SOLE = gait.SOLE + gait.ROLL_DOWN    # ankle pitch axis above the floor, m
REACH = gait.L1 + gait.L2 - 0.006      # longest hip-pitch -> ankle-pitch distance planned (6 mm short of straight)


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class DynGait:
    def __init__(self, t_step=0.45, ds=0.20, lift=0.015, step_max=0.11, side_max=0.03, turn_max=0.25,
                 zmp_roll=0.015, zmp_in=0.0, toe=0.0, heel=0.0, arm_gain=2.5, t_lead=None, h_drop=0.02):
        """t_step: s per step; ds: double-support share of a step; lift: swing clearance (m); step_max, side_max:
        longest forward and sideways step (m); turn_max: rad per step; zmp_roll: ZMP travel heel -> toe on the
        stance foot, +- m; zmp_in: ZMP inset from the ankle toward the midline (m); toe, heel: foot pitch at
        toe-off and heel strike (rad, 0 = flat feet); arm_gain: shoulder pitch per m of foot split; h_drop: pelvis
        this much (m) below the height the longest step needs."""
        self.T, self.ds, self.lift, self.toe, self.heel = t_step, ds, lift, toe, heel
        self.step_max, self.side_max, self.turn_max = step_max, side_max, turn_max
        self.zr, self.zin, self.arm_gain = zmp_roll, zmp_in, arm_gain
        self.t_lead = 2 * t_step if t_lead is None else t_lead
        # pelvis low enough that the legs reach the longest step's feet (+1 cm for the CoM lead)
        self.H = min(gait.H0, math.sqrt(REACH ** 2 - (0.5 * step_max + 0.01) ** 2)) - h_drop
        self.z = H_SOLE + self.H
        # the LIPM mass rides on the pelvis at its offset in the stand pose: the swing leg's own CoM shift (about
        # +-7 mm static, +-15 mm with its acceleration) is left to the 140 mm feet; tracking the whole-body CoM
        # exactly stalls the pelvis in swing and pushes the hip and ankle past the servos' no-load speed
        stand = {"l": (0.0, Y, 0.0, 0.0, 0.0), "r": (0.0, -Y, 0.0, 0.0, 0.0)}
        _, T, _ = self.legs((0.0, 0.0), self.z, 0.0, stand, {"l_elbow": gait.ELBOW, "r_elbow": gait.ELBOW})
        c = gait.MODEL.com_of(T)
        self.off, self.zc = c[:2], self.z + c[2]                       # CoM offset from the pelvis, CoM height
        self.w = math.sqrt(9.81 / self.zc)
        tau = np.linspace(-6 / self.w, 6 / self.w, 481)
        k = np.exp(-self.w * np.abs(tau))
        self.tau, self.kern = tau, k / k.sum()

    @property
    def period(self):
        return 2 * self.T

    def clip(self, command):
        vx, vy, wz = (float(c) for c in command)
        T = self.T
        return (float(np.clip(vx, -0.5 * self.step_max / T, self.step_max / T)),
                float(np.clip(vy, -self.side_max / T, self.side_max / T)),
                float(np.clip(wz, -self.turn_max / T, self.turn_max / T)))

    # ------------------------------------------------------------------ plan (s: walking time, may be arrays)
    def body(self, cmd, s):
        """Body path the command integrates from the origin: x, y, yaw at walking time s. The speed ramps up over
        the first two steps (steps 0.56, 0.94, then 1 x the stride), so the first swing is not the longest."""
        vx, vy, wz = cmd
        s = np.where(s < 2 * self.T, np.maximum(s, 0.0) ** 2 / (4 * self.T), s - self.T)
        a = wz * s
        if abs(wz) < 1e-9:
            return vx * s, vy * s, a
        return (vx * np.sin(a) + vy * (np.cos(a) - 1)) / wz, (vx * (1 - np.cos(a)) + vy * np.sin(a)) / wz, a

    def foot(self, cmd, k):
        """Footstep k (left even, right odd; k <= 0 the stand pose): arrays x, y, yaw, side (+1 left)."""
        k = np.asarray(k)
        side = np.where(k % 2 == 0, 1.0, -1.0)
        bx, by, yaw = self.body(cmd, (np.maximum(k, 0) + 0.5) * self.T)
        off = side * (Y + 0.5 * abs(cmd[1]) * self.T)       # sideways walking widens, never narrows, the stance
        x, y = bx - off * np.sin(yaw), by + off * np.cos(yaw)
        init = k <= 0
        return np.where(init, 0.0, x), np.where(init, side * Y, y), np.where(init, 0.0, yaw), side

    def _zpt(self, cmd, k, along):
        """ZMP point on foot k, `along` m ahead of the ankle, zmp_in toward the midline."""
        x, y, yaw, side = self.foot(cmd, k)
        c, s = np.cos(yaw), np.sin(yaw)
        return np.stack([x + along * c + side * self.zin * s, y + along * s - side * self.zin * c], -1)

    def zmp(self, cmd, s):
        s = np.atleast_1d(np.asarray(s, float))
        k = np.floor(s / self.T).astype(int)
        u = s / self.T - k
        k = np.maximum(k, 0)
        prev = np.where((k == 0)[:, None], 0.0, self._zpt(cmd, k - 1, self.zr))      # k = 0: from the midpoint
        p0, p1 = self._zpt(cmd, k, -self.zr), self._zpt(cmd, k, self.zr)
        ss = ((u - self.ds) / (1 - self.ds))[:, None]
        p = np.where((u < self.ds)[:, None], prev + (p0 - prev) * (u / self.ds)[:, None], p0 + (p1 - p0) * ss)
        return np.where((s < 0)[:, None], 0.0, p)

    def com(self, cmd, s):
        """Bounded LIPM solution: the ZMP convolved with the (w/2) exp(-w|tau|) kernel."""
        return self.kern @ self.zmp(cmd, s + self.tau)

    def feet(self, cmd, s):
        """{side: (x, y, z, yaw, pitch)} at walking time s, and the share of weight on the left foot."""
        def pose(k):
            x, y, yaw, side = self.foot(cmd, k)
            return np.array([float(x), float(y), 0.0, float(yaw)]), "l" if side > 0 else "r"
        if s < 0:
            return {"l": (0.0, Y, 0.0, 0.0, 0.0), "r": (0.0, -Y, 0.0, 0.0, 0.0)}, 0.5
        k = int(s // self.T)
        u = s / self.T - k
        (st, sn), (pr, pn) = pose(k), pose(k - 1)
        out = {sn: tuple(st) + (-self.heel * (1 - smooth(u / self.ds)) if k > 0 else 0.0,)}
        if u < self.ds:                                                   # double support: weight moves over
            out[pn] = tuple(pr) + (self.toe * smooth(u / self.ds) if k > 0 else 0.0,)
            w = u / self.ds if k > 0 else 0.5 + 0.5 * u / self.ds    # the ZMP's share of its way over
            return out, (w if sn == "l" else 1 - w)
        v = (u - self.ds) / (1 - self.ds)
        nx, _ = pose(k + 1)
        f = pr + (nx - pr) * smooth(v)          # cubic: 20 % lower peak speed than a min-jerk quintic
        f[2] = self.lift * 16 * v * v * (1 - v) ** 2
        pitch = (self.toe if k > 0 else 0.0) + (-self.heel - (self.toe if k > 0 else 0.0)) * smooth(v)
        out[pn] = tuple(f) + (pitch,)
        return out, (1.0 if sn == "l" else 0.0)

    # ------------------------------------------------------------------ joints
    def legs(self, pelvis, z, yaw, feet, upper):
        """Joint angles for the pelvis at (x, y, z, yaw), soles at feet; a pitched foot pivots on its toe or heel
        edge, on the floor."""
        Rb = gait.Rz(yaw)
        q = dict(upper)
        for sd, (fx, fy, fz, fyaw, th) in feet.items():
            dx = math.copysign(HALF_FOOT * (1 - math.cos(th)), th) + H_SOLE * math.sin(th)
            dz = HALF_FOOT * abs(math.sin(th)) + H_SOLE * (math.cos(th) - 1)
            v = np.array([fx + dx * math.cos(fyaw) - pelvis[0], fy + dx * math.sin(fyaw) - pelvis[1], fz + dz - z])
            q.update(gait.leg_q(sd, Rb.T @ v, fyaw - yaw, 0.0))
            q[f"{sd}_ankle_pitch"] += th
        return q, gait.MODEL.fk(q), Rb

    def targets(self, t, command, sag=True):
        """Joint commands (dict, all 20) t seconds after the stand pose; sag=False: the planned pose itself."""
        cmd, s = self.clip(command), t - self.t_lead
        feet, wl = self.feet(cmd, s)
        com = self.com(cmd, s)
        z0 = H_SOLE + gait.H0
        z = z0 + (self.z - z0) * float(smooth(t / (0.5 * self.t_lead)))
        yaw = float(self.body(cmd, s)[2])
        c, sn = math.cos(yaw), math.sin(yaw)
        split = (feet["r"][0] - feet["l"][0]) * c + (feet["r"][1] - feet["l"][1]) * sn   # right foot ahead, m
        arm = self.arm_gain * split
        upper = {"l_shoulder_pitch": -arm, "r_shoulder_pitch": arm, "l_elbow": gait.ELBOW, "r_elbow": gait.ELBOW}
        pelvis = com - gait.Rz(yaw)[:2, :2] @ self.off       # the pelvis carries the LIPM mass (see __init__)
        q, T, Rb = self.legs(pelvis, z, yaw, feet, upper)
        tau = gait.MODEL.hold_torques(T, Rb, {"l": wl, "r": 1 - wl}) if sag else {}
        out = {j: q.get(j, 0.0) + gait.SAG_FF * tau.get(j, 0.0) / gait.SERVO_KP[j] for j in gait.JOINTS}
        return {j: min(max(v, gait.LIMIT[j][0]), gait.LIMIT[j][1]) for j, v in out.items()}

    def reference(self, t, command):
        q = self.targets(t, command)
        return np.array([q[j] for j in LEG_JOINTS])


GAIT = DynGait()
PHASE_PERIOD = GAIT.period
V_MAX = GAIT.step_max / GAIT.T


def reference(t, command):
    """Leg commands (12, LEG_JOINTS order) of the dynamic gait: the same call as yuhou_policy_io.reference."""
    return GAIT.reference(t, command)


def targets(t, command, sag=True):
    return GAIT.targets(t, command, sag)

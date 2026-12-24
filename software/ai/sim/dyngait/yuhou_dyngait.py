#!/usr/bin/env python3
"""YuHou dynamic reference gait: LIPM / ZMP walking at 0.45 s steps and up to 0.24 m/s, an alternative to
yuhou_gait's quasi-static 2.7 s steps (0.02 m/s). Planned on the same CAD robot (yuhou_gait.MODEL, leg_q,
hold_torques); check_dyngait.py gives the speed envelope and walks it in the twin.

Per command (vx, vy, wz), held constant: footsteps on the path the command integrates (one per t_step, each under
the body at the middle of its stance step); a ZMP that rolls heel to toe along the stance foot and moves to the next
foot in double support; the CoM is the bounded LIPM solution for that ZMP, x = ZMP convolved with
(w / 2) exp(-w |tau|) (infinite preview), so the pelvis sways only what the dynamics need (+-18 mm). Height: the
pelvis rides the loaded leg held at a near-straight knee (15 deg; Perry: 5-20 deg in stance), an inverted-pendulum
arc as in human walking, handed over between the legs in double support (a 6 mm dip); a loaded foot the pelvis
outruns lifts its heel (a foot landing ahead, its toe) instead of straightening the knee. The swing leg's pitch and
hip-ankle length run as cubic Hermites from lift-off to touch-down, so the foot leaves and lands at rest, the leg
shortened by up to lift at mid-swing; the arms swing against the legs. Joint angles: leg inverse kinematics from the
pelvis (the LIPM mass at its stand-pose offset from the pelvis), plus the servo sag feed-forward of yuhou_gait.

    reference(t, command)  12 leg commands in yuhou_policy_io.LEG_JOINTS order, like yuhou_policy_io.reference
    targets(t, command)    all 20 joints (dict), arms included

t counts from the stand pose (yuhou_gait.crouch_pose): the gait raises the pelvis and starts stepping t_lead =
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


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class DynGait:
    def __init__(self, t_step=0.45, ds=0.20, lift=0.015, step_max=0.11, side_max=0.03, turn_max=0.25,
                 zmp_roll=0.015, zmp_in=0.0, toe=0.4, heel=0.3, arm_gain=2.5, t_lead=None, knee=0.26):
        """t_step: s per step; ds: double-support share of a step; lift: swing leg shortening (m, about the foot
        clearance); step_max, side_max: longest forward and sideways step (m); turn_max: rad per step; zmp_roll: ZMP
        travel heel -> toe on the stance foot, +- m; zmp_in: ZMP inset from the ankle toward the midline (m); toe,
        heel: largest foot pitch onto the toe (heel off) and onto the heel (rad, 0 = flat feet); arm_gain: shoulder
        pitch per m of foot split; knee: stance knee (rad) the pelvis height is planned for."""
        self.T, self.ds, self.lift, self.toe, self.heel = t_step, ds, lift, toe, heel
        self.step_max, self.side_max, self.turn_max = step_max, side_max, turn_max
        self.zr, self.zin, self.arm_gain = zmp_roll, zmp_in, arm_gain
        self.t_lead = 2 * t_step if t_lead is None else t_lead
        self._lift = {}
        # the pelvis rides on the stance leg held at this knee angle (an inverted-pendulum arc, as in human walking)
        self.d = self.reach(knee)
        self.z = H_SOLE + self.d                                        # top of the arc, foot under the hip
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

    @staticmethod
    def reach(knee):
        """Hip pitch - ankle pitch distance (m) at this knee angle."""
        return math.sqrt(gait.L1 ** 2 + gait.L2 ** 2 + 2 * gait.L1 * gait.L2 * math.cos(knee))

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
        out = {sn: tuple(st) + (0.0,)}
        if u < self.ds:                                                   # double support: weight moves over
            out[pn] = tuple(pr) + (0.0,)
            w = u / self.ds if k > 0 else 0.5 + 0.5 * u / self.ds    # the ZMP's share of its way over
            return out, (w if sn == "l" else 1 - w)
        v = (u - self.ds) / (1 - self.ds)
        nx, _ = pose(k + 1)
        f = pr + (nx - pr) * smooth(v)          # cubic: 20 % lower peak speed than a min-jerk quintic
        out[pn] = tuple(f) + (0.0,)
        return out, (1.0 if sn == "l" else 0.0)

    # ------------------------------------------------------------------ joints
    @staticmethod
    def sole(foot):
        """Sole point the leg IK aims at for foot (x, y, z, yaw, pitch): a pitched foot pivots on its toe or heel
        edge, on the floor."""
        fx, fy, fz, fyaw, th = foot
        dx = math.copysign(HALF_FOOT * (1 - math.cos(th)), th) + H_SOLE * math.sin(th)
        dz = HALF_FOOT * abs(math.sin(th)) + H_SOLE * (math.cos(th) - 1)
        return np.array([fx + dx * math.cos(fyaw), fy + dx * math.sin(fyaw), fz + dz])

    def arc(self, sd, foot, pelvis, yaw, d):
        """Pelvis height at which leg sd, sole at foot, is d long hip to ankle (leg_q inverted in closed form)."""
        p = self.sole(foot)
        h = gait.Rz(-foot[3]) @ (gait.Rz(yaw).T @ np.r_[p[:2] - pelvis[:2], 0.0] - gait.PIVOT[sd])
        hyp = gait.ROLL_UP + gait.ROLL_DOWN + math.sqrt(max(d ** 2 - (h[0] - gait.ANKLE_X) ** 2, 0.0))
        return p[2] - gait.PIVOT[sd][2] + gait.SOLE + math.sqrt(max(hyp ** 2 - h[1] ** 2, 0.0))

    def pitch(self, sd, foot, pelvis, yaw, z, landing):
        """Foot pitch that keeps a loaded leg at the planned knee under a pelvis at height z: 0 if the flat foot
        reaches, else the heel lifts (up to toe) or, for a foot landing ahead of the pelvis, the toe (up to heel)."""
        if self.arc(sd, foot, pelvis, yaw, self.d) >= z:
            return 0.0
        fwd = (pelvis[0] - foot[0]) * math.cos(foot[3]) + (pelvis[1] - foot[1]) * math.sin(foot[3])
        sg, lo, hi = (-1.0, 0.0, self.heel) if landing and fwd < 0 else (1.0, 0.0, self.toe)
        for _ in range(24):
            th = 0.5 * (lo + hi)
            lo, hi = (th, hi) if self.arc(sd, foot[:4] + (sg * th,), pelvis, yaw, self.d) < z else (lo, th)
        return sg * hi

    def plan(self, cmd, s, z_ease=1.0):
        """Feet (pitched), left load share, pelvis xy, yaw and height at walking time s; z_ease blends the height in
        from the stand pose. The pelvis rides each loaded leg's arc at the planned knee (an inverted pendulum, as in
        human walking), blended by the load share; a loaded foot the pelvis outruns pitches onto its toe or heel."""
        feet, wl = self.feet(cmd, s)
        yaw = float(self.body(cmd, s)[2])
        pelvis = self.com(cmd, s) - gait.Rz(yaw)[:2, :2] @ self.off      # the pelvis carries the LIPM mass
        ws = {"l": wl, "r": 1 - wl}
        z = sum(float(smooth(w)) * self.arc(sd, feet[sd], pelvis, yaw, self.d) for sd, w in ws.items())
        z0 = H_SOLE + gait.H0                                             # stand pose, eased onto the arcs
        z = z0 + (z - z0) * z_ease
        k = int(s // self.T) if s >= 0 else -1
        for sd in "lr":
            f = feet[sd]
            if s < 0 or s - k * self.T < self.ds * self.T or (wl > 0.5) == (sd == "l"):
                feet[sd] = f[:4] + (self.pitch(sd, f, pelvis, yaw, z, (k % 2 == 0) == (sd == "l")),)
            else:      # swing: pitch and leg length, cubic Hermite from lift-off to touch-down (the foot leaves
                v = float((s / self.T - k - self.ds) / (1 - self.ds))      # and lands at rest), shortened by lift
                h = np.array([(1 + 2 * v) * (1 - v) ** 2, v * (1 - v) ** 2, v * v * (3 - 2 * v), v * v * (v - 1)])
                pitch, d = h @ self.ends(cmd, k, sd)
                f = (f[0], f[1], 0.0, f[3], float(pitch))
                d -= self.lift * 16 * v * v * (1 - v) ** 2
                feet[sd] = (f[0], f[1], z - self.arc(sd, f, pelvis, yaw, d), f[3], f[4])
        return feet, wl, pelvis, yaw, z

    def ends(self, cmd, k, sd, h=0.005):
        """Hermite rows (value, rate x swing time) of foot sd's (pitch, leg length) at lift-off in step k and at
        touch-down (start of step k + 1), the foot still on the floor."""
        key = (cmd, k, sd)
        if key not in self._lift:
            if len(self._lift) > 4096:
                self._lift.clear()

            def at(s):
                feet, _, pelvis, yaw, z = self.plan(cmd, s)
                return np.array([feet[sd][4], self.length(sd, feet[sd], pelvis, yaw, z)])
            a, b = (k + self.ds) * self.T - 1e-9, (k + 1) * self.T + 1e-9
            pa, pb, tsw = at(a), at(b), (1 - self.ds) * self.T
            self._lift[key] = np.array([pa, (pa - at(a - h)) * tsw / h, pb, (at(b + h) - pb) * tsw / h])
        return self._lift[key]

    def length(self, sd, foot, pelvis, yaw, z):
        """Hip pitch - ankle pitch distance of leg sd (the inverse of arc)."""
        p = self.sole(foot)
        w = gait.Rz(-foot[3]) @ (gait.Rz(yaw).T @ (p - np.r_[pelvis[:2], z]) - gait.PIVOT[sd]) + [0, 0, gait.SOLE]
        return math.hypot(w[0] - gait.ANKLE_X, math.hypot(w[1], w[2]) - gait.ROLL_UP - gait.ROLL_DOWN)

    def legs(self, pelvis, z, yaw, feet, upper):
        """Joint angles for the pelvis at (x, y, z, yaw), soles at feet; a pitched foot pivots on its toe or heel
        edge, on the floor."""
        Rb = gait.Rz(yaw)
        q = dict(upper)
        for sd, f in feet.items():
            q.update(gait.leg_q(sd, Rb.T @ (self.sole(f) - np.r_[pelvis[:2], z]), f[3] - yaw, 0.0))
            q[f"{sd}_ankle_pitch"] += f[4]
        return q, gait.MODEL.fk(q), Rb

    def targets(self, t, command, sag=True):
        """Joint commands (dict, all 20) t seconds after the stand pose; sag=False: the planned pose itself."""
        cmd, s = self.clip(command), t - self.t_lead
        feet, wl, pelvis, yaw, z = self.plan(cmd, s, float(smooth(t / (0.5 * self.t_lead))))
        c, sn = math.cos(yaw), math.sin(yaw)
        split = (feet["r"][0] - feet["l"][0]) * c + (feet["r"][1] - feet["l"][1]) * sn   # right foot ahead, m
        arm = self.arm_gain * split
        upper = {"l_shoulder_pitch": -arm, "r_shoulder_pitch": arm, "l_elbow": gait.ELBOW, "r_elbow": gait.ELBOW}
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

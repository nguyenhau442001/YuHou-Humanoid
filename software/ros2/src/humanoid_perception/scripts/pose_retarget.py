"""MediaPipe Pose world landmarks -> YuHou upper-body joint angles (numpy only, no ROS, no MediaPipe).

The robot copies the person's arms and head: shoulder pitch, shoulder roll and elbow per arm, neck yaw and head
pitch. Legs are not imitated (that needs balance control). Joint limits and speed limits come from the CAD URDF
(yuhou_cad.urdf), so the retarget follows the mechanics without copied numbers.

Robot conventions (yuhou_cad.urdf, REP-103 base_link: x forward, y left, z up), arm hanging down at zero:
    shoulder_pitch  about y, negative raises the arm forward      upper arm = Ry(p) Rx(r) (0, 0, -1)
    shoulder_roll   about x, left arm positive / right arm negative raises it sideways
    elbow           about y, negative bends the forearm forward (0 = straight)
    neck_yaw        about z, positive turns the head left
    head_pitch      about y, positive tilts the face down

Known loss: the arm has no upper-arm twist joint, so only the elbow bend angle is copied, not the plane it bends in.

    python3 -m pytest software/ros2/src/humanoid_perception/test/test_pose_retarget.py
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

UPPER_JOINTS = ("l_shoulder_pitch", "l_shoulder_roll", "l_elbow",
                "r_shoulder_pitch", "r_shoulder_roll", "r_elbow",
                "neck_yaw", "head_pitch")

# MediaPipe Pose landmark indices (33-point model); "left" is the person's own left.
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
N_LANDMARKS = 33

ARM_DEGENERATE_COS = 0.15   # |cos(roll)| below this: the arm points straight sideways, pitch is undefined


def load_limits(urdf_text, joints=UPPER_JOINTS):
    """{joint: (lower, upper, velocity)} for the given joints, read from URDF text."""
    root = ET.fromstring(urdf_text)
    out = {}
    for j in root.findall("joint"):
        name = j.get("name")
        if name in joints:
            lim = j.find("limit")
            out[name] = (float(lim.get("lower")), float(lim.get("upper")), float(lim.get("velocity")))
    missing = [j for j in joints if j not in out]
    if missing:
        raise ValueError(f"joints missing from the URDF: {missing}")
    return out


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def torso_frame(lm, vis, min_vis):
    """Rotation whose columns are the person's forward, left and up axes in landmark coordinates.

    left = left shoulder - right shoulder; up = shoulder centre - hip centre, made orthogonal to left. Hips out of
    view fall back to the camera's up (MediaPipe world y points down). Returns None without both shoulders."""
    if vis[L_SHOULDER] < min_vis or vis[R_SHOULDER] < min_vis:
        return None
    y = _unit(lm[L_SHOULDER] - lm[R_SHOULDER])
    if y is None:
        return None
    if vis[L_HIP] >= min_vis and vis[R_HIP] >= min_vis:
        up = (lm[L_SHOULDER] + lm[R_SHOULDER]) / 2 - (lm[L_HIP] + lm[R_HIP]) / 2
    else:
        up = np.array([0.0, -1.0, 0.0])
    z = _unit(up - np.dot(up, y) * y)
    if z is None:
        return None
    return np.column_stack([np.cross(y, z), y, z])


def arm_angles(upper, fore, pitch_upper, prev_pitch=0.0):
    """(pitch, roll, elbow) from unit upper-arm and forearm vectors in the torso frame (robot left-arm side
    convention; a right arm gives a negative roll). pitch_upper is the joint's upper limit, used to unwrap."""
    roll = math.asin(float(np.clip(upper[1], -1.0, 1.0)))
    if abs(math.cos(roll)) < ARM_DEGENERATE_COS:
        pitch = prev_pitch
    else:
        pitch = math.atan2(-upper[0], -upper[2])
        if pitch > pitch_upper:          # overhead and forward is -pi side, not +pi
            pitch -= 2 * math.pi
    elbow = -math.acos(float(np.clip(np.dot(upper, fore), -1.0, 1.0)))
    return pitch, roll, elbow


def raw_angles(lm, vis, mirror=True, min_vis=0.5, prev=None, limits=None, head_pitch_offset=0.0):
    """Joint angles for one frame, before limits and filtering. Joints whose landmarks are not visible keep
    their value from prev. mirror=True: the robot faces the person and moves like a mirror image (the person's
    right arm drives the robot's left arm)."""
    lm = np.asarray(lm, dtype=float)
    vis = np.ones(len(lm)) if vis is None else np.asarray(vis, dtype=float)
    prev = dict(prev or {j: 0.0 for j in UPPER_JOINTS})
    out = dict(prev)
    R = torso_frame(lm, vis, min_vis)
    if R is None:
        return out
    flip = np.array([1.0, -1.0, 1.0]) if mirror else np.ones(3)

    def local(v):
        return flip * (R.T @ v)

    sides = {"l": (L_SHOULDER, L_ELBOW, L_WRIST), "r": (R_SHOULDER, R_ELBOW, R_WRIST)}
    for robot_side in ("l", "r"):
        person_side = ("r" if robot_side == "l" else "l") if mirror else robot_side
        sh, el, wr = sides[person_side]
        if min(vis[sh], vis[el], vis[wr]) < min_vis:
            continue
        upper = _unit(local(lm[el] - lm[sh]))
        fore = _unit(local(lm[wr] - lm[el]))
        if upper is None or fore is None:
            continue
        p_hi = limits[f"{robot_side}_shoulder_pitch"][1] if limits else math.pi / 3
        p, r, e = arm_angles(upper, fore, p_hi, prev[f"{robot_side}_shoulder_pitch"])
        out[f"{robot_side}_shoulder_pitch"], out[f"{robot_side}_shoulder_roll"], out[f"{robot_side}_elbow"] = p, r, e

    if min(vis[NOSE], vis[L_EAR], vis[R_EAR]) >= min_vis:
        f = _unit(local(lm[NOSE] - (lm[L_EAR] + lm[R_EAR]) / 2))
        if f is not None:
            out["neck_yaw"] = math.atan2(f[1], f[0])
            out["head_pitch"] = math.atan2(-f[2], math.hypot(f[0], f[1])) - head_pitch_offset
    return out


class OneEuro:
    """One Euro filter (Casiez et al., CHI 2012): little lag on fast motion, strong smoothing when still."""

    def __init__(self, min_cutoff=1.0, beta=0.3, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        if self.x is None or dt <= 0:
            self.x, self.dx = x, 0.0
            return x
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


class Retargeter:
    """Landmarks in, safe joint targets out: retarget, clamp to the URDF limits, One Euro filter, then limit each
    joint's speed to speed_scale x its URDF velocity. Starts from the rest pose (all zero, clamped)."""

    def __init__(self, limits, mirror=True, min_vis=0.5, min_cutoff=1.0, beta=0.3, speed_scale=0.5,
                 head_pitch_offset=0.0):
        self.limits = limits
        self.mirror, self.min_vis = mirror, min_vis
        self.speed_scale = speed_scale
        self.head_pitch_offset = head_pitch_offset
        self.filters = {j: OneEuro(min_cutoff, beta) for j in UPPER_JOINTS}
        self.q = {j: self._clamp(j, 0.0) for j in UPPER_JOINTS}
        self.raw = dict(self.q)
        self.t = None

    def _clamp(self, j, v):
        lo, hi, _ = self.limits[j]
        return min(max(v, lo), hi)

    def update(self, lm, vis, t):
        """Joint targets {joint: rad} for landmarks seen at time t (s)."""
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        self.raw = raw_angles(lm, vis, self.mirror, self.min_vis, self.raw, self.limits, self.head_pitch_offset)
        for j in UPPER_JOINTS:
            target = self.filters[j](self._clamp(j, self.raw[j]), dt)
            if dt <= 0:                  # first frame (or a repeated stamp): seed the filter, never jump
                continue
            step = self.speed_scale * self.limits[j][2] * dt
            self.q[j] = self._clamp(j, min(max(target, self.q[j] - step), self.q[j] + step))
        return dict(self.q)

#!/usr/bin/env python3
"""Reward (block 4 of the RL pipeline): what the policy is paid for (velocity and turn tracking, upright, height,
foot clearance, staying alive) and penalised for (tilt, sway, drift, jerky or large actions, falling).
A mixin of yuhou_rl_env.YuHouEnv: it reads the env's state (data, command, action_map, v_avg)."""
from collections import deque

import numpy as np

import yuhou_gait as gait
import yuhou_mujoco as mm
from yuhou_rl_config import CONTACT_N, FALL, POSTURE_STD, REWARD_MINIMAL as M, REWARD_STYLE as S, \
    REWARD_TASK as T, RUN_VX
import yuhou_policy_io as io
import sim_compiled

SOLES = ("l_sole", "r_sole")
TORQUE_SOFT = 0.8      # torque_limits: share of each servo's stall torque that is free (legged_gym soft_torque_limit)
STD = {k: np.array([v[j[2:] if j[:2] in ("l_", "r_") else j] for j in gait.JOINTS]) for k, v in POSTURE_STD.items()}


_LEGS = [gait.JOINTS.index(j) for j in io.LEG_JOINTS]
_PLANNED = {}      # (reference targets, roll) -> planned lift: every episode revisits the same reference poses


def _chains():
    """gait.MODEL's sole chains as arrays for sim_compiled._planned_lift (built once)."""
    global _CHAINS
    if _CHAINS is None:
        links = gait.MODEL._chain(SOLES)
        js = [gait.MODEL.joints[gait.MODEL.by_child[ln]] for ln in links]
        _CHAINS = (np.array([links.index(j["parent"]) if j["parent"] in links else -1 for j in js]),
                   np.array([j["axis"] if j["axis"] is not None else np.zeros(3) for j in js], float),
                   np.array([j["axis"] is not None for j in js]), np.array([j["xyz"] for j in js], float),
                   np.array([gait.JOINTS.index(gait.MODEL.by_child[ln]) if gait.MODEL.by_child[ln] in gait.JOINTS
                             else -1 for ln in links]), links.index(SOLES[0]), links.index(SOLES[1]))
    return _CHAINS


_CHAINS = None


def planned_lift(ref, roll):
    """Height of one sole over the other (m) in the reference pose ref (gait.JOINTS order) rolled by roll. Compiled
    (sim_compiled, the same numbers) when numba is there, else cached: every episode revisits the same poses."""
    if sim_compiled.AVAILABLE:
        return sim_compiled._planned_lift(*_chains(), np.asarray(ref, float), float(roll))
    key = (ref[_LEGS].tobytes(), roll)       # the sole chains run through the leg joints only
    hit = _PLANNED.get(key)
    if hit is None:
        if len(_PLANNED) >= 200_000:
            _PLANNED.clear()
        T = gait.MODEL.fk(dict(zip(gait.JOINTS, ref)), SOLES)       # (the arm joints are not on its chains)
        hit = _PLANNED[key] = abs((gait.Rx(roll) @ (T["l_sole"][1] - T["r_sole"][1]))[2])
    return hit


class Reward:
    def _compute_reward(self, action, terminated=False):
        """Locomotion reward function with robust perturbation recovery."""
        if terminated:
            return FALL
        if getattr(self, "reward_set", "full") == "minimal":
            return self._minimal_reward(action)

        r_mat = self.data.xmat[self.base_id].reshape(3, 3)
        v_world = self.data.qvel[self.va:self.va + 3]
        v_base = r_mat.T @ v_world
        omega_base = self.data.qvel[self.va + 3:self.va + 6]     # free-joint qvel: body frame
        # Tracking scores the velocity averaged over about one step (time constant T_STEP): the quasi-static gait's
        # pelvis surges and stops within each step, so the instantaneous speed says little about the walk
        self.v_avg += (np.array([v_base[0], v_base[1], omega_base[2]]) - self.v_avg) * \
            min(1.0, self.control_dt / (0.5 * io.PHASE_PERIOD))
        vx_avg, vy_avg, wz_avg = self.v_avg

        # Speeds are scored in units of the reference gait's own speed and turn rate (io.V_REF, io.W_REF):
        # the CAD robot walks quasi-statically, about 9 mm/s.
        # 1. Forward/Backward velocity tracking with directional progress bonus
        cmd_vx = float(self.command[0])
        # kernels 1 V_REF / 1 W_REF wide: at 0.5 wide a wrong-way turn and a slightly-less-wrong one both scored
        # ~0.02, leaving no gradient toward the command
        r_vel_tracking = float(np.exp(-((vx_avg - cmd_vx) / io.V_REF) ** 2))
        if abs(cmd_vx) > 0.2 * io.V_REF:
            direction_sign = np.sign(cmd_vx)
            progress = (vx_avg * direction_sign) / abs(cmd_vx)
            r_vel_forward = float(np.clip(progress, -0.5, 1.0))   # 1.5 paid overshoot: policy ran 1.6x the command
        else:
            r_vel_forward = float(-abs(vx_avg) / io.V_REF)
        r_lin_vel = T["vel_track"] * r_vel_tracking + T["vel_progress"] * r_vel_forward

        # 2. Angular yaw rate tracking
        r_ang_vel = np.exp(-((wz_avg - self.command[2]) / io.W_REF) ** 2)

        # 3. Upright posture reward & adaptive roll/pitch lean (Direction 2)
        pitch_err, roll_err = self._tilt_error(r_mat)

        p_roll_tilt = S["roll_tilt"] * (roll_err ** 2)
        p_roll_vel = S["roll_vel"] * (omega_base[0] ** 2)
        p_pitch_tilt = S["pitch_tilt"] * (pitch_err ** 2)
        p_pitch_vel = S["pitch_vel"] * (omega_base[1] ** 2)
        r_upright = float(np.exp(-(pitch_err ** 2 + roll_err ** 2) / 0.025))

        # 4. Straight-line tracking penalty (lock y = 0 and yaw = 0 unless turning/strafing)
        base_y = float(self.data.xpos[self.base_id][1] - self.origin[1])
        base_yaw = float(np.arctan2(r_mat[1, 0], r_mat[0, 0]))
        if (getattr(self, "straight_line", False) or abs(self.command[2]) < 0.1 * io.W_REF) and \
                abs(self.command[1]) < 0.2 * io.V_REF:
            p_straight_y = S["straight_y"] * (base_y ** 2)
            p_straight_yaw = S["straight_yaw"] * (base_yaw ** 2)
        else:
            p_straight_y = 0.0
            p_straight_yaw = 0.0

        # 5. Height maintenance (the gait crouches toward H0_LEANED in single support)
        base_z = self.data.xpos[self.base_id][2]
        r_height = np.exp(-((base_z - self.nominal_height) ** 2) / 0.002)

        # 6. Lateral velocity handling (allow side-strafing if commanded)
        if abs(self.command[1]) > 0.2 * io.V_REF:
            # paid as vx is (tracking + progress): with tracking alone at weight 1, standing still under a 0.4 V_REF
            # sidestep kept 85 % of it, and no policy learned to step sideways (the reference gait has no vy)
            r_lat_vel = float(np.exp(-((vy_avg - self.command[1]) / io.V_REF) ** 2))
            lat_progress = float(np.clip(vy_avg * np.sign(self.command[1]) / abs(self.command[1]), -0.5, 1.0))
            p_lateral_vel = T["lat_vel"] * (T["vel_track"] * r_lat_vel + T["vel_progress"] * lat_progress)
        else:
            # bounded: the gait's own weight shift sways the pelvis ~3 V_REF sideways, and an unbounded square
            # of a fall's ~0.3 m/s (-200 a step) made dying early pay more than the -5 termination
            p_lateral_vel = S["lateral_sway"] * (1.0 - np.exp(-(v_base[1] / (3.0 * io.V_REF)) ** 2))

        p_action_rate = S["action_rate"] * np.sum((action - self.prev_action) ** 2)
        p_action_mag = S["action_mag"] * np.sum(action ** 2)

        # 7. Alive bonus
        r_alive = T["alive"]

        # 8. Obstacle Clearance & Dynamic Swing Flight Reward
        l_sole_z = self.data.xpos[self.sole_ids[0]][2]
        r_sole_z = self.data.xpos[self.sole_ids[1]][2]
        swing_h = max(l_sole_z, r_sole_z)
        r_clearance = np.clip((swing_h - 0.5 * gait.LIFT) / (0.5 * gait.LIFT), 0.0, 1.0)

        total_reward = (
            T["lin_vel"] * r_lin_vel +
            T["ang_vel"] * r_ang_vel +
            S["upright"] * r_upright +
            S["height"] * r_height +
            S["clearance"] * r_clearance +
            S["posture"] * self._posture() +
            S["foot_slip"] * self._foot_slip() +
            S["stand_still"] * self._stand_still() +
            r_alive +
            p_lateral_vel +
            p_action_rate +
            p_action_mag +
            p_roll_tilt +
            p_roll_vel +
            p_pitch_tilt +
            p_pitch_vel +
            p_straight_y +
            p_straight_yaw
        )
        return float(total_reward)

    def _tilt_error(self, r_mat):
        """(pitch, roll) off the target. Pitch: lean into a slope (no speed lean: the gait is quasi-static). Roll:
        follow the reference gait's planned pelvis roll toward the loaded foot (yuhou_gait LEAN) when residual."""
        theta_roll = float(np.arctan2(r_mat[2, 1], r_mat[2, 2]))
        theta_pitch = float(np.arctan2(-r_mat[2, 0], np.sqrt(r_mat[2, 1] ** 2 + r_mat[2, 2] ** 2)))
        pitch_err = theta_pitch - float(np.arctan2(-self.model.opt.gravity[0], -self.model.opt.gravity[2]))
        return pitch_err, theta_roll - (self.action_map.ref_roll if self.use_residual else 0.0)

    def _minimal_reward(self, action):
        """REWARD_MINIMAL: 13 terms (+ FALL), after Seo et al. 2025. Tracking (lin_vel, ang_vel) pays from the first
        whole gait cycle on, as gate 1 scores (eval_gates.cycle_mean): over the cycle still filling, travel / cycle
        paid a head start, so the policy leaned into the command early (s13b: 2026-12-24)."""
        total, terms = minimal_rewards(self._minimal_row(action)[None])
        self.reward_terms = {k: v[0] for k, v in terms.items()}
        return float(total[0])

    def _minimal_row(self, action):
        """This robot's inputs to minimal_rewards, one row (layout there); moves its trail and action history on."""
        d, b = self.data, self.base_id
        r_mat = d.xmat[b].reshape(3, 3)
        if self.step_count <= 1:      # tracking: mean (vx, vy, wz) over the last gait cycle (gate 1's measure)
            self.trail = deque(maxlen=round(io.PHASE_PERIOD / self.control_dt) + 1)
            self.action_before2 = self.action_before      # the action two steps back, for action_smooth
        self.trail.append((d.xpos[b][:2].copy(), float(np.arctan2(r_mat[1, 0], r_mat[0, 0]))))
        (p0, y0), (p1, y1) = self.trail[0], self.trail[-1]
        soles, (m0, m1), g = [d.xpos[s] for s in self.sole_ids], d.xmat[self.sole_ids], self.model.opt.gravity
        row = np.concatenate((d.xmat[b], p0, p1, [y0, y1], self.command, [
            float(len(self.trail) == self.trail.maxlen), g[0], g[2], self.action_map.ref_roll if self.use_residual else
            0.0, abs(soles[0][2] - self.ground(soles[0]) - soles[1][2] + self.ground(soles[1])),     # above the floor
            planned_lift(self.action_map.ref, self.action_map.ref_roll), m0[6], m0[7], m1[6], m1[7],
            float((soles[0] - soles[1]) @ r_mat[:, 1]), self._foot_slip(), self._torque_over()],   # gap: base y
            d.qpos[self.all_joint_qadr], self.action_map.ref, action, self.action_before, self.action_before2,
            d.qvel[self.va + 3:self.va + 5]))       # base roll and pitch rate (free-joint qvel: body frame)
        self.action_before2 = self.action_before
        return row

    def _torque_over(self):
        """sum over the 12 leg servos of max(|torque| / stall - TORQUE_SOFT, 0); stall: this episode's (sag,
        realism2's scale) when the servo model is on, else the catalogue's."""
        stall = self.real.stall[:12] if self.real else io.STALL_NM[:12]
        u = np.abs(self.data.actuator_force[self.all_act_ids[:12]]) / stall
        return float(np.maximum(u - TORQUE_SOFT, 0.0).sum())

    def _posture(self):
        """exp(-mean((q - reference command) / std)^2) over the 20 joints, std by the command's regime."""
        c = np.abs(self.command) / io.speed_scale()
        regime = "stand" if (c < 0.1).all() else "run" if c[0] > RUN_VX else "walk"
        err = (self.data.qpos[self.all_joint_qadr] - self.action_map.ref) / STD[regime]
        return float(np.exp(-(err ** 2).mean()))

    def _stand_still(self):
        """Under a command ~0 (every component under 0.1 V_REF / W_REF): the share of feet carrying no weight (read
        from the slip term's contacts, so call after _foot_slip) plus 1 - exp(-mean((q - standing pose) / 0.05)^2)."""
        if np.any(np.abs(self.command) / io.speed_scale() >= 0.1):
            return 0.0
        lifted = sum(not on for _, on in self.feet) / len(self.feet)
        err = (self.data.qpos[self.all_joint_qadr] - self.action_map.q_nominal) / STD["stand"]
        return float(lifted + 1.0 - np.exp(-np.mean(err ** 2)))

    def _foot_slip(self):
        """Horizontal speed (V_REF) summed over the feet that bore weight at this and the last control step."""
        f = getattr(self, "contact_forces", None)       # the observation's, when it read them this step
        f = mm.foot_forces(self.model, self.data, self.prefix) if f is None else f
        feet = [(self.data.xpos[s][:2].copy(), f[2 * k] + f[2 * k + 1] > CONTACT_N)
                for k, s in enumerate(self.sole_ids)]
        slip = sum(np.linalg.norm(p1 - p0) for (p0, on0), (p1, on1) in zip(self.feet, feet) if on0 and on1)
        self.feet = feet
        return float(slip / self.control_dt / io.V_REF)


def minimal_rewards(X):
    """REWARD_MINIMAL total and terms ([robots] each) of the rows of X, one robot's Reward._minimal_row each: base
    xmat (9), trail start and end xy (2 + 2) and yaw (2), command (3), trail full, gravity x and z, reference roll,
    sole lift, planned lift, soles' xmat[6:8] (4), feet gap, slip and torque over (31 values), then the 20 joints, their
    reference,
    and the action, the previous one and the one before (n each), then the base roll and pitch rate (2, rad/s, body
    frame). Many robots in one call: [robots] numpy ops."""
    R, (y0, y1), cmd, ss = X[:, :9].reshape(-1, 3, 3), X[:, 13:15].T, X[:, 15:18], io.speed_scale()
    full, gx, gz, roll, lift, planned, t0, t1, t2, t3, gap, slip, over = X[:, 18:31].T
    d, c, s = X[:, 11:13] - X[:, 9:11], np.cos(y1), np.sin(y1)
    v = np.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], (y1 - y0 + np.pi) % (2 * np.pi) - np.pi], 1)
    err = (v / io.PHASE_PERIOD - cmd) / ss
    p2 = np.float_power      # x ** 2 of a Python or numpy scalar is libm's pow, not always x * x as an array's
    pitch = np.arctan2(-R[:, 2, 0], np.sqrt(p2(R[:, 2, 1], 2) + p2(R[:, 2, 2], 2))) - np.arctan2(-gx, -gz)
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2]) - roll
    q, ref, (a, a1, a2), w = X[:, 31:51], X[:, 51:71], np.split(X[:, 71:-2], 3, axis=1), X[:, -2:]
    c = np.abs(cmd) / ss
    stand = (c < 0.1).all(axis=1)
    std = np.where(stand[:, None], STD["stand"], np.where((c[:, 0] > RUN_VX)[:, None], STD["run"], STD["walk"]))
    terms = {
        "lin_vel": full * np.exp(-(p2(err[:, 0], 2) + p2(err[:, 1], 2)) / M["lin_sigma"] ** 2),
        "ang_vel": full * np.exp(-p2(err[:, 2], 2)),
        "foot_height": np.exp(-p2((lift - planned) / (0.5 * gait.LIFT), 2)),
        "posture": np.exp(-(((q - ref) / std) ** 2).mean(axis=1)),
        "feet": (p2(t0, 2) + p2(t1, 2)) + (p2(t2, 2) + p2(t3, 2)) + np.maximum(0.0, gait.HIP_Y - gap) / gait.HIP_Y,
        "alive": np.ones(len(X)),
        "upright": np.exp(-(p2(pitch, 2) + p2(roll, 2)) / 0.025),
        "action_rate": ((a - a1) ** 2).sum(axis=1),
        "feet_slip": slip,
        "action_smooth": ((a - 2.0 * a1 + a2)[:, :12] ** 2).sum(axis=1),
        "stand_still": stand * np.abs(q[:, :12] - ref[:, :12]).sum(axis=1),
        "torque_limits": over,
        "ang_vel_xy": p2(w[:, 0], 2) + p2(w[:, 1], 2),
    }
    total = 0
    for k, x in terms.items():
        total = total + M[k] * x
    return total, terms

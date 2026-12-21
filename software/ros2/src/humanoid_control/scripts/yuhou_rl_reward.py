#!/usr/bin/env python3
"""Reward (block 4 of the RL pipeline): what the policy is paid for (velocity and turn tracking, upright, height,
foot clearance, staying alive) and penalised for (tilt, sway, drift, jerky or large actions, falling).
A mixin of yuhou_rl_env.YuHouEnv: it reads the env's state (data, command, action_map, v_avg)."""
import numpy as np

import yuhou_gait as gait
import yuhou_mujoco as mm
from yuhou_rl_config import CONTACT_N, FALL, POSTURE_STD, REWARD_STYLE as S, REWARD_TASK as T, RUN_VX
import yuhou_policy_io as io

STD = {k: np.array([v[j[2:] if j[:2] in ("l_", "r_") else j] for j in gait.JOINTS]) for k, v in POSTURE_STD.items()}
SPEED = np.array([io.V_REF, io.V_REF, io.W_REF])


class Reward:
    def _compute_reward(self, action, terminated=False):
        """Locomotion reward function with robust perturbation recovery."""
        if terminated:
            return FALL

        r_mat = self.data.xmat[self.base_id].reshape(3, 3)
        v_world = self.data.qvel[self.va:self.va + 3]
        v_base = r_mat.T @ v_world
        omega_base = r_mat.T @ self.data.qvel[self.va + 3:self.va + 6]
        # Tracking scores the velocity averaged over about one step (time constant T_STEP): the quasi-static gait's
        # pelvis surges and stops within each step, so the instantaneous speed says little about the walk
        self.v_avg += (np.array([v_base[0], v_base[1], omega_base[2]]) - self.v_avg) * \
            min(1.0, self.control_dt / gait.T_STEP)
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
        theta_roll = float(np.arctan2(r_mat[2, 1], r_mat[2, 2]))
        theta_pitch = float(np.arctan2(-r_mat[2, 0], np.sqrt(r_mat[2, 1] ** 2 + r_mat[2, 2] ** 2)))

        # Pitch: lean into a slope (no speed lean: the gait is quasi-static). Roll: follow the reference
        # gait's planned pelvis roll toward the loaded foot (yuhou_gait LEAN) when residual, else stay level.
        g_x = -self.model.opt.gravity[0]
        g_z = -self.model.opt.gravity[2]
        pitch_err = theta_pitch - float(np.arctan2(g_x, g_z))
        roll_err = theta_roll - (self.action_map.ref_roll if self.use_residual else 0.0)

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

    def _posture(self):
        """exp(-mean((q - reference command) / std)^2) over the 20 joints, std by the command's regime."""
        c = np.abs(self.command) / SPEED
        regime = "stand" if np.all(c < 0.1) else "run" if c[0] > RUN_VX else "walk"
        err = (self.data.qpos[self.all_joint_qadr] - self.action_map.ref) / STD[regime]
        return float(np.exp(-np.mean(err ** 2)))

    def _stand_still(self):
        """Under a command ~0 (every component under 0.1 V_REF / W_REF): the share of feet carrying no weight (read
        from the slip term's contacts, so call after _foot_slip) plus 1 - exp(-mean((q - standing pose) / 0.05)^2)."""
        if np.any(np.abs(self.command) / SPEED >= 0.1):
            return 0.0
        lifted = sum(not on for _, on in self.feet) / len(self.feet)
        err = (self.data.qpos[self.all_joint_qadr] - self.action_map.q_nominal) / STD["stand"]
        return float(lifted + 1.0 - np.exp(-np.mean(err ** 2)))

    def _foot_slip(self):
        """Horizontal speed (V_REF) summed over the feet that bore weight at this and the last control step."""
        f = mm.foot_forces(self.model, self.data, self.prefix)
        feet = [(self.data.xpos[s][:2].copy(), f[2 * k] + f[2 * k + 1] > CONTACT_N)
                for k, s in enumerate(self.sole_ids)]
        slip = sum(np.linalg.norm(p1 - p0) for (p0, on0), (p1, on1) in zip(self.feet, feet) if on0 and on1)
        self.feet = feet
        return float(slip / self.control_dt / io.V_REF)

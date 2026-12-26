#!/usr/bin/env python3
"""Randomization (block 5 of the RL pipeline): per episode, floor friction and slope, drop and tilt at spawn, payload,
torque sag, obstacles and sim_realism's servo and sensor draws; per step, a push every 5-6 s and hurdles.
push_kick > 0 (m/s): the push is a base velocity kick instead, legged_gym's push_robots (Rudin 2022): every 3-5 s,
dvx and dvy each uniform in +-push_kick, added to the floating base (the whole robot, no spin). push_scale (default
1) multiplies the push force alone (a torso push also tips the robot: 8 N x 0.1 s fell where a 0.43 m/s kick did not).
Every range is pulled toward nominal by the curriculum level dr_level (0 nominal, 1 full). stress (default 1)
widens floor friction, link mass, CoM, latency and push ranges further, for the gate-2 stress test (eval_gates).
A mixin of yuhou_rl_env.YuHouEnv."""
import numpy as np

from yuhou_rl_config import RANDOMIZE as R
import yuhou_policy_io as io


def slope_gravity(level=1.0):
    """Gravity of a floor sloped up to +-10 deg (times the curriculum level) about y."""
    s_rad = np.radians(np.random.uniform(-R["slope_deg"], R["slope_deg"]) * level)
    return [-9.81 * np.sin(s_rad), 0.0, -9.81 * np.cos(s_rad)]


class Randomize:
    def toward(self, lo, hi, nominal):
        """A draw in [lo, hi], pulled toward nominal by the curriculum level."""
        return nominal + (np.random.uniform(lo, hi) - nominal) * self.dr_level

    def set_friction(self, sliding_friction):
        """Set ground contact friction coefficient."""
        if self.floor_geom_id is not None:
            self.model.geom_friction[self.floor_geom_id, 0] = float(sliding_friction)

    def apply_perturbation(self, force, duration_steps=5):
        """Apply an external force vector (Fx, Fy, Fz in Newtons) to the torso base for N steps."""
        self.perturb_force = np.asarray(force, dtype=np.float64)
        self.perturb_steps_left = int(duration_steps)

    def push_interval(self):
        """Control steps to the next push."""
        key = "kick_interval_s" if getattr(self, "push_kick", 0.0) > 0 else "push_interval_s"
        return int(round(np.random.uniform(*R[key]) / self.control_dt))

    def _randomize_episode(self, height_offset, tilt_angle):
        """The episode's draws at reset; returns the (possibly drawn) spawn drop and tilt."""
        if self.real:
            self.real.randomize(self.model, self.domain_rand, self.dr_level, self.stress)

        # Domain randomization: randomize friction, drop height, and tilt impact
        L = self.dr_level
        if self.domain_rand:
            if not self.shared:          # floor and gravity are the scene's: YuHouScene draws them
                mu = self.default_friction + (self.toward(*R["friction"], self.default_friction)
                                              - self.default_friction) * self.stress
                self.set_friction(max(0.05, mu))
            if height_offset == 0.0 and tilt_angle is None and np.random.rand() < R["drop_prob"]:
                height_offset = np.random.uniform(*R["drop_m"]) * L
                rand_pitch = np.random.uniform(-R["drop_tilt_rad"], R["drop_tilt_rad"]) * L
                rand_roll = np.random.uniform(-R["drop_tilt_rad"], R["drop_tilt_rad"]) * L
                tilt_angle = (rand_pitch, rand_roll)

            # Slope incline domain randomization (up to +-10 deg)
            if not self.shared:
                sloped = np.random.rand() < R["slope_prob"]
                self.model.opt.gravity[:] = slope_gravity(L) if sloped else self.orig_gravity

            # Base payload mass domain randomization (+0.05 to +0.25 kg)
            if np.random.rand() < R["payload_prob"]:
                self.model.body_mass[self.base_id] = self.orig_mass + np.random.uniform(*R["payload_kg"]) * L
            else:
                self.model.body_mass[self.base_id] = self.orig_mass

            # Actuator torque sag: 75-100 % for all joints in a quarter of episodes; realism2: per joint, every one
            ids = self.all_act_ids
            if getattr(self, "realism2", False):
                s = 1.0 + (np.random.uniform(*R["torque_scale2"], len(ids)) - 1.0) * L
            elif np.random.rand() < R["torque_sag_prob"]:
                s = self.toward(R["torque_sag"], 1.0, 1.0)
            else:
                s = 1.0
            self.model.actuator_forcerange[ids] = self.orig_forcerange[ids] * np.reshape(s, (-1, 1))

            # Obstacle hurdle crossings
            self.obstacle_active = bool(np.random.rand() < R["hurdle_prob"] * L)
        else:
            if not self.shared:
                self.set_friction(self.default_friction)
                self.model.opt.gravity[:] = self.orig_gravity
            self.model.body_mass[self.base_id] = self.orig_mass
            self.model.actuator_forcerange[self.all_act_ids] = self.orig_forcerange[self.all_act_ids]
            self.obstacle_active = self.obstacle_rand
        if getattr(self, "terrain", None):
            self.terrain.reset(self)
        return height_offset, tilt_angle

    def _disturb(self):
        """Before each control step's physics: pushes, terrain jitter and hurdles."""
        # Random kick disturbance during training
        kick = getattr(self, "push_kick", 0.0)
        if self.domain_rand and self.perturb_prob > 0.0 and kick > 0 and self.step_count >= self.push_at:
            self.data.qvel[self.va:self.va + 2] += np.random.uniform(-kick, kick, 2) * self.dr_level * self.stress
            self.push_at = self.step_count + self.push_interval()
        elif self.domain_rand and self.perturb_prob > 0.0 and self.step_count >= self.push_at:
            angle = np.random.uniform(0, 2 * np.pi)
            mag = np.random.uniform(*R["push_n"]) * self.dr_level * self.stress * getattr(self, "push_scale", 1.0)
            self.perturb_force = np.array([mag * np.cos(angle), mag * np.sin(angle), 0.0])
            self.perturb_steps_left = np.random.randint(*R["push_steps"])
            self.push_at = self.step_count + self.push_interval()

        # Apply perturbation force if active
        if self.perturb_steps_left > 0:
            self.data.xfrc_applied[self.base_id, :3] = self.perturb_force
            self.perturb_steps_left -= 1
        else:
            self.data.xfrc_applied[self.base_id, :3] = 0.0

        # Obstacle hurdle domain randomization: a swing foot clips it, so only under a walking command (both soles
        # sit under the hurdle height at a stand, which lifted the whole robot every 0.5 s in ~43 % of episodes)
        if self.domain_rand or self.obstacle_rand:
            walking = np.any(np.abs(self.command) / io.speed_scale() >= 0.1)
            if getattr(self, "obstacle_active", False) and walking and (self.step_count % 25 == 12):
                l_z = self.data.xpos[self.sole_ids[0]][2]
                r_z = self.data.xpos[self.sole_ids[1]][2]
                swing_z = max(l_z, r_z)
                hurdle_h = float(np.random.uniform(0.010, 0.018))
                if swing_z < hurdle_h:
                    self.data.xfrc_applied[self.base_id, 0] -= float(np.random.uniform(1.0, 2.5))
                    self.data.qpos[self.qa + 2] += 0.005

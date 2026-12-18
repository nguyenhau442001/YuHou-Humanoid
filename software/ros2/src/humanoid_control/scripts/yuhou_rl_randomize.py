#!/usr/bin/env python3
"""Randomization (block 5 of the RL pipeline): per episode, floor friction and slope, drop and tilt at spawn, payload,
torque sag, terrain, obstacles and sim_realism's servo and sensor draws; per step, pushes, terrain jitter and
hurdles. Every range is pulled toward nominal by the curriculum level dr_level (0 nominal, 1 full).
A mixin of yuhou_rl_env.YuHouEnv."""
import numpy as np


def slope_gravity(level=1.0):
    """Gravity of a floor sloped up to +-10 deg (times the curriculum level) about y."""
    s_rad = np.radians(np.random.uniform(-10.0, 10.0) * level)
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

    def _randomize_episode(self, height_offset, tilt_angle):
        """The episode's draws at reset; returns the (possibly drawn) spawn drop and tilt."""
        if self.real:
            self.real.randomize(self.model, self.domain_rand, self.dr_level)

        # Domain randomization: randomize friction, drop height, and tilt impact
        L = self.dr_level
        if self.domain_rand:
            if not self.shared:          # floor and gravity are the scene's: YuHouScene draws them
                self.set_friction(self.toward(0.2, 1.2, self.default_friction))
            if height_offset == 0.0 and tilt_angle is None and np.random.rand() < 0.45:
                height_offset = np.random.uniform(0.01, 0.06) * L
                rand_pitch = np.random.uniform(-0.20, 0.20) * L
                rand_roll = np.random.uniform(-0.20, 0.20) * L
                tilt_angle = (rand_pitch, rand_roll)

            # Slope incline domain randomization (up to +-10 deg)
            if not self.shared:
                self.model.opt.gravity[:] = slope_gravity(L) if np.random.rand() < 0.30 else self.orig_gravity

            # Base payload mass domain randomization (+0.05 to +0.25 kg)
            if np.random.rand() < 0.30:
                self.model.body_mass[self.base_id] = self.orig_mass + np.random.uniform(0.05, 0.25) * L
            else:
                self.model.body_mass[self.base_id] = self.orig_mass

            # Actuator torque sag domain randomization (75% to 100%)
            if np.random.rand() < 0.25:
                self.model.actuator_forcerange[self.all_act_ids] = \
                    self.orig_forcerange[self.all_act_ids] * self.toward(0.75, 1.0, 1.0)
            else:
                self.model.actuator_forcerange[self.all_act_ids] = self.orig_forcerange[self.all_act_ids]

            # Non-flat terrain roughness (micro-bumps & cracks)
            if np.random.rand() < 0.45:
                self.terrain_roughness = float(np.random.uniform(0.004, 0.014)) * L
            else:
                self.terrain_roughness = 0.0

            # Obstacle hurdle crossings
            self.obstacle_active = bool(np.random.rand() < 0.45 * L)
        else:
            if not self.shared:
                self.set_friction(self.default_friction)
                self.model.opt.gravity[:] = self.orig_gravity
            self.model.body_mass[self.base_id] = self.orig_mass
            self.model.actuator_forcerange[self.all_act_ids] = self.orig_forcerange[self.all_act_ids]
            self.obstacle_active = self.obstacle_rand
        return height_offset, tilt_angle

    def _disturb(self):
        """Before each control step's physics: pushes, terrain jitter and hurdles."""
        # Random kick disturbance during training
        if self.domain_rand and self.perturb_prob > 0.0 and self.perturb_steps_left == 0:
            if np.random.rand() < self.perturb_prob:
                angle = np.random.uniform(0, 2 * np.pi)
                mag = np.random.uniform(1.0, 7.5) * self.dr_level
                self.perturb_force = np.array([mag * np.cos(angle), mag * np.sin(angle), 0.0])
                self.perturb_steps_left = np.random.randint(2, 5)

        # Apply perturbation force if active
        if self.perturb_steps_left > 0:
            self.data.xfrc_applied[self.base_id, :3] = self.perturb_force
            self.perturb_steps_left -= 1
        else:
            self.data.xfrc_applied[self.base_id, :3] = 0.0

        # Non-flat uneven terrain & obstacle hurdle domain randomization
        if self.domain_rand or self.obstacle_rand or self.terrain_roughness > 0.0:
            if self.terrain_roughness > 0.0 and (self.step_count % 6 == 0):
                z_jitter = float(np.random.uniform(-self.terrain_roughness, self.terrain_roughness))
                self.data.qpos[self.qa + 2] = max(self.fall_height, self.data.qpos[self.qa + 2] + z_jitter)

            if getattr(self, "obstacle_active", False) and (self.step_count % 25 == 12):
                l_z = self.data.xpos[self.sole_ids[0]][2]
                r_z = self.data.xpos[self.sole_ids[1]][2]
                swing_z = max(l_z, r_z)
                hurdle_h = float(np.random.uniform(0.010, 0.018))
                if swing_z < hurdle_h:
                    self.data.xfrc_applied[self.base_id, 0] -= float(np.random.uniform(1.0, 2.5))
                    self.data.qpos[self.qa + 2] += 0.005

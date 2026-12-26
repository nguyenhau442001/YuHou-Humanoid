#!/usr/bin/env python3
"""Terrain (--terrain): the floor plane becomes a MuJoCo heightfield, still named "floor" (friction randomization and
contacts unchanged), redrawn at every reset. Kinds (yuhou_rl_config TERRAIN):
    flat    all at 0
    rough   bumps: every grid point (cell_m apart, as legged_gym) raised up to bump_m, linear in between
    ramp    pyramid around the spawn: flat pad, ramp up (or down) at the slope, plateau, back down (up): every heading
            meets slope transitions both ways, walking forward or back or sideways
    cross   a slope across x (height ~ y) that fades in past the pad: walking along x meets a side slope
The robot spawns on a flat, smooth pad (|x|, |y| < pad_m) at height 0, so the reset's spawn height holds. Gravity
stays world -z on ramp and cross episodes (the tilted-gravity slope is reset there: no compound slopes), so the
MPU6050 reads the true vertical. Curriculum (Rudin et al. 2022): a per-robot level in [0, 1] rises by level_step after
an episode survived, falls after a fall, jumps to a random level with random_level; the difficulty is the level times
the randomization level (capped at 1): slope slope_deg[0] .. [1], bump height bump_m[0] .. [1]. Every kind but flat
carries bumps. Cost: a 4 cm grid gave 3-5 contacts per foot and doubled mj_step; at 10 cm a foot meets 1-2 cells.
"""
import mujoco
import numpy as np

import yuhou_mujoco as mm
from yuhou_rl_config import TERRAIN as C

ELEV = 0.4          # m: heights span -ELEV / 2 .. +ELEV / 2
KINDS = tuple(C["kinds"])


def build_model(visual=False):
    """The single-robot twin (yuhou_rl_model.build_yuhou_model) with its floor plane made a flat heightfield. visual
    False drops the 40 visual meshes (no contact, no mass; the ToF ray met none in 6000 random-action steps): 4.3 ->
    0.2 MB a robot, the same physics and observations bit for bit (test_yuhou_rl_fastenv)."""
    spec = mujoco.MjSpec.from_string(mm.cad_mjcf())
    spec.compiler.discardvisual = not visual
    n = int(round(C["size_m"] / C["cell_m"])) + 1
    spec.add_hfield(name="terrain", size=[C["size_m"] / 2, C["size_m"] / 2, ELEV, 0.05], nrow=n, ncol=n,
                    userdata=[0.5] * (n * n))
    floor = spec.geom("floor")
    floor.type, floor.hfieldname, floor.pos = mujoco.mjtGeom.mjGEOM_HFIELD, "terrain", [0.0, 0.0, -ELEV / 2]
    return spec.compile()


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def heights(kind, deg=0.0, sign=1.0, bump=0.0, run=None, top=None, rng=np.random):
    """(n, n) heights (m), row = y, column = x, centre at the origin."""
    n, pad = int(round(C["size_m"] / C["cell_m"])) + 1, C["pad_m"]
    x = np.linspace(-C["size_m"] / 2, C["size_m"] / 2, n)
    X, Y = np.meshgrid(x, x)
    r = np.maximum(np.abs(X), np.abs(Y)) - pad              # distance outside the pad (square: L-infinity)
    k, run, top = np.tan(np.radians(deg)), C["ramp_m"] if run is None else run, C["top_m"] if top is None else top
    if kind == "ramp":
        h = sign * k * (np.clip(r, 0.0, run) - np.clip(r - run - top, 0.0, run))
    elif kind == "cross":
        h = sign * k * Y * smooth((np.abs(X) - pad) / C["twist_m"])
    else:
        h = np.zeros((n, n))
    if bump > 0.0 and kind != "flat":                       # a bump at every grid point, faded in off the pad
        h = h + rng.uniform(0.0, bump, (n, n)) * smooth(r / C["cell_m"])
    return np.clip(h, -0.45 * ELEV, 0.45 * ELEV)


class Terrain:
    """One robot's heightfield (a single-robot model) and its curriculum level."""

    def __init__(self, model):
        self.model, self.hf = model, model.hfield("terrain").id
        self.n = int(model.hfield_nrow[self.hf])
        adr = int(model.hfield_adr[self.hf])
        self.data = model.hfield_data[adr:adr + self.n * self.n]
        self.level, self.kind, self.h = 0.0, "flat", np.zeros((self.n, self.n))

    def set(self, kind, deg=0.0, sign=1.0, bump=0.0, **kw):
        """Lay this terrain (see heights)."""
        self.kind, self.h = kind, heights(kind, deg, sign, bump, **kw)
        self.data[:] = (self.h.ravel() + ELEV / 2) / ELEV

    def height(self, x, y):
        """Ground height (m) at world (x, y), bilinear in the grid."""
        half, cell = C["size_m"] / 2, C["cell_m"]      # Python floats: the same numbers as numpy, 1/5 the time
        cx, cy = (min(max(float(x), -half), half) + half) / cell, (min(max(float(y), -half), half) + half) / cell
        ix, iy = min(int(cx), self.n - 2), min(int(cy), self.n - 2)
        fx, fy, h = cx - ix, cy - iy, self.h
        return float((1 - fy) * ((1 - fx) * h[iy, ix] + fx * h[iy, ix + 1])
                     + fy * ((1 - fx) * h[iy + 1, ix] + fx * h[iy + 1, ix + 1]))

    def reset(self, env):
        """At env's reset, before its step count is cleared: update the level from the last episode, draw the next."""
        if env.step_count > 0:
            up = env.step_count >= env.episode_limit
            self.level = float(np.clip(self.level + (C["level_step"] if up else -C["level_step"]), 0.0, 1.0))
        if np.random.rand() < C["random_level"]:
            self.level = float(np.random.rand())
        d = self.level * min(1.0, env.dr_level)
        kind = np.random.choice(KINDS, p=[C["kinds"][k] for k in KINDS])
        lo, hi = C["slope_deg"]
        self.set(kind, np.random.uniform(lo, lo + (hi - lo) * d), np.random.choice([-1.0, 1.0]),
                 C["bump_m"][0] + (C["bump_m"][1] - C["bump_m"][0]) * d)
        if kind in ("ramp", "cross") and not env.shared:
            env.model.opt.gravity[:] = env.orig_gravity

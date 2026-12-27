"""The fast env paths give the same numbers as the code they replaced: at the s18 training flags (realism2, terrain,
perception, privileged critic, minimal reward, dynamic residual gait), YuHouEnv.step() is compared bit for bit with
the general act / substep() / mj_step / finish loop running the pre-2026-12-25 copies below of Realism.substep,
foot_forces, tof_range, Terrain.height and the reward's reference FK (uncached); and the substep's indexed path (ids
not contiguous) gives the same numbers as its views into MuJoCo's arrays.

    python3 -m pytest software/ros2/src/humanoid_control/test/test_yuhou_rl_fastenv.py
"""
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import mujoco
    import sim_realism as sr
    import yuhou_gait as gait
    import yuhou_mujoco as mm
    import yuhou_rl_env as E
    import yuhou_rl_reward as reward
    from yuhou_rl_terrain import C
except ImportError:
    mujoco = None

needs_mujoco = pytest.mark.skipif(mujoco is None, reason="MuJoCo not installed")
KW = dict(domain_rand=True, perturb_prob=0.06, use_residual=True, use_phase=True, use_perception=True,
          privileged=True, action_bound=0.4, reward_set="minimal", realism2=True, ref_gait="dynamic", terrain=True)


def old_substep(self, model, data):
    while self.queue and self.queue[0][0] <= data.time + 1e-9:
        cmd = self.queue.popleft()[1]
        if self.frame:
            self.reg = cmd
        else:
            self.target = sr.play(self.target, cmd, self.backlash)
    k = math.floor((data.time - self.phase) / self.frame) if self.frame else None
    if k != self.frame_k:
        self.frame_k, self.target = k, sr.play(self.target, self.reg, self.backlash)
    act, dof, qadr = self.ix
    q = data.qpos[qadr]
    err = self.target - q
    data.ctrl[act] = q + np.sign(err) * np.maximum(np.abs(err) - self.deadband / 2, 0.0)
    lo, hi = sr.force_limits(self.stall, self.w0, data.qvel[dof])
    model.actuator_forcerange[act, 0], model.actuator_forcerange[act, 1] = lo, hi


def old_foot_forces(model, data, prefix=""):
    out = np.zeros(4)
    feet = {model.body(f"{prefix}{s}_ankle_roll_link").id: i for i, s in enumerate("lr")}
    soles = [model.body(f"{prefix}{s}_sole").id for s in "lr"]
    f6 = np.zeros(6)
    for k in range(data.ncon):
        c = data.contact[k]
        for g in (c.geom1, c.geom2):
            side = feet.get(int(model.geom_bodyid[g]))
            if side is None:
                continue
            mujoco.mj_contactForce(model, data, k, f6)
            sole = soles[side]
            ahead = (data.xmat[sole].reshape(3, 3).T @ (c.pos - data.xpos[sole]))[0] >= 0.0
            out[2 * side + int(ahead)] += abs(f6[0])
    return out


def old_tof_range(model, data, max_range=2.0, prefix=""):
    tof = model.body(prefix + "tof_link").id
    geom = np.zeros(1, dtype=np.int32)
    d = mujoco.mj_ray(model, data, data.xpos[tof], data.xmat[tof].reshape(3, 3)[:, 0], None, 1,
                      model.body(prefix + "head_pitch_link").id, geom)
    return float(d) if 0.0 <= d <= max_range else max_range


def old_height(self, x, y):
    c = (np.clip([x, y], -C["size_m"] / 2, C["size_m"] / 2) + C["size_m"] / 2) / C["cell_m"]
    i0 = np.minimum(c.astype(int), self.n - 2)
    f = c - i0
    (ix, iy), (fx, fy), h = i0, f, self.h
    return float((1 - fy) * ((1 - fx) * h[iy, ix] + fx * h[iy, ix + 1])
                 + fy * ((1 - fx) * h[iy + 1, ix] + fx * h[iy + 1, ix + 1]))


def old_planned_lift(ref, roll):
    T = gait.MODEL.fk(dict(zip(gait.JOINTS, ref)), reward.SOLES)
    return abs((gait.Rx(roll) @ (T["l_sole"][1] - T["r_sole"][1]))[2])


def run(steps, old, views=True):
    """(obs, reward, terminated, truncated) of each step, auto-reset like the worker; old: the replaced code; views
    False: the substep indexes MuJoCo's arrays every call, as for ids that are not contiguous."""
    np.random.seed(7)
    env = E.YuHouEnv(**KW)
    env.dr_level = 1.0
    if not views:
        env.real.ix = (env.real.act, env.real.dof, env.real.qadr)
    if old:
        env.real.substep = types.MethodType(old_substep, env.real)
        env.terrain.height = types.MethodType(old_height, env.terrain)
    out, rng = [(env.reset(), 0.0, False, False)], np.random.default_rng(3)
    for _ in range(steps):
        a = rng.uniform(-1.0, 1.0, env.act_dim)
        if old:
            env.act(a)
            for _ in range(env.decimation):
                env.substep()
                mujoco.mj_step(env.model, env.data)
            res = env.finish(a)
        else:
            res = env.step(a)
        out.append(res[:4])
        if res[2] or res[3]:
            out.append((env.reset(), 0.0, False, False))
    return out


@needs_mujoco
def test_fast_step_matches_replaced_code(monkeypatch):
    E.io.set_gait("dynamic")
    try:
        new = run(300, old=False)
        indexed = run(300, old=False, views=False)
        for mod in (mm, E.mm, reward.mm):
            monkeypatch.setattr(mod, "foot_forces", old_foot_forces)
            monkeypatch.setattr(mod, "tof_range", old_tof_range)
        monkeypatch.setattr(reward, "planned_lift", old_planned_lift)
        ref = run(300, old=True)
    finally:
        E.io.set_gait("quasi")
    assert len(new) == len(ref) and sum(r[2] or r[3] for r in ref) >= 1      # an episode ended and was reset
    for a, b, c in zip(new, ref, indexed):
        assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]
        assert np.array_equal(a[0], c[0]) and a[1:] == c[1:]
    assert len(indexed) == len(new)


@needs_mujoco
def test_training_model_without_visual_meshes_is_bit_identical(monkeypatch):
    """The terrain model drops the visual meshes (4.3 -> 0.2 MB a robot): a 200-step rollout gives the same numbers
    as the model that keeps them, and the inertials, collision geoms and ToF ray do not change."""
    build = E.yuhou_rl_terrain.build_model
    lean, full = build(), build(visual=True)
    assert lean.nmesh == 0 and full.nmesh > 0 and lean.nbuffer < full.nbuffer / 10
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat"):
        assert np.array_equal(getattr(lean, f), getattr(full, f))
    E.io.set_gait("dynamic")
    try:
        new = run(200, old=False)
        monkeypatch.setattr(E.yuhou_rl_terrain, "build_model", lambda: build(visual=True))
        ref = run(200, old=False)
    finally:
        E.io.set_gait("quasi")
    assert len(new) == len(ref)
    for a, b in zip(new, ref):
        assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]


def test_sim_dt_keeps_the_control_step():
    """--sim-dt 0.002: half the physics steps per 20 ms control step, and the env still walks."""
    import yuhou_rl_env as E
    env = E.YuHouEnv(domain_rand=True, use_residual=True, use_perception=True, realism2=True, sim_dt=0.002)
    assert env.model.opt.timestep == 0.002 and env.decimation == 10
    assert math.isclose(env.control_dt, 0.02)
    obs = env.reset()
    for _ in range(25):
        obs, _, term, _, _ = env.step(np.zeros(env.act_dim))
    assert np.all(np.isfinite(obs)) and not term


class Conn:
    """A worker's pipe: a reset, then `steps` steps of n robots' fixed actions; keeps what the worker sends."""
    def __init__(self, steps, n):
        rng = np.random.default_rng(5)
        self.cmds = [("reset", None)] + [("step", rng.normal(0.0, 0.3, (n, 32))) for _ in range(steps)]
        self.out = []

    def recv(self):
        if not self.cmds:
            raise EOFError
        return self.cmds.pop(0)

    def send(self, x):
        self.out.append(x)


@needs_mujoco
@pytest.mark.parametrize("compiled, sim_dt, emf", [(False, 0.002, False), (True, 0.002, False), (True, 0.004, False),
                                                   (False, 0.004, True), (True, 0.004, True)])
def test_batched_worker_matches_robot_by_robot(monkeypatch, compiled, sim_dt, emf):
    """step_batch (3 robots at a time: realism substep and minimal reward as [robots, ...] numpy ops; compiled: the
    physics, servo law, foot forces, ToF and sensor models + observation in numba, sim_compiled) sends the same obs,
    rewards, dones, episodes and final observations as stepping each robot on its own: 8 robots, 300 steps. emf: with
    servo_emf (the drive share's bound in all three servo laws)."""
    import sim_compiled as sc
    if compiled and not sc.AVAILABLE:
        pytest.skip("numba not installed")
    calls = {}
    for name in ("_physics", "_sensors", "_sense_obs", "_finish_obs", "_row"):
        f = getattr(sc, name, None)
        monkeypatch.setattr(sc, name, lambda *a, _f=f, _n=name: calls.update({_n: calls.get(_n, 0) + 1}) or _f(*a),
                            raising=False)
    monkeypatch.setattr(E, "BATCH", 3)
    E.io.set_gait("dynamic")
    try:
        new, ref = Conn(300, 8), Conn(300, 8)
        for conn, batched in ((new, True), (ref, False)):
            E._worker(conn, 8, dict(KW, sim_dt=sim_dt, push_scale=1.5, servo_emf=emf), 11, batched=batched,
                      compiled=compiled)
    finally:
        E.io.set_gait("quasi")
    steps = 300 * 3                                                 # 300 steps of 3 batches
    assert calls == ({"_physics": steps, "_sensors": steps, "_sense_obs": calls.get("_sense_obs"),
                      "_finish_obs": calls.get("_sense_obs"), "_row": calls.get("_row")} if compiled else {})
    resets = sum(len(r[4]) for r in ref.out[1:])
    assert not compiled or calls["_sense_obs"] >= 300 * 8 - resets and calls["_row"] >= 300 * 8 - 2 * resets
    new, ref = new.out, ref.out
    assert np.array_equal(new[0], ref[0]) and len(new) == len(ref) == 301
    assert sum(len(r[4]) for r in ref) >= 2                         # episodes ended and robots were reset
    for a, b in zip(new[1:], ref[1:]):
        assert all(np.array_equal(x, y) for x, y in zip(a[:4], b[:4])) and a[4] == b[4]
        assert a[5].keys() == b[5].keys() and all(np.array_equal(a[5][k], b[5][k]) for k in a[5])


@needs_mujoco
@pytest.mark.parametrize("gait_name", ["quasi", "dynamic"])
def test_compiled_action_map_matches_numpy(gait_name):
    """ActionMap.fast (sim_compiled._action_map) gives the numpy path's targets, reference and roll bit for bit:
    residual or not, absolute bound or scale, 12 or 32 actions, commands that stand, creep, walk and turn."""
    import sim_compiled as sc
    if not sc.AVAILABLE:
        pytest.skip("numba not installed")
    rng = np.random.default_rng(3)
    try:
        for residual in (True, False):
            for bound in (0.0, 0.4):
                for n in (12, 32):
                    maps = [E.io.ActionMap(residual=residual, action_bound=bound, ref_gait=gait_name) for _ in "ab"]
                    maps[0].fast = True
                    for ep, cmd in enumerate(([0.0, 0, 0], [0.004, 0, 0], [E.io.V_REF, 0, 0.3 * E.io.W_REF],
                                              [0.0, 0, E.io.W_REF], [-0.5 * E.io.V_REF, 0, 0])):
                        for m in maps:
                            m.reset()
                        for k in range(60):
                            a, t = rng.normal(0.0, 0.7, n), round(k * 0.02, 6)
                            q0, q1 = (m(a, t, np.array(cmd)) for m in maps)
                            assert np.array_equal(q0, q1) and np.array_equal(maps[0].ref, maps[1].ref)
                            assert maps[0].ref_roll == maps[1].ref_roll
    finally:
        E.io.set_gait("quasi")

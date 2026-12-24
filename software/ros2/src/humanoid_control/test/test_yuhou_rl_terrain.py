"""Terrain (yuhou_rl_terrain, --terrain): the heightfield, its curriculum, the env hooks and the ramp eval."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
mujoco = pytest.importorskip("mujoco")
import yuhou_policy_io as io  # noqa: E402
import yuhou_rl_env as E  # noqa: E402
import yuhou_rl_terrain as T  # noqa: E402
from yuhou_rl_config import TERRAIN as C  # noqa: E402

PAD = C["pad_m"]


def ray_down(model, data, x, y):
    data.qpos[:3] = [9.0, 9.0, 5.0]      # the robot out of the way
    mujoco.mj_forward(model, data)
    return 1.0 - mujoco.mj_ray(model, data, np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1,
                               np.zeros(1, np.int32))


def test_heights_ramp_cross_and_bumps():
    """Flat pad at 0; a ramp at the slope, a plateau, back down; a cross slope fading in; bumps 0..bump off the pad."""
    k = np.tan(np.radians(8.0))
    m = T.build_model()
    t = T.Terrain(m)
    t.set("ramp", 8.0, 1.0)
    assert t.height(0.1, -0.2) == 0.0
    for x in (0.6, 0.9):                                          # on the ramp, every heading
        assert t.height(x, 0.0) == pytest.approx(k * (x - PAD), abs=1e-9)
        assert t.height(0.0, -x) == pytest.approx(k * (x - PAD), abs=1e-9)
    top = k * C["ramp_m"]
    assert t.height(PAD + C["ramp_m"] + 0.2, 0.0) == pytest.approx(top)
    assert t.height(PAD + 2 * C["ramp_m"] + C["top_m"] + 0.2, 0.0) == pytest.approx(0.0, abs=1e-9)
    d = mujoco.MjData(m)
    assert ray_down(m, d, 0.9, 0.0) == pytest.approx(t.height(0.9, 0.0), abs=1e-4)   # the heightfield is what we set
    t.set("ramp", 8.0, -1.0, top=10.0)                            # the eval's ramp down: no way back
    assert t.height(3.0, 0.0) == pytest.approx(-top)
    t.set("cross", 5.0, 1.0)
    assert t.height(0.0, 1.0) == 0.0 and t.height(1.5, 0.2) == pytest.approx(np.tan(np.radians(5.0)) * 0.2)
    assert ray_down(m, d, 1.5, 0.2) == pytest.approx(t.height(1.5, 0.2), abs=1e-4)
    rng = np.random.RandomState(0)
    h = T.heights("rough", bump=0.008, rng=rng)
    x = np.linspace(-C["size_m"] / 2, C["size_m"] / 2, len(h))
    X, Y = np.meshgrid(x, x)
    pad = np.maximum(np.abs(X), np.abs(Y)) <= PAD
    assert np.all(h[pad] == 0.0) and 0.0 <= h.min() and 0.006 < h.max() <= 0.008 < 0.015   # under the swing lift


def test_curriculum_follows_success_and_the_dr_level():
    """Level +step after an episode survived, -step after a fall, in [0, 1]; difficulty = level x dr level."""
    env = E.YuHouEnv(use_perception=True, use_residual=True, terrain=True, domain_rand=True)
    t = env.terrain
    C_rand = dict(C)
    try:
        C["random_level"] = 0.0
        env.reset()
        assert t.level == 0.0                                      # step_count 0: no episode yet
        env.step_count, env.episode_limit = 500, 500
        env.reset()
        assert t.level == pytest.approx(C["level_step"])
        env.step_count = 37
        env.reset()
        env.step_count = 12
        env.reset()
        assert t.level == 0.0
        t.level, env.dr_level, env.step_count = 1.0, 0.0, 0
        C["kinds"] = {"flat": 0.0, "rough": 0.0, "ramp": 1.0, "cross": 0.0}
        for _ in range(5):                                         # dr level 0: the easiest ramp only
            env.reset()
            top = np.tan(np.radians(3.0)) * C["ramp_m"]
            assert t.kind == "ramp" and np.abs(t.h).max() == pytest.approx(top, abs=C["bump_m"][0])
            assert np.allclose(env.model.opt.gravity, env.orig_gravity)   # no tilted gravity on a ramp
    finally:
        C.clear()
        C.update(C_rand)


def test_heights_are_floor_relative_on_terrain():
    """Standing on a plateau below 0, the robot is not fallen: termination and the critic read the floor's height."""
    env = E.YuHouEnv(use_perception=True, use_residual=True, terrain=True, privileged=True)
    env.reset(command=np.zeros(3))
    env.terrain.set("ramp", 8.0, -1.0, top=10.0)
    z = env.terrain.height(3.0, 0.0)
    env.data.qpos[env.qa] = 3.0
    env.data.qpos[env.qa + 2] += z
    mujoco.mj_forward(env.model, env.data)
    obs, _, term, _, _ = env.step(np.zeros(env.act_dim))
    assert z < -0.1 and not term
    assert obs[env.obs_dim + 3] == pytest.approx(env.nominal_height, abs=0.03)    # base height above the floor


def test_terrain_off_is_today():
    """Without --terrain: the plane floor, no terrain, ground 0, and the same episode as an env built without it."""
    runs = []
    for kw in ({}, {"terrain": False}):
        np.random.seed(3)
        env = E.YuHouEnv(use_perception=True, use_residual=True, domain_rand=True, privileged=True,
                         reward_set="minimal", **kw)
        assert env.terrain is None and env.ground([1.0, 2.0, 0.0]) == 0.0
        assert env.model.geom_type[env.floor_geom_id] == mujoco.mjtGeom.mjGEOM_PLANE and env.model.nhfield == 0
        out = [env.reset()]
        for _ in range(20):
            o, r, *_ = env.step(np.full(env.act_dim, 0.1))
            out += [o, [r]]
        runs.append(np.concatenate(out))
    assert np.array_equal(*runs)
    with pytest.raises(ValueError):
        E.YuHouScene(2, terrain=True)


def test_ramp_eval_scenarios(tmp_path):
    """eval_yuhou_policy --ramps: up / down at 5 and 8 deg and across, % without a fall, apart from the composite."""
    pytest.importorskip("onnxruntime")
    import eval_yuhou_policy as ev
    from test_yuhou_policy_io import tiny_policy
    path = tiny_policy(tmp_path / "p.onnx", 64, 32, io.policy_meta(residual=True, straight_line=False,
                                                                   perception=True))
    r = ev.evaluate(path, episodes=1, steps=60, scenario_episodes=1, with_ramps=True)
    assert set(r["ramps"]) == {"up_5", "down_5", "up_8", "down_8", "cross_5", "cross_8"}
    assert all(v in (0.0, 100.0) for v in r["ramps"].values())
    assert tuple(r["scores"]) == ev.CRITERIA
    env = E.YuHouEnv(use_perception=True, use_residual=True, terrain=True)
    env.reset()
    ev._ramp(*ev.RAMPS["up_8"])(env, 0)
    assert env.terrain.height(2.5, 0.0) == pytest.approx(np.tan(np.radians(8.0)) * C["ramp_m"])   # up, then a top

"""Unit tests for YuHou Reinforcement Learning environment and ONNX policy inference.

Runs with:
    python3 -m pytest src/humanoid_control/test/test_yuhou_rl.py
"""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / ".git").exists() and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(HERE.parent / "scripts"))

try:
    import yuhou_rl_env as env_mod
except ImportError:
    env_mod = None

try:
    import model_registry as reg_mod
except ImportError:
    reg_mod = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    from yuhou_rl_node import quat_to_rot_matrix
except ImportError:
    quat_to_rot_matrix = None

try:
    from train_yuhou_ppo import (
        DeepResidualActorCritic,
        PerceptiveTitanTransformerActorCritic,
        TitanTransformerActorCritic,
    )
except ImportError:
    try:
        from train_yuhou_ppo import (
            DeepResidualActorCritic,
            PerceptiveTitanTransformerActorCritic,
            TitanTransformerActorCritic,
        )
    except ImportError:
        DeepResidualActorCritic = None
        PerceptiveTitanTransformerActorCritic = None
        TitanTransformerActorCritic = None


@pytest.fixture(scope="module")
def check_prerequisites():
    if env_mod is None:
        pytest.skip("yuhou_rl_env or dependencies not installed")


def test_quat_to_rot_matrix():
    if quat_to_rot_matrix is None:
        pytest.skip("yuhou_rl_node not importable")
    # Identity quaternion [0, 0, 0, 1]
    r = quat_to_rot_matrix(0.0, 0.0, 0.0, 1.0)
    assert np.allclose(r, np.eye(3))


def test_single_env(check_prerequisites):
    env = env_mod.YuHouEnv(decimation=2, max_episode_steps=50)
    obs = env.reset(command=[0.2, 0.0, 0.0])

    assert obs.shape == (45,)
    assert obs.dtype == np.float32

    # Step with zero actions
    action = np.zeros(12)
    next_obs, rew, term, trunc, info = env.step(action)

    assert next_obs.shape == (45,)
    assert isinstance(rew, (float, np.floating))
    assert isinstance(term, (bool, np.bool_))
    assert isinstance(trunc, (bool, np.bool_))
    assert "base_z" in info


def test_vector_env(check_prerequisites):
    num_envs = 2
    vec = env_mod.VectorYuHouEnv(num_envs=num_envs, decimation=2, max_episode_steps=50)
    obs = vec.reset()

    assert obs.shape == (num_envs, 45)
    actions = np.zeros((num_envs, 12))
    obs, rews, terms, truncs, infos = vec.step(actions)

    assert obs.shape == (num_envs, 45)
    assert len(rews) == num_envs
    assert len(terms) == num_envs
    assert len(truncs) == num_envs
    vec.close()


def test_onnx_inference(check_prerequisites):
    if ort is None:
        pytest.skip("onnxruntime not installed")
    onnx_path = REPO / "src/humanoid_control/models/yuhou_policy.onnx"
    if not onnx_path.exists():
        pytest.skip("yuhou_policy.onnx not yet generated")

    sess = ort.InferenceSession(str(onnx_path))
    input_name = sess.get_inputs()[0].name
    obs_dim = sess.get_inputs()[0].shape[-1]
    dummy_obs = np.zeros((1, obs_dim), dtype=np.float32)

    outputs = sess.run(None, {input_name: dummy_obs})
    assert len(outputs) == 1
    assert outputs[0].shape in ((1, 12), (1, 32))


def test_env_perturbation(check_prerequisites):
    env = env_mod.YuHouEnv(decimation=2, max_episode_steps=50, domain_rand=True)
    env.reset()

    # Test friction adjustment
    env.set_friction(0.2)
    assert env.model.geom_friction[env.floor_geom_id, 0] == pytest.approx(0.2)

    # Test perturbation
    env.apply_perturbation([10.0, 0.0, 0.0], duration_steps=3)
    assert env.perturb_steps_left == 3
    env.step(np.zeros(12))
    assert env.perturb_steps_left == 2


def test_deep_res_network():
    if DeepResidualActorCritic is None:
        pytest.skip("train_yuhou_ppo not importable")

    net = DeepResidualActorCritic(obs_dim=45, act_dim=12, hidden_dim=512, num_blocks=4)
    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    actor_params = sum(p.numel() for p in net.actor_mean.parameters() if p.requires_grad)

    assert total_params > 4_000_000
    assert actor_params > 2_000_000


def test_model_registry_functions():
    if reg_mod is None:
        pytest.skip("model_registry not importable")

    reg = reg_mod.load_registry()
    assert isinstance(reg, dict)
    assert "models" in reg


def test_perceptive_env_64dim(check_prerequisites):
    env = env_mod.YuHouEnv(decimation=2, max_episode_steps=50, use_perception=True)
    obs = env.reset(command=[0.2, 0.0, 0.0])

    assert env.obs_dim == 64
    assert env.act_dim == 32
    assert obs.shape == (64,)
    assert obs.dtype == np.float32

    # Step with zero actions
    action = np.zeros(32)
    next_obs, rew, term, trunc, info = env.step(action)

    assert next_obs.shape == (64,)
    assert isinstance(rew, (float, np.floating))


def test_perceptive_titan_transformer_network():
    if PerceptiveTitanTransformerActorCritic is None:
        pytest.skip("train_yuhou_ppo not importable")

    net = PerceptiveTitanTransformerActorCritic(
        obs_dim=60, act_dim=12, prop_dim=51, hidden_dim=256, num_blocks=3, num_layers=2, num_heads=4
    )
    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert total_params > 1_000_000


def test_perceptive_titan_transformer_64in_32out():
    if PerceptiveTitanTransformerActorCritic is None:
        pytest.skip("train_yuhou_ppo not importable")
    import torch

    net = PerceptiveTitanTransformerActorCritic(
        obs_dim=64, act_dim=32, prop_dim=51, hidden_dim=256, num_blocks=3, num_layers=2, num_heads=4
    )
    obs = torch.zeros((2, 64), dtype=torch.float32)
    act = net(obs)
    assert act.shape == (2, 32)
    action, log_prob, entropy, value = net.get_action_and_value(obs)
    assert action.shape == (2, 32)
    assert log_prob.shape == (2,)
    assert value.shape == (2,)


def test_titan_transformer_64in_32out():
    if TitanTransformerActorCritic is None:
        pytest.skip("train_yuhou_ppo not importable")
    import torch

    net = TitanTransformerActorCritic(
        obs_dim=64, act_dim=32, hidden_dim=256, num_blocks=2, num_layers=2, num_heads=4
    )
    obs = torch.zeros((2, 64), dtype=torch.float32)
    act = net(obs)
    assert act.shape == (2, 32)
    action, log_prob, entropy, value = net.get_action_and_value(obs)
    assert action.shape == (2, 32)
    assert log_prob.shape == (2,)
    assert value.shape == (2,)


def test_scene_robot_matches_single_env(check_prerequisites):
    """A robot alone in a YuHouScene runs the same episode as a YuHouEnv, bit for bit."""
    kw = dict(use_residual=True, use_perception=True, straight_line=True)
    single, scene = env_mod.YuHouEnv(**kw), env_mod.YuHouScene(1, **kw)
    scene.reset()
    np.random.seed(0)
    o1 = single.reset(command=[env_mod.io.V_REF, 0.0, 0.0])
    np.random.seed(0)
    o2 = scene.envs[0].reset(command=[env_mod.io.V_REF, 0.0, 0.0])
    assert np.array_equal(o1, o2)
    rng = np.random.default_rng(1)
    for _ in range(50):
        a = rng.normal(0.0, 0.1, 32)
        r1, r2 = single.step(a), scene.step([a])[0]
        assert np.array_equal(r1[0], r2[0]) and r1[1] == r2[1]


def test_scene_robots_are_independent(check_prerequisites):
    """Four robots in one scene: resetting one leaves the others where they are."""
    scene = env_mod.YuHouScene(4, use_residual=True, use_perception=True, straight_line=True)
    scene.reset()
    for _ in range(25):
        scene.step([np.zeros(32)] * 4)
    others = [scene.data.qpos[e.qa:e.qa + 7].copy() for e in scene.envs[1:]]
    scene.envs[0].reset()
    assert all(np.array_equal(q, scene.data.qpos[e.qa:e.qa + 7]) for q, e in zip(others, scene.envs[1:]))
    assert scene.envs[0].step_count == 0 and scene.envs[1].step_count == 25


def test_subproc_env_reports_time_limit_obs(check_prerequisites):
    """Robots cut by the time limit come back with their last observation (to bootstrap), fallen ones do not."""
    vec = env_mod.SubprocVectorYuHouEnv(num_envs=2, num_workers=2, max_episode_steps=3, use_residual=True,
                                        use_perception=True, straight_line=True)
    try:
        vec.reset()
        cut = set()
        for _ in range(6):          # the first episodes are staggered (1..3 steps), the next ones last all 3
            obs, _, term, trunc, info = vec.step(np.zeros((2, vec.act_dim)))
            assert not term.any() and len(info["episodes"]) == int(trunc.sum())
            assert sorted(info["final_obs"]) == list(np.flatnonzero(trunc))
            for i in info["final_obs"]:
                assert not np.array_equal(info["final_obs"][i], obs[i])  # obs is already the next episode's start
            cut |= set(np.flatnonzero(trunc))
        assert cut == {0, 1}
    finally:
        vec.close()


def test_ppo_update_stale_matches_fresh_batch():
    """--gpu-learner's decoupled PPO is plain PPO when the batch comes from the current weights."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import MLPActorCritic, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse
    import copy

    args = argparse.Namespace(ppo_epochs=2, minibatch_size=32, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
                              max_grad_norm=0.5)
    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=64, act_dim=12)
    obs = torch.randn(128, 64)
    with torch.no_grad():
        act, logp, _, _ = net.get_action_and_value(obs)
    batch = (obs, act, logp, torch.randn(128), torch.randn(128))
    results = []
    for stale in (False, True):
        n = copy.deepcopy(net)
        torch.manual_seed(1)
        clip = ppo_update(n, torch.optim.Adam(n.parameters(), lr=1e-3), None, batch, args, stale=stale)
        results.append((clip, torch.nn.utils.parameters_to_vector(n.parameters())))
    assert len(results[0][0]) == 2 * 128 // 32
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5)
    if torch.backends.mps.is_available():     # the --gpu-learner path: the same update on the Metal GPU
        n = copy.deepcopy(net).to("mps")
        ppo_update(n, torch.optim.Adam(n.parameters(), lr=1e-3), None, tuple(t.to("mps") for t in batch), args,
                   stale=True)
        assert next(n.parameters()).device.type == "mps"


def test_ppo_update_adaptive_kl_schedule():
    """--desired-kl: after each update the lr falls by 1.5 if its mean KL is over 2 x the target and rises by 1.5 if
    under half of it, within [1e-5, 1e-2]; the update's mean KL and value loss are left on the policy."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import MLPActorCritic, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse
    import copy

    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=64, act_dim=12)
    obs = torch.randn(128, 64)
    with torch.no_grad():
        act, logp, _, _ = net.get_action_and_value(obs)
    batch = (obs, act, logp, torch.randn(128), torch.randn(128))
    lrs = []
    for lr, kl in ((1e-2, 1e-6), (1e-6, 1.0), (1e-2, 1e3), (1e-5, 1e-6)):   # far over, far under; the clamps
        n = copy.deepcopy(net)
        args = argparse.Namespace(ppo_epochs=2, minibatch_size=32, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
                                  max_grad_norm=0.5, desired_kl=kl)
        opt = torch.optim.Adam(n.parameters(), lr=lr)
        ppo_update(n, opt, None, batch, args)
        lrs.append(opt.param_groups[0]["lr"])
        assert n.approx_kl >= 0.0 and np.isfinite(n.v_loss)
    assert lrs == pytest.approx([1e-2 / 1.5, 1e-6 * 1.5, 1e-2, 1e-5])


def test_ppo_update_lcp_flattens_the_actor():
    """--lcp: the gradient penalty (Chen et al. 2024) lowers the actor mean's slope d mu / d obs against plain PPO on
    the same batch and seed, and logs the penalty; --lcp 0 leaves the update bit-identical and logs nothing."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import MLPActorCritic, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse
    import copy

    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=64, act_dim=12)
    with torch.no_grad():
        net.actor_mean[-2].weight.mul_(100.0)     # a steep actor, as after training
    obs = torch.randn(256, 64)
    with torch.no_grad():
        act, logp, _, _ = net.get_action_and_value(obs)
    batch = (obs, act, logp, torch.randn(256), torch.randn(256))
    slope = lambda n: torch.autograd.functional.jacobian(lambda o: n(o).sum(0), obs).pow(2).sum().item()  # noqa: E731
    nets = []
    for lcp in (None, 0.0, 0.1):
        n = copy.deepcopy(net)
        args = argparse.Namespace(ppo_epochs=4, minibatch_size=64, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
                                  max_grad_norm=0.5, **({} if lcp is None else {"lcp": lcp}))
        torch.manual_seed(1)
        ppo_update(n, torch.optim.Adam(n.parameters(), lr=1e-3), None, batch, args)
        nets.append(n)
    vec = torch.nn.utils.parameters_to_vector
    assert torch.equal(vec(nets[0].parameters()), vec(nets[1].parameters())) and not hasattr(nets[1], "gp_loss")
    assert nets[2].gp_loss > 0.0 and slope(nets[2]) < 0.8 * slope(nets[1])


def test_ppo_update_max_std_caps_the_creep():
    """--max-std: a large entropy bonus drives every log_std up; the ceiling holds each std at max_std, a std under it
    still moves, and --max-std 0 (or no attribute: an old Namespace) leaves the update bit-identical."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import MLPActorCritic, clamp_std, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse
    import copy

    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=64, act_dim=12)
    with torch.no_grad():
        net.log_std.fill_(np.log(0.1))
        net.log_std[0] = np.log(0.02)       # one std far under the ceiling
    obs = torch.randn(256, 64)
    with torch.no_grad():
        act, logp, _, _ = net.get_action_and_value(obs)
    batch = (obs, act, logp, torch.randn(256), torch.randn(256))
    nets = []
    for max_std in (None, 0.0, 0.1):
        n = copy.deepcopy(net)
        args = argparse.Namespace(ppo_epochs=4, minibatch_size=64, clip_coef=0.2, ent_coef=1.0, vf_coef=0.5,
                                  max_grad_norm=0.5, **({} if max_std is None else {"max_std": max_std}))
        torch.manual_seed(1)
        ppo_update(n, torch.optim.Adam(n.parameters(), lr=1e-2), None, batch, args)
        nets.append(n)
    vec = torch.nn.utils.parameters_to_vector
    assert torch.equal(vec(nets[0].parameters()), vec(nets[1].parameters()))
    free, capped = nets[1].log_std.exp(), nets[2].log_std.exp()
    assert (free[1:] > 0.11).all() and capped.max().item() == pytest.approx(0.1, rel=1e-6)
    assert 0.02 < capped[0].item() < 0.1
    clamp_std(nets[1], 0.1)                 # a resumed checkpoint over the ceiling is cut to it
    assert nets[1].log_std.exp().max().item() == pytest.approx(0.1, rel=1e-6)


def test_ppo_update_caps_smooths_the_actor_in_time():
    """--caps: CAPS temporal smoothness (Mysore et al. 2021) lowers the actor mean's second difference along each
    env's rollout (flat index t * envs + env) against plain PPO on the same batch and seed, skips samples whose two
    previous steps are another episode's, and logs the loss; no mask (or --caps 0) leaves the update bit-identical."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import MLPActorCritic, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse
    import copy

    torch.manual_seed(0)
    T, N = 16, 16
    net = MLPActorCritic(obs_dim=64, act_dim=12)
    with torch.no_grad():
        net.actor_mean[-2].weight.mul_(30.0)      # a steep actor: white observations give a jerky mean
    obs = torch.randn(T * N, 64)
    with torch.no_grad():
        act, logp, _, _ = net.get_action_and_value(obs)
    batch = (obs, act, logp, torch.randn(T * N), torch.randn(T * N))
    done = torch.zeros(T, N, dtype=torch.bool)
    done[5, :4] = True                            # episodes end: steps 6 and 7 of those envs have no history
    live = ~done
    ok = (torch.arange(T) >= 2)[:, None] & live.roll(1, 0) & live.roll(2, 0)
    assert not ok[:2].any() and not ok[6:8, :4].any() and ok[6:8, 4:].all() and ok[8:].all()

    def d2(n):
        with torch.no_grad():
            mu = n(obs).view(T, N, -1)
        return ((mu[2:] - 2 * mu[1:-1] + mu[:-2]) ** 2).sum(-1)[ok[2:]].mean().item()

    nets = []
    for coef, caps in ((0.0, None), (10.0, None), (10.0, (ok.flatten(), N))):
        n = copy.deepcopy(net)
        args = argparse.Namespace(ppo_epochs=4, minibatch_size=64, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
                                  max_grad_norm=0.5, caps=coef)
        torch.manual_seed(1)
        ppo_update(n, torch.optim.Adam(n.parameters(), lr=1e-3), None, batch, args, caps=caps)
        nets.append(n)
    vec = torch.nn.utils.parameters_to_vector
    assert torch.equal(vec(nets[0].parameters()), vec(nets[1].parameters())) and not hasattr(nets[1], "caps_loss")
    assert nets[2].caps_loss > 0.0 and d2(nets[2]) < 0.8 * d2(nets[0])


def test_ppo_update_distills_toward_the_teacher():
    """A sixth batch entry, the teacher's actions, pulls the actor mean toward them (--teacher-onnx)."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import MLPActorCritic, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse

    args = argparse.Namespace(ppo_epochs=20, minibatch_size=64, clip_coef=0.2, ent_coef=0.0, vf_coef=0.0,
                              max_grad_norm=1.0, distill_coef=1.0)
    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=64, act_dim=32)
    obs, teach = torch.randn(256, 64), torch.full((256, 32), 0.5)
    with torch.no_grad():
        act, logp, _, _ = net.get_action_and_value(obs)
    err = lambda: ((net.actor_mean(obs) - teach) ** 2).mean().item()      # noqa: E731
    before = err()
    ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), None,
               (obs, act, logp, torch.zeros(256), torch.zeros(256), teach), args)
    assert err() < 0.2 * before


def test_ppo_update_mirror_loss_makes_the_actor_symmetric():
    """--symmetry: the mirror loss pulls the mean on mirrored observations to the mirrored mean, where plain PPO makes
    it drift; the batch holds only drawn samples, so the clip fraction is plain PPO's (s13's batch of mirrored actions
    clipped 0.97, then went NaN)."""
    torch = pytest.importorskip("torch")
    try:
        from train_yuhou_ppo import Mirror, MLPActorCritic, ppo_update
    except ImportError:
        pytest.skip("train_yuhou_ppo not importable")
    import argparse

    m, obs = Mirror(64, 0, 32, "cpu"), torch.randn(256, 64)
    ok = torch.arange(256) % 4 > 0          # a residual walk has no mirror before it is periodic
    out = {}
    for coef in (0.0, 30.0):
        args = argparse.Namespace(ppo_epochs=10, minibatch_size=64, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
                                  max_grad_norm=1.0, symmetry_coef=coef)
        torch.manual_seed(0)
        net = MLPActorCritic(obs_dim=64, act_dim=32)
        with torch.no_grad():
            net.actor_mean[-2].weight.mul_(30.0)    # a trained actor, not one that outputs ~0 everywhere
            act, logp, _, _ = net.get_action_and_value(obs)
        err = lambda: ((net.actor_mean(m.obs(obs[ok])) - m.act(net.actor_mean(obs[ok]))) ** 2).mean().item()  # noqa
        before = err()
        clip = ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), None,
                          (obs, act, logp, torch.randn(256), torch.randn(256)), args, sym=(m.obs(obs), ok, m.act))
        out[coef] = err(), np.mean(clip), net.sym_loss
    assert out[30.0][0] < 0.5 * before < out[0.0][0] and np.isfinite(out[30.0][2])
    assert abs(out[30.0][1] - out[0.0][1]) < 0.05


def test_privileged_critic_tail_reaches_the_critic_only(check_prerequisites, tmp_path):
    """--privileged-critic: the env appends PRIV_DIM sim-only values; the actor and the exported ONNX ignore them."""
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from train_yuhou_ppo import MLPActorCritic, ObsNorm, export_policy_onnx
    env = env_mod.YuHouEnv(use_perception=True, privileged=True)
    obs = env.reset()
    assert obs.shape == (64 + env_mod.PRIV_DIM,) and env.priv_dim == env_mod.PRIV_DIM
    assert abs(obs[64 + 3] - env.data.xpos[env.base_id][2]) < 1e-6        # base height, after the velocity
    net = MLPActorCritic(obs_dim=64, act_dim=32, priv_dim=env_mod.PRIV_DIM)
    x = torch.tensor(np.stack([obs, obs]))
    x[1, 64:] += 1.0
    assert torch.equal(net(x)[0], net(x)[1]) and net.get_value(x)[0] != net.get_value(x)[1]
    norm = ObsNorm(64 + env_mod.PRIV_DIM)
    export_policy_onnx(net, tmp_path / "p.onnx", norm)
    sess = ort.InferenceSession(str(tmp_path / "p.onnx"))
    assert sess.get_inputs()[0].shape[-1] == 64
    out = sess.run(None, {"obs": obs[None, :64]})[0]
    assert np.allclose(out, net(norm(x[:1])).detach().numpy(), atol=1e-5)


def test_step_async_answers_as_step(check_prerequisites):
    """step_async + ready(): each worker's answer, bit for bit the rows step() returns from an identical env."""
    kw = dict(num_envs=4, num_workers=2, max_episode_steps=3, use_residual=True, use_perception=True)
    sync, part = env_mod.SubprocVectorYuHouEnv(**kw), env_mod.SubprocVectorYuHouEnv(**kw)
    try:
        assert np.array_equal(sync.reset(), part.reset())
        for k in range(4):
            a = np.full((4, sync.act_dim), 0.05 * k)
            ref = sync.step(a)
            for w, idx in enumerate(part.split):
                part.step_async(w, a[idx])
            got = {}
            while len(got) < 2:
                got.update(part.ready())
            for w, idx in enumerate(part.split):
                assert all(np.array_equal(x[idx], y) for x, y in zip(ref[:4], got[w][:4]))
                assert {i: o.tobytes() for i, o in got[w][4]["final_obs"].items()} == \
                    {i: o.tobytes() for i, o in ref[4]["final_obs"].items() if i in idx}
            # float64 returns: two identical envs already differ in the last bit (alignment-dependent SIMD sums)
            eps = np.array([e for w in range(2) for e in got[w][4]["episodes"]], float).reshape(-1, 4)
            assert np.allclose(eps, np.array(ref[4]["episodes"], float).reshape(-1, 4), rtol=1e-12)
    finally:
        sync.close()
        part.close()


def test_async_rollout_is_lockstep_with_a_held_normalizer():
    """collect_async (--async-rollout): whatever order the workers answer in, the same rollout bit for bit, and the
    lockstep rollout's with the normalizer held for the rollout and the noise drawn at its start; the normalizer then
    takes the same per-step batches (time-limit bootstrap, episode time and dones included)."""
    torch = pytest.importorskip("torch")
    import train_yuhou_ppo as tr
    N, D, A, L, split = 7, 6, 2, 5, np.array_split(np.arange(7), 3)

    def env_step(i, t, o, a):         # robot i at step t: next obs, reward, fell, time limit
        return np.roll(o, 1) + 0.1 * a.sum(), float(a.sum()), i == 0 and t == 2, (t + i) % 3 == 2

    class Fake:
        def __init__(self, seed):
            self.split, self.rng, self.sent, self.t = split, np.random.default_rng(seed), {}, [0, 0, 0]
            self.obs = np.linspace(-1.0, 1.0, N * D, dtype=np.float32).reshape(N, D)

        def step_async(self, w, a):
            self.sent[w] = a

        def ready(self):            # a random few of the workers that were sent actions, in a random order
            ws = list(self.rng.permutation(list(self.sent)))[:self.rng.integers(1, len(self.sent) + 1)]
            out = []
            for w in ws:
                a, t = self.sent.pop(w), self.t[w]
                res = [env_step(i, t, self.obs[i], a[k]) for k, i in enumerate(split[w])]
                o = np.stack([r[0] for r in res]).astype(np.float32)
                te, tr_ = np.array([r[2] for r in res]), np.array([r[3] for r in res])
                fin = {int(i): o[k] + 1.0 for k, i in enumerate(split[w]) if tr_[k] and not te[k]}
                eps = [(w, t, k) for k in range(len(o)) if te[k] or tr_[k]]
                o[te | tr_] = 0.0                                       # reset
                self.obs[split[w]], self.t[w] = o, t + 1
                out.append((w, (o, np.array([r[1] for r in res], np.float32), te, tr_,
                                {"episodes": eps, "final_obs": fin})))
            return out
    torch.manual_seed(0)
    actor = tr.MLPActorCritic(D, A, (8,)).eval()
    raw0, ep0 = torch.from_numpy(Fake(0).obs.copy()), torch.full((N,), 0.1)

    def run(seed):
        norm = tr.ObsNorm(D)
        norm.update(raw0 * 2.0)
        bufs = [torch.zeros(L, N, D), torch.zeros(L, N, A)] + [torch.zeros(L, N) for _ in range(6)]
        bufs[4] = bufs[4].bool()
        bufs[6] = torch.zeros(L, N, D)
        torch.manual_seed(1)
        out = tr.collect_async(Fake(seed), actor, norm, norm.update, raw0.clone(), ep0.clone(), bufs, 0.9, 0.02)
        return bufs + [out[1], out[2], norm.mean, norm.var], out[0]
    a, eps = run(0)
    for seed in (1, 2, 3):
        b, eps_b = run(seed)
        assert eps_b == eps and all(torch.equal(x, y) for x, y in zip(a, b))
    norm = tr.ObsNorm(D)                                    # the lockstep loop, normalizer held, noise drawn first
    norm.update(raw0 * 2.0)
    torch.manual_seed(1)
    noise, raw, ep_t, env, nxt = torch.randn(L, N, A), raw0.clone(), ep0.clone(), Fake(0), []
    with torch.no_grad():
        for t in range(L):
            x = norm(raw)
            act = actor(x) + actor.log_std.exp() * noise[t]
            assert torch.allclose(x, a[0][t]) and torch.allclose(act, a[1][t]) and torch.allclose(ep_t, a[7][t])
            res = [env_step(i, t, env.obs[i], act[i].numpy()) for i in range(N)]
            r = torch.tensor([q[1] for q in res])
            for i, q in enumerate(res):
                if q[3] and not q[2]:
                    r[i] += 0.9 * actor.get_value(norm(torch.from_numpy(q[0].astype(np.float32) + 1.0))[None])[0]
            done = torch.tensor([q[2] or q[3] for q in res])
            assert torch.allclose(r, a[3][t]) and torch.equal(done, a[4][t])
            env.obs = np.stack([np.zeros(D) if q[2] or q[3] else q[0] for q in res]).astype(np.float32)
            raw, ep_t = torch.from_numpy(env.obs.copy()), torch.where(done, 0.0, ep_t + 0.02)
            nxt.append(raw)
    for x in nxt:
        norm.update(x)
    assert torch.equal(raw, a[8]) and torch.allclose(ep_t, a[9]) and torch.equal(norm.mean, a[10])


def test_first_episodes_are_staggered(check_prerequisites):
    """After a reset the robots do not all hit the time limit in the same step (it skewed the DR curriculum)."""
    vec = env_mod.SubprocVectorYuHouEnv(num_envs=16, num_workers=2, max_episode_steps=50, use_residual=True,
                                        use_perception=True, straight_line=True)
    try:
        vec.reset()
        ends = []
        for t in range(50):
            _, _, term, trunc, _ = vec.step(np.zeros((16, vec.act_dim)))
            ends += [t] * int(trunc.sum())
        assert len(set(ends)) > 4
    finally:
        vec.close()


def test_posture_and_foot_slip_terms(check_prerequisites):
    """Posture: 1 on the reference, std by regime (stand 0.05 rad); slip: speed of the loaded feet in V_REF."""
    import yuhou_policy_io as io
    env = env_mod.YuHouEnv(use_perception=True, use_residual=True)
    env.reset(command=np.zeros(3))
    env.data.qpos[env.all_joint_qadr] = env.action_map.ref
    assert env._posture() > 0.999
    knee = env.all_joint_qadr[env_mod.gait.JOINTS.index("l_knee")]
    env.data.qpos[knee] += 0.1                                      # 2 std off on 1 of 20 joints, standing
    assert env._posture() == pytest.approx(np.exp(-4.0 / 20), abs=1e-6)
    env.command = np.array([io.V_REF, 0.0, 0.0])                    # walking: the knee std is 0.10
    assert env._posture() == pytest.approx(np.exp(-1.0 / 20), abs=1e-6)

    env.reset(command=np.zeros(3))
    for _ in range(10):                                             # settle onto both feet
        env.step(np.zeros(env.act_dim))
    env.feet = [(env.data.xpos[s][:2] - [0.001, 0.0], True) for s in env.sole_ids]     # both feet slid 1 mm
    assert env._foot_slip() == pytest.approx(2 * 0.001 / env.control_dt / io.V_REF, rel=1e-6)
    assert env._foot_slip() == 0.0                                  # feet still: no slip


def test_sidestep_paid_as_forward_walking(check_prerequisites):
    """Under a sidestep command vy earns tracking + progress as vx does: walking it beats standing by about the
    vx terms' margin (the reference gait has no vy, so the policy must find it)."""
    import yuhou_policy_io as io
    from yuhou_rl_config import REWARD_TASK as T
    env = env_mod.YuHouEnv(use_perception=True, use_residual=True)
    cmd = 0.4 * io.V_REF

    def reward(vy):
        env.reset(command=np.array([0.0, cmd, 0.0]))
        env.data.qvel[env.va:env.va + 3] = env.data.xmat[env.base_id].reshape(3, 3) @ [0.0, vy, 0.0]
        env.v_avg = np.array([0.0, vy, 0.0])
        return env._compute_reward(np.zeros(env.act_dim))
    gain = T["lat_vel"] * (T["vel_track"] * (1.0 - np.exp(-0.16)) + T["vel_progress"])
    assert reward(cmd) - reward(0.0) == pytest.approx(gain, rel=0.02)


def test_imu_sees_the_slope(check_prerequisites):
    """A slope tilts the model's gravity: the IMU reading (observation and sensors) tilts with it."""
    env = env_mod.YuHouEnv(use_perception=True, use_residual=True)
    env.reset(command=np.zeros(3))
    flat = env._imu_gravity()
    env.model.opt.gravity[:] = [-9.81 * np.sin(0.15), 0.0, -9.81 * np.cos(0.15)]     # 8.6 deg about y
    assert np.degrees(np.arccos(np.clip(flat @ env._imu_gravity(), -1, 1))) == pytest.approx(8.6, abs=0.1)
    assert env.sensors()["gravity"] == pytest.approx(env._imu_gravity(), abs=0.1)


def test_pushes_every_5_to_6_s_and_feet_in_privileged(check_prerequisites):
    """R4: one push every push_interval_s (not a chance per step); the critic sees both sole heights."""
    env = env_mod.YuHouEnv(domain_rand=True, perturb_prob=0.06, use_perception=True, privileged=True)
    obs = env.reset()
    assert obs[64 + 10:64 + 12] == pytest.approx(env.data.xpos[env.sole_ids, 2], abs=1e-6)
    lo, hi = (round(s / env.control_dt) for s in env_mod.RANDOMIZE["push_interval_s"])
    assert lo <= env.push_at <= hi
    env.step_count = env.push_at - 1
    env._disturb()
    assert env.perturb_steps_left == 0                                 # not yet
    env.step_count += 1
    first = env.push_at
    env._disturb()
    assert np.linalg.norm(env.perturb_force) > 0 and lo <= env.push_at - first <= hi


def test_push_kick_adds_base_velocity_every_3_to_5_s(check_prerequisites):
    """--push-kick: at push_at the base's planar velocity jumps by at most push_kick per axis, no force is applied,
    and the next kick is kick_interval_s later; the default env keeps the force push."""
    env = env_mod.YuHouEnv(domain_rand=True, perturb_prob=0.06, use_perception=True, push_kick=0.4)
    env.reset()
    lo, hi = (round(s / env.control_dt) for s in env_mod.RANDOMIZE["kick_interval_s"])
    assert lo <= env.push_at <= hi
    env.step_count = first = env.push_at
    v0 = env.data.qvel[env.va:env.va + 6].copy()
    env._disturb()
    dv = env.data.qvel[env.va:env.va + 6] - v0
    assert 0 < np.abs(dv[:2]).max() <= 0.4 and not dv[2:].any() and env.perturb_steps_left == 0
    assert not env.data.xfrc_applied[env.base_id].any() and lo <= env.push_at - first <= hi
    obs, _, _, _, _ = env.step(np.zeros(env.act_dim))
    assert np.isfinite(obs).all()
    assert env_mod.YuHouEnv(domain_rand=True, perturb_prob=0.06).push_kick == 0.0


def test_push_scale_multiplies_the_push_force_only(check_prerequisites):
    """--push-scale: the same draws give push_scale times the force, the same duration and interval."""
    out = []
    for k in (1.0, 1.5):
        env = env_mod.YuHouEnv(domain_rand=True, perturb_prob=0.06, push_scale=k)
        np.random.seed(3)
        env.reset()
        env.step_count = env.push_at
        env._disturb()
        out.append((env.perturb_force.copy(), env.perturb_steps_left, env.push_at))
    assert out[1][0] == pytest.approx(1.5 * out[0][0]) and out[1][1:] == out[0][1:]


def test_hurdle_only_under_a_walking_command(check_prerequisites):
    """A hurdle clips a swing foot: at command 0 (both soles down) it never lifts the robot; walking, it does."""
    env = env_mod.YuHouEnv(obstacle_rand=True)
    env.reset()
    env.obstacle_active, env.step_count = True, 12
    for cmd, lifted in ((np.zeros(3), False), (np.array([0.5 * env_mod.io.V_REF, 0.0, 0.0]), True)):
        env.command = cmd
        z = env.data.qpos[env.qa + 2]
        env._disturb()
        assert (env.data.qpos[env.qa + 2] - z == pytest.approx(0.005)) == lifted


def test_command_curriculum_scales_every_speed(check_prerequisites):
    """R5: at command level 0 every sampled speed is scale_start times the level-1 one (same draws)."""
    k = env_mod.COMMAND["scale_start"]
    for seed in range(20):
        np.random.seed(seed)
        full = env_mod.sample_command(1.0)
        np.random.seed(seed)
        assert env_mod.sample_command(0.0) == pytest.approx(k * full, abs=1e-12)


def test_workers_take_the_command_level(check_prerequisites):
    """set_dr_level(dr, cmd) reaches the worker robots: at command level 0 no command exceeds scale_start x range."""
    import yuhou_policy_io as io
    vec = env_mod.SubprocVectorYuHouEnv(num_envs=16, num_workers=2, use_perception=True, use_residual=True)
    try:
        vec.set_dr_level(1.0, 0.0)
        cmd = vec.reset()[:, 47:50] / np.array([io.V_REF, io.V_REF, io.W_REF])
        k = env_mod.COMMAND["scale_start"]
        assert np.all(np.abs(cmd[:, 0]) <= 1.5 * k + 1e-9) and np.all(np.abs(cmd[:, 2]) <= 1.0 * k + 1e-9)
        assert np.any(cmd != 0.0)
    finally:
        vec.close()


def test_stand_with_zero_command_and_no_command_jumps(check_prerequisites):
    """F2: cmd 0 stands (the gait phase runs at amplitude 0, the feet stay down); stand -> walk -> stand ramps the
    reference over ~0.5 s with no joint command step over 2 deg (at 0.3 V_REF: at full stride the gait's own swing
    moves the knee up to 9 deg per 20 ms); stand_still pays nothing while walking."""
    import yuhou_policy_io as io
    env = env_mod.YuHouEnv(use_perception=True, use_residual=True)
    env.reset(command=np.zeros(3))
    soles0, prev, jump, lift = env.data.xpos[env.sole_ids, 2].copy(), env.targets.copy(), 0.0, {}
    for k in range(int(8.0 / env.control_dt)):                     # one 2.7 s step needs the 4 s of walking
        phase = "stand" if k * env.control_dt < 2.0 else "walk" if k * env.control_dt < 6.0 else "stop"
        env.command = np.array([0.3 * io.V_REF, 0.0, 0.0]) if phase == "walk" else np.zeros(3)
        env.step(np.zeros(env.act_dim))
        jump, prev = max(jump, float(np.max(np.abs(env.targets - prev)))), env.targets.copy()
        lift[phase] = max(lift.get(phase, 0.0), float(np.max(env.data.xpos[env.sole_ids, 2] - soles0)))
    assert jump < np.radians(2.0)
    assert lift["stand"] < 0.002 and lift["walk"] > 0.5 * env_mod.gait.LIFT
    assert env.action_map.amp == 0.0                                # 2 s after the stop: back to standing
    env.command = np.array([io.V_REF, 0.0, 0.0])
    assert env._stand_still() == 0.0


def test_action_scale_reaches_the_env_and_the_onnx_metadata(check_prerequisites):
    """R6 A/B: --action-scale sets the envs' ActionMap and is written into the ONNX, which eval and the node read."""
    import yuhou_policy_io as io
    vec = env_mod.VectorYuHouEnv(num_envs=1, action_scale=0.057)
    assert vec.envs[0].action_map.scale == 0.057
    assert io.policy_meta(True, False, True, 0.057)["action_scale"] == 0.057
    assert io.policy_meta(True, False, True)["action_scale"] == io.ACTION_SCALE


def test_every_sensor_channel_of_the_actor_is_noisy(check_prerequisites, monkeypatch):
    """docs/rl/obs_noise.md: 60 reads of one physics state differ on every sensor channel (noise model present; the
    FSR hysteresis hides single small changes) and agree on the channels that are exact on the robot too (commands,
    own actions, clock, reserved)."""
    import yuhou_mujoco as mm
    monkeypatch.setattr(mm, "tof_range", lambda *a, **k: 1.0)            # a target 1 m ahead: ToF in range
    np.random.seed(4)
    env = env_mod.YuHouEnv(use_perception=True, use_residual=True, realism=True)
    env.reset(command=np.zeros(3))
    for _ in range(25):
        env.step(np.zeros(env.act_dim))
    env.real.fsr_dead[:] = False
    reads = np.array([env._sensor_obs() for _ in range(60)])
    a, changed = reads[0], set(np.flatnonzero(np.ptp(reads, axis=0) > 1e-9))
    sensors = set(range(0, 31)) | {56, 59}          # 57: a threshold on the noisy ToF, flips only near it
    loaded = {52 + k for k in range(4) if a[52 + k] > 0}                 # an unloaded pad reads 0 twice
    assert sensors | loaded <= changed
    assert changed.isdisjoint(set(range(31, 52)) | {58} | set(range(60, 64)))


def test_minimal_reward_set(check_prerequisites):
    """--reward minimal: 13 weighted terms (+ FALL); tracking reads the base's mean velocity over the last gait cycle
    and pays nothing before one whole cycle (a lunge then is unpaid); the action rate sees the previous action, the
    smoothness the two before (a constant action costs 0), the slip the stance feet's speed. Full set by default."""
    import yuhou_policy_io as io
    from yuhou_rl_config import FALL, REWARD_MINIMAL as M
    assert env_mod.YuHouEnv().reward_set == "full"
    env = env_mod.YuHouEnv(use_perception=True, use_residual=True, reward_set="minimal")
    env.reset(command=np.array([io.V_REF, 0.0, 0.0]))
    a = np.full(env.act_dim, 0.1)
    env.step(np.zeros(env.act_dim))
    r = env.step(a)[1]
    assert len(env.reward_terms) <= 13 and r == pytest.approx(sum(M[k] * v for k, v in env.reward_terms.items()))
    w = env.data.qvel[env.va + 3:env.va + 6]                          # free-joint angular qvel is in the body frame
    assert M["ang_vel_xy"] < 0 and env.reward_terms["ang_vel_xy"] == pytest.approx(w[0] ** 2 + w[1] ** 2)
    u = np.abs(env.data.actuator_force[env.all_act_ids[:12]]) / io.STALL_NM[:12]       # torque over 0.8 of stall
    assert M["torque_limits"] < 0 and env.reward_terms["torque_limits"] == pytest.approx(np.maximum(u - 0.8, 0).sum())
    assert env.reward_terms["action_rate"] == pytest.approx(np.sum(a ** 2))
    assert env.reward_terms["action_smooth"] == pytest.approx(np.sum(a[:12] ** 2))     # (a - 0 + 0)^2, legs only
    env.step(a)
    env.step(a)
    assert env.reward_terms["action_smooth"] == pytest.approx(0.0)
    assert M["feet_slip"] < 0 and M["action_smooth"] < 0
    env.feet = [(p - [io.V_REF * env.control_dt, 0.0], True) for p, _ in env.feet]   # both stance feet slid 1 V_REF
    env._compute_reward(a)
    assert env.reward_terms["feet_slip"] == pytest.approx(2.0 * all(on for _, on in env.feet), abs=1e-6)
    cycle = 2 * env_mod.gait.T_STEP
    start = env.data.xpos[env.base_id][:2] - [io.V_REF * cycle, 0.0]
    env.trail.clear()                                       # a cycle's travel inside the first cycle: unpaid
    env.trail.append((start, 0.0))
    env._compute_reward(a)
    assert env.reward_terms["lin_vel"] == 0.0 and env.reward_terms["ang_vel"] == 0.0
    env.trail.clear()                                       # walked 1 V_REF straight ahead for one whole cycle
    env.trail.extend([(start, 0.0)] * (env.trail.maxlen - 1))
    env._compute_reward(a)
    assert env.reward_terms["lin_vel"] > 0.99 and env.reward_terms["feet"] < 0.01
    env.trail.extend([(env.trail[-1][0], 0.0)] * env.trail.maxlen)   # stood a whole cycle under 1 V_REF
    env._compute_reward(a)
    assert env.reward_terms["lin_vel"] == pytest.approx(np.exp(-1.0 / M["lin_sigma"] ** 2), abs=0.01)
    assert env.reward_terms["stand_still"] == 0.0                     # walking: unpaid
    env.command = np.zeros(3)                                         # standing: the legs' L1 off the reference
    env._compute_reward(a)
    q = env.data.qpos[env.all_joint_qadr[:12]] - env.action_map.ref[:12]
    assert M["stand_still"] < 0 and env.reward_terms["stand_still"] == pytest.approx(np.sum(np.abs(q)))
    env.data.qvel[env.va + 3:env.va + 6] = [1.0, -2.0, 7.0]           # roll and pitch rate charged, yaw rate not
    env._compute_reward(a)
    assert env.reward_terms["ang_vel_xy"] == pytest.approx(5.0)
    assert env._compute_reward(a, terminated=True) == FALL


def test_symmetry_trains_and_mirrors_twice_to_identity(check_prerequisites, tmp_path, monkeypatch):
    """--symmetry: the trainer's mirror is an involution (privileged tail and clock included) and a tiny run of two
    iterations goes through with the mirror loss, the batch not augmented, the weights and the mirror loss finite."""
    torch = pytest.importorskip("torch")
    import train_yuhou_ppo as tr
    m = tr.Mirror(64, env_mod.PRIV_DIM, 32, "cpu")
    x, a = torch.randn(50, 64 + env_mod.PRIV_DIM), torch.randn(50, 32)
    x[:25, 49], x[:25, 47], x[25:, 49] = 1.0, 0.0, 0.0     # a turn command: the clock stays, else it turns by pi
    assert torch.allclose(m.obs(m.obs(x)), x) and torch.allclose(m.act(m.act(a)), a)
    assert torch.equal(m.obs(x)[:25, 50:52], x[:25, 50:52]) and torch.equal(m.obs(x)[25:, 50:52], -x[25:, 50:52])
    monkeypatch.setattr(tr, "REPO", tmp_path)
    monkeypatch.setattr(tr.reg_mod, "register_model", lambda *a, **k: None)
    (tmp_path / "src" / "humanoid_control" / "models").mkdir(parents=True)
    sizes, sym_losses, update = [], [], tr.ppo_update

    def counted(policy, opt, sched, batch, *rest, **kw):
        sizes.append(len(batch[0]))
        out = update(policy, opt, sched, batch, *rest, **kw)
        sym_losses.append(policy.sym_loss)
        return out
    monkeypatch.setattr(tr, "ppo_update", counted)
    monkeypatch.setattr(sys, "argv", [
        "train", "--symmetry", "--arch", "mlp", "--mlp-hidden", "16,16", "--perception",
        "--privileged-critic", "--num-envs", "2", "--rollout-length", "8", "--iterations", "2",
        "--minibatch-size", "8", "--ppo-epochs", "1", "--workers", "0", "--cpu", "--version-tag", "sym_test"])
    tr.train(tr.parse_args())
    ckpt = torch.load(tmp_path / "software" / "ai" / "runs" / "sym_test" / "ckpt_latest.pt", weights_only=True)
    assert sizes == [2 * 8] * 2
    assert ckpt["iteration"] == 2 and all(torch.isfinite(v).all() for v in ckpt["policy"].values())
    assert np.isfinite(sym_losses).all() and len(sym_losses) == 2      # not residual: every sample has a mirror


def test_history_stacks_frames_and_mirrors_each_one(check_prerequisites):
    """--history 3: the input is [o(t-2), o(t-1), o(t), priv(t)], a new episode's first frame fills its history, the
    normalizer and the mirror treat each frame like the newest; history 1 is the frame itself, mirror unchanged."""
    torch = pytest.importorskip("torch")
    import train_yuhou_ppo as tr
    P, h = env_mod.PRIV_DIM, env_mod.io.ObsHistory(3, 64)
    f = [np.random.randn(2, 64 + P).astype(np.float32) for _ in range(4)]
    assert np.array_equal(h(f[0])[:, :128], np.tile(f[0][:, :64], 2))
    x = h(f[1])
    assert x.shape == (2, 3 * 64 + P) and np.array_equal(x[:, 128:], f[1])
    assert np.array_equal(x[:, :128], np.tile(f[0][:, :64], 2))
    assert np.array_equal(h.peek([1], f[2][1:])[0, :128], np.concatenate([f[0][1, :64], f[1][1, :64]]))
    x = h(f[2], np.array([False, True]))
    assert np.array_equal(x[0, :128], np.concatenate([f[0][0, :64], f[1][0, :64]]))
    assert np.array_equal(x[1, :128], np.tile(f[2][1, :64], 2))      # done: the new episode's frame only
    assert env_mod.io.ObsHistory(1, 64)(f[0]) is f[0]
    m1, m3 = tr.Mirror(64, P, 32, "cpu"), tr.Mirror(64, P, 32, "cpu", history=3)
    x = torch.tensor(x)
    x[0, 2 * 64 + 49], x[0, 2 * 64 + 47] = 1.0, 0.0        # row 0 turns (newest command): its clocks stay
    per_frame = torch.cat([m1.obs(torch.cat([x[:, j * 64:(j + 1) * 64], x[:, 128:]], 1))[:, :64] for j in (0, 1)]
                          + [m1.obs(x[:, 128:])], 1)
    per_frame[0, 50:52], per_frame[0, 114:116] = x[0, 50:52], x[0, 114:116]
    per_frame[1, 50:52], per_frame[1, 114:116] = -x[1, 50:52], -x[1, 114:116]
    assert torch.equal(m3.obs(x), per_frame) and torch.allclose(m3.obs(m3.obs(x)), x)
    norm = tr.ObsNorm(64 + P, frame=64)
    norm.update(torch.randn(100, 64 + P) * 3 + 1)
    assert torch.equal(norm(x)[:, 64:128], norm(torch.cat([x[:, 64:128], x[:, 192:]], 1))[:, :64])
    y = x[:, 128:]      # one frame: the normalizer before --history
    assert torch.equal(norm(x)[:, 128:], norm(y))
    assert torch.equal(norm(y), torch.clamp((y - norm.mean) / torch.sqrt(norm.var + 1e-6), -5.0, 5.0))


def test_history_onnx_takes_the_stacked_raw_frames(check_prerequisites, tmp_path):
    """The exported actor of a --history 3 run reads 3 x 64 raw values (its normalizer tiled), not the privileged
    tail and not the estimator head."""
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    import train_yuhou_ppo as tr
    P = env_mod.PRIV_DIM
    net = tr.MLPActorCritic(obs_dim=3 * 64, act_dim=32, hidden_dims=(32, 16), priv_dim=P, est_dim=6)
    norm = tr.ObsNorm(64 + P, frame=64)
    norm.update(torch.randn(100, 64 + P) * 2 + 0.5)
    x = torch.randn(4, 3 * 64 + P)
    assert net.estimate(x).shape == (4, 6) and net(x).shape == (4, 32)
    tr.export_policy_onnx(net, tmp_path / "h.onnx", norm)
    sess = ort.InferenceSession(str(tmp_path / "h.onnx"))
    assert sess.get_inputs()[0].shape[-1] == 3 * 64
    out = sess.run(None, {"obs": x[:, :192].numpy()})[0]
    assert np.allclose(out, net(norm(x)).detach().numpy(), atol=1e-5)


def test_history_estimator_trains_warm_starts_and_evaluates(check_prerequisites, tmp_path, monkeypatch):
    """A tiny --history 3 --estimator-coef run with --symmetry trains, exports a 192-wide ONNX that eval_gates runs;
    a single-frame checkpoint warm-starts it: the newest frame's columns are the old weights, older ones 0."""
    torch = pytest.importorskip("torch")
    import train_yuhou_ppo as tr
    import eval_gates
    monkeypatch.setattr(tr, "REPO", tmp_path)
    monkeypatch.setattr(tr.reg_mod, "register_model", lambda *a, **k: None)
    (tmp_path / "src" / "humanoid_control" / "models").mkdir(parents=True)
    base = ["train", "--arch", "mlp", "--mlp-hidden", "16,16", "--perception", "--privileged-critic", "--num-envs",
            "2", "--rollout-length", "8", "--minibatch-size", "8", "--ppo-epochs", "1", "--workers", "0", "--cpu"]
    run = lambda *a: (monkeypatch.setattr(sys, "argv", base + list(a)), tr.train(tr.parse_args()))  # noqa: E731
    runs = tmp_path / "software" / "ai" / "runs"
    run("--iterations", "2", "--symmetry", "--history", "3", "--estimator-coef", "1.0", "--version-tag", "h3")
    ckpt = torch.load(runs / "h3" / "ckpt_latest.pt", weights_only=True)["policy"]
    assert ckpt["actor_mean.0.weight"].shape[1] == 192 and ckpt["estimator.weight"].shape == (6, 16)
    assert all(torch.isfinite(v).all() for v in ckpt.values())
    res = eval_gates.episodes((str(runs / "h3" / "policy_latest.onnx"), "stand", [0], 75, 1.0))
    assert res[0] == "stand" and res[3] + res[1] == 1
    run("--iterations", "1", "--version-tag", "h1")
    old = torch.load(runs / "h1" / "ckpt_latest.pt", weights_only=True)["policy"]
    monkeypatch.setattr(tr, "ppo_update", lambda *a, **k: [0.0])       # keep the warm-started weights as loaded
    run("--iterations", "1", "--history", "3", "--estimator-coef", "1.0", "--version-tag", "w3", "--max-std", "0.2",
        "--resume-checkpoint", str(runs / "h1" / "ckpt_latest.pt"))
    new = torch.load(runs / "w3" / "ckpt_latest.pt", weights_only=True)
    assert new["iteration"] == 1 and new["policy"]["log_std"].max() <= np.log(0.2) + 1e-6     # --max-std clamps it
    for k in ("actor_mean.0.weight", "critic.0.weight"):
        assert torch.equal(new["policy"][k][:, 128:], old[k]) and not new["policy"][k][:, :128].any()

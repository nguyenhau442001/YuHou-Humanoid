"""Training on the dynamic reference gait (train_yuhou_ppo --gait dynamic): io.set_gait switches the reference, the
clock, V_REF / W_REF and the mirror timing; the ONNX metadata carries the gait to the node and the evaluators."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import yuhou_gait as gait          # noqa: E402
import yuhou_policy_io as io       # noqa: E402

CMDS = [(0.2, 0.0, 0.0), (0.0, 0.0, 0.4), (0.0, 0.05, 0.0), (0.12, 0.0, -0.2), (-0.1, 0.0, 0.0)]


@pytest.fixture(autouse=True)
def dynamic():
    io.set_gait("dynamic")
    yield io._DG
    io.set_gait("quasi")


def test_gait_switch_sets_clock_speeds_and_ranges(dynamic):
    g = dynamic.GAIT
    assert io.PHASE_PERIOD == pytest.approx(0.9) and io.V_REF == pytest.approx(dynamic.V_MAX)
    assert io.W_REF == pytest.approx(g.turn_max / g.T) and io.WALK_STEADY_S == pytest.approx(g.t_lead + 3 * g.T)
    assert io.CMD_RANGE["side"][1] * io.V_REF == pytest.approx(g.side_max / g.T)
    assert np.allclose(io.clip_command((1.0, -1.0, 2.0)), g.clip((1.0, -1.0, 2.0)))
    io.set_gait("quasi")
    assert io.PHASE_PERIOD == pytest.approx(2 * gait.T_STEP) and io.V_REF < 0.03
    with pytest.raises(ValueError):
        io.set_gait("fast")


@pytest.mark.parametrize("cmd", CMDS)
def test_reference_is_yuhou_dyngait(dynamic, cmd):
    mode = io._gait_mode(cmd)
    assert np.allclose(mode[1:], cmd, atol=0.021)                    # the cache grid, half a step at most
    for t in (0.0, 1.0, 2.53, 4.0):
        assert np.allclose(io.reference(t, cmd), dynamic.reference(t, mode[1:]))
        q = dynamic.targets(t, mode[1:])
        assert np.allclose(io._reference(t, mode)[2], [q[j] for j in io.ARM_JOINTS])     # arm swing kept


def test_dynamic_env_steps_on_the_reference(dynamic):
    E = pytest.importorskip("yuhou_rl_env")
    env = E.YuHouEnv(use_residual=True, use_perception=True, reward_set="minimal", realism2=True,
                     action_bound=0.4, ref_gait="dynamic")
    np.random.seed(0)
    obs = env.reset(command=[io.V_REF, 0.0, 0.0], tilt_angle=(0.0, 0.0))
    x0 = env.data.xpos[env.base_id][0]
    for k in range(100):
        t = k * env.control_dt
        obs, r, term, _, _ = env.step(np.zeros(env.act_dim))
        assert np.all(np.isfinite(obs)) and np.isfinite(r) and not term
        assert np.allclose(obs[50:52], io.phase_vec(t + env.control_dt)) and io.PHASE_PERIOD == 0.9
    q = dynamic.targets(t, io._gait_mode(env.command)[1:])         # amplitude 1 after 0.5 s, action 0
    assert np.allclose(env.targets, [q[j] if j in io.LEG_JOINTS + io.ARM_JOINTS else env.action_map.q_nominal[i]
                                     for i, j in enumerate(gait.JOINTS)])
    assert env.data.xpos[env.base_id][0] - x0 > 0.1      # stepping from 0.9 s, speed ramped over 2 steps: walking
    cmds = np.array([E.sample_command() for _ in range(300)])
    assert np.all(np.abs(cmds) <= np.array(dynamic.GAIT.clip((9, 9, 9))) + 1e-9) and cmds[:, 0].min() < 0


def test_metadata_round_trip(dynamic, tmp_path):
    pytest.importorskip("onnxruntime")
    S = pytest.importorskip("sim2sim_rt")
    import onnx
    import onnxruntime as ort
    from yuhou_rl_node import PolicyRunner, read_policy_meta
    old = S.zero_onnx(tmp_path / "old.onnx")                        # trainer's metadata, default gait
    m = onnx.load(old)
    del m.metadata_props[[p.key for p in m.metadata_props].index("gait")]
    onnx.save(m, old)
    assert read_policy_meta(ort.InferenceSession(old))["gait"] == "quasi"      # files from before the flag
    p = m.metadata_props.add()
    p.key, p.value = "gait", io.policy_meta(True, False, True, gait="dynamic")["gait"]
    onnx.save(m, tmp_path / "dyn.onnx")
    io.set_gait("quasi")
    runner = PolicyRunner(ort.InferenceSession(str(tmp_path / "dyn.onnx")))
    assert runner.meta["gait"] == "dynamic" and runner.map.gait == "dynamic" and io.GAIT == "dynamic"
    G = pytest.importorskip("eval_gates")
    io.set_gait("quasi")
    assert G.policy("zero:dynamic")[1]["gait"] == "dynamic" and io.V_REF == pytest.approx(dynamic.V_MAX)
    assert np.allclose(G.command("side_l"), (0.0, dynamic.GAIT.side_max / dynamic.GAIT.T, 0.0))   # inside the envelope
    assert np.allclose(G.command("fwd_0.5"), (0.5 * io.V_REF, 0.0, 0.0))


@pytest.mark.parametrize("cmd", CMDS)
def test_mirror_is_the_gait_half_a_cycle_later(dynamic, cmd):
    """What --symmetry assumes past WALK_STEADY_S: the mirrored targets (io.mirror_maps) at t, command c are the
    targets at t + half a cycle under the mirrored command, and the clock turns by pi; turns included."""
    idx, sign = io.mirror_maps(gait.JOINTS)
    cidx, csign = io.mirror_maps(["cmd_vel_vx", "cmd_vel_vy", "cmd_vel_yaw_rate"])
    cm = np.asarray(cmd)[cidx] * csign
    a, b = io.ActionMap(residual=True, ref_gait="dynamic"), io.ActionMap(residual=True, ref_gait="dynamic")
    half = 0.5 * io.PHASE_PERIOD
    for t in np.arange(0.0, io.WALK_STEADY_S + 2 * io.PHASE_PERIOD, io.CONTROL_DT):
        qa, qb = a(np.zeros(32), t, cmd), b(np.zeros(32), t + half, cm)
        if t >= io.WALK_STEADY_S - 1e-9:
            assert np.abs(qa[idx] * sign - qb).max() < 5e-3     # 3.3e-3 rad steady on the straight-knee walk+turn
            assert np.allclose(io.phase_vec(t + half), -io.phase_vec(t), atol=1e-5)
    T = pytest.importorskip("train_yuhou_ppo")
    names = io.obs_names(64)
    m = T.Mirror(64, 0, 32, "cpu")
    x = T.torch.zeros(1, 64)
    x[0, names.index("cmd_vel_yaw_rate")] = io.W_REF                 # turning in place: still half a cycle later
    x[0, names.index("gait_phase_sin")] = 0.5
    assert not m.turning(x).any() and m.obs(x)[0, names.index("gait_phase_sin")] == -0.5


def test_table_covers_every_sampled_command_and_preloads_the_same_rows(dynamic):
    """reference_table's dynamic modes hold every mode sample_command picks at any command level, and a preloaded
    row is the reference computed directly, legs, pelvis roll and arms."""
    E = pytest.importorskip("yuhou_rl_env")
    modes = set(E.dynamic_modes())
    np.random.seed(1)
    assert all(io._gait_mode(E.sample_command(lv)) in modes for lv in np.linspace(0, 1, 6) for _ in range(500))
    mode, steps = ("dyn", 0.12, 0.0, -0.2), 30
    base, roll, arm = io.reference_rows(mode, steps, io.CONTROL_DT)
    direct = [io._reference(round(k * io.CONTROL_DT, 6), mode) for k in range(steps)]
    io._REF.clear()
    io.preload_reference([mode], io.CONTROL_DT, base[None], roll[None], arm[None])
    try:
        for k, (b, r, a) in enumerate(direct):
            hit = io._reference(round(k * io.CONTROL_DT, 6), mode)        # read from the table, not computed
            assert np.array_equal(hit[0], b) and hit[1] == r and np.array_equal(hit[2], a)
            assert not hit[0].flags.writeable and not io._REF
    finally:
        io._TABLE = None


def test_fk_of_a_chain_is_the_full_fk():
    q = {j: 0.1 * (i % 5 - 2) for i, j in enumerate(gait.JOINTS)}
    full, part = gait.MODEL.fk(q), gait.MODEL.fk(q, ("l_sole", "r_sole"))
    assert "head_pitch_link" not in part and len(part) < len(full)
    for ln, (R, p) in part.items():
        assert np.array_equal(R, full[ln][0]) and np.array_equal(p, full[ln][1])

"""Training and deployment see the same robot: yuhou_policy_io models and the node <-> environment equivalence.

    python3 -m pytest software/ros2/src/humanoid_control/test/test_yuhou_policy_io.py

The equivalence test needs MuJoCo, onnx and onnxruntime and is skipped without them.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import yuhou_gait as gait  # noqa: E402
import yuhou_policy_io as io  # noqa: E402


def test_thermal_steady_state_and_lag():
    th = io.ThermalModel()
    th.reset(ambient=30.0)
    stall = io.STALL_NM[1]
    for _ in range(10):                                      # 10 s at half stall: barely warmer (5 min lag)
        th.step(1.0, [0.5 * stall, 0.0], [stall, stall])
    assert 30.0 < th.temps[0] < 31.5 and th.temps[1] == pytest.approx(30.0)
    for _ in range(3600):                                    # an hour: copper loss x thermal resistance
        th.step(1.0, [0.5 * stall, 0.0], [stall, stall])
    assert th.temps[0] == pytest.approx(30.0 + io.R_TH * io.P_STALL_W * 0.25, abs=0.01)


def test_power_follows_servo_torque():
    pm = io.PowerModel()
    v0, i0 = pm.read(np.zeros(20))
    v1, i1 = pm.read(np.full(20, 0.1))
    assert i0 == pytest.approx(20 * io.IDLE_A) and i1 > i0 and v1 < v0 < io.BATT_V


def test_action_map_residual_follows_the_gait():
    am = io.ActionMap(residual=True, action_filter=0.0)
    t, cmd = 7.3, np.array([io.V_REF, 0.0, 0.0])
    am.amp = 1.0                                              # already walking (F2 ramps up from standing)
    q = am(np.zeros(32), t, cmd)
    leg = [gait.JOINTS.index(j) for j in io.LEG_JOINTS]
    assert np.allclose(q[leg], io.reference(t, cmd), atol=1e-5)
    assert np.allclose(np.delete(q, leg), np.delete(am.q_nominal, leg))
    one = am(np.eye(32)[3], t, cmd)                          # one unit on the left knee
    knee = gait.JOINTS.index("l_knee")
    assert one[knee] - q[knee] == pytest.approx(io.ACTION_SCALE, abs=1e-5)     # the gait IK is solved to ~1e-6


def test_absolute_mode_reaches_the_bound_and_keeps_the_reference(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    import yuhou_rl_node as N
    old = {k: v for k, v in io.policy_meta(True, False, True, 0.057).items() if k != "action_bound"}
    meta = N.read_policy_meta(ort.InferenceSession(str(tiny_policy(tmp_path / "old.onnx", 64, 32, old))))
    assert meta["action_bound"] == 0.0                       # a file from before the flag: the residual, unchanged
    t, cmd, a = 7.3, np.array([io.V_REF, 0.0, 0.0]), np.random.default_rng(1).uniform(-1, 1, 12)   # legs only
    leg = [gait.JOINTS.index(j) for j in io.LEG_JOINTS]
    res, ab = (io.ActionMap(meta["action_scale"], 0.0, True, False, b) for b in (meta["action_bound"], 0.4))
    res.amp = ab.amp = 1.0
    q = res(a, t, cmd)
    assert np.allclose(q[leg] - res.ref[leg], a * 0.057, atol=1e-9)
    lo, hi = ab(-np.ones(12), t, cmd)[leg], ab(np.ones(12), t, cmd)[leg]
    ref = ab.ref[leg]
    assert np.allclose(ref, res.ref[leg]) and np.allclose(lo, np.maximum(ref - 0.4, ab.leg_lo))
    assert np.allclose(hi, np.minimum(ref + 0.4, ab.leg_hi))
    assert (hi - ref).max() == pytest.approx(0.4) and (ref - lo).max() == pytest.approx(0.4)


def test_braking_out_of_a_turn_stays_on_the_turn_plan():
    am = io.ActionMap(residual=True, action_filter=0.0)
    leg = [gait.JOINTS.index(j) for j in io.LEG_JOINTS]
    am.amp = 1.0
    am(np.zeros(32), 9.0, np.array([0.0, 0.0, 0.75 * io.W_REF]))
    t, braking = 9.02, np.array([0.0, 0.0, 0.3 * io.W_REF])
    q = am(np.zeros(32), t, braking)
    assert np.allclose(q[leg], io.reference(t, [0.0, 0.0, io.W_REF]), atol=1e-5)
    am.reset()                                            # from standing the same command walks in place
    am.amp = 1.0
    assert np.allclose(am(np.zeros(32), t, braking)[leg], io.reference(t, braking), atol=1e-5)


def test_reference_roll_is_the_planned_lean():
    q = gait.single_support("l")
    assert io.pelvis_roll(q) == pytest.approx(-gait.LEAN, abs=1e-3)     # left side down: roll about x < 0


def tiny_policy(path, obs_dim, act_dim, meta):
    """A fixed random linear policy, tanh(obs W), written as ONNX with the trainer's metadata."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    W = np.random.default_rng(0).normal(0, 0.05, (obs_dim, act_dim)).astype(np.float32)
    g = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["h"]), helper.make_node("Tanh", ["h"], ["action"])], "p",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, act_dim])],
        [numpy_helper.from_array(W, "W")])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(model, str(path))
    return path


def test_node_sees_and_acts_like_the_environment(tmp_path):
    """Drive the environment with a policy and feed the node's PolicyRunner the topics the bridge would publish
    at the same instants: every observation and every joint target must match."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("mujoco")
    import yuhou_rl_env as E
    import yuhou_rl_node as N

    path = tiny_policy(tmp_path / "p.onnx", 64, 32, io.policy_meta(residual=True, straight_line=False,
                                                                   perception=True))
    runner = N.PolicyRunner(ort.InferenceSession(str(path)))
    env = E.YuHouEnv(use_perception=True, use_residual=True)
    cmd = np.array([io.V_REF, 0.0, 0.0])
    obs = env.reset(command=cmd)
    m, d = env.model, env.data
    qadr = [m.jnt_qposadr[m.joint(j).id] for j in gait.JOINTS]
    dadr = [m.jnt_dofadr[m.joint(j).id] for j in gait.JOINTS]
    acc = m.sensor_adr[m.sensor("imu_acc").id]
    gyro = m.sensor_adr[m.sensor("imu_gyro").id]
    quat = m.sensor_adr[m.sensor("imu_quat").id]
    import yuhou_mujoco as mm
    for k in range(60):
        w, x, y, z = d.sensordata[quat:quat + 4]
        topics = dict(q=d.qpos[qadr].copy(), dq=d.qvel[dadr].copy(),
                      gravity=N.quat_to_rot_matrix(x, y, z, w).T @ np.array([0.0, 0.0, -1.0]),
                      gyro=d.sensordata[gyro:gyro + 3].copy(), acc_z=float(d.sensordata[acc + 2]),
                      foot_forces=mm.foot_forces(m, d), tof_m=mm.tof_range(m, d), command=cmd)
        node_obs = runner.observe(topics)                   # what runner.step() does, split to compare obs
        bad = np.flatnonzero(~np.isclose(node_obs, obs, atol=1e-5))
        assert not len(bad), f"step {k}: {[io.OBS_64_NAMES[i] for i in bad]}"
        action = runner.session.run(None, {runner.input_name: node_obs[None]})[0][0]
        node_q = runner.targets = runner.map(np.clip(action, -1, 1), runner.t, cmd)     # as runner.step()
        runner.prev_action = np.clip(action, -1, 1)
        runner.t += runner.meta["control_dt"]
        obs, _, term, _, _ = env.step(action)
        assert np.allclose(d.ctrl[env.all_act_ids], node_q, atol=1e-5), f"step {k}: joint targets differ"
        assert not term
    assert math.isclose(runner.t, 60 * io.CONTROL_DT)


def test_right_turn_is_the_left_turn_mirrored():
    """A negative yaw command plays the left turn mirrored; a zero command walks in place (stride 0)."""
    for t in (0.5, 3.0, 7.2):
        left = dict(zip(io.LEG_JOINTS, io.reference(t, [0.0, 0.0, io.W_REF])))
        right = io.reference(t, [0.0, 0.0, -io.W_REF])
        assert np.allclose(right, [io.mirror(left)[j] for j in io.LEG_JOINTS])
    assert io._gait_mode([0.0, 0.0, 0.0]) == 0.0
    assert io._gait_mode([io.V_REF, 0.0, 0.0]) == pytest.approx(gait.STEP)


def test_mirror_maps_are_involutions_and_match_the_gait():
    """--symmetry: mirroring twice is the identity on every layout; the walk mirrored is itself half a cycle later
    once periodic, and the leg map is io.mirror."""
    for dim in (45, 47, 49, 51, 64):
        names = io.obs_names(dim)
        idx, sign = io.mirror_maps(names)
        x = np.random.default_rng(dim).normal(size=dim)
        assert np.allclose((x[idx] * sign)[idx] * sign, x)
    idx, sign = io.mirror_maps(list(io.OBS_64_NAMES))
    n = io.OBS_64_NAMES.index
    for a, b, s in (("imu_gravity_y", "imu_gravity_y", -1), ("imu_gyro_pitch", "imu_gyro_pitch", 1),
                    ("l_hip_yaw_err", "r_hip_yaw_err", -1), ("r_knee_vel", "l_knee_vel", 1),
                    ("prev_action_1", "prev_action_7", -1), ("fsr_left_toe", "fsr_right_toe", 1),
                    ("cmd_vel_yaw_rate", "cmd_vel_yaw_rate", -1), ("l_elbow_cmd", "r_elbow_cmd", 1)):
        assert idx[n(a)] == n(b) and sign[n(a)] == s
    aidx, asign = io.mirror_maps(io.ACTION_32_NAMES)
    assert aidx[20] == 21 and asign[20] == -1 and aidx[22] == 23 and asign[22] == 1    # hip roll, ankle pre-tension
    lidx, lsign = io.mirror_maps(io.LEG_JOINTS)
    for stride in (0.0, gait.STEP):
        cmd = [stride / gait.T_STEP, 0.0, 0.0]
        for t in np.arange(io.WALK_STEADY_S, io.WALK_STEADY_S + io.PHASE_PERIOD, 0.3):
            q = io.reference(t, cmd)
            assert np.allclose(q[lidx] * lsign, [io.mirror(dict(zip(io.LEG_JOINTS, q)))[j] for j in io.LEG_JOINTS])
            # 0.03: the walk is not exactly periodic at WALK_STEADY_S (knee 0.023 rad with the 2026-12-23 feet)
            assert np.abs(q[lidx] * lsign - io.reference(t + io.PHASE_PERIOD / 2, cmd)).max() < 0.03


def test_fixed_eval_repeats_and_reports(tmp_path):
    """eval_yuhou_policy: same seed, same numbers; ten criteria, in range, averaging to the composite."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("mujoco")
    import eval_yuhou_policy as ev
    path = tiny_policy(tmp_path / "p.onnx", 64, 32, io.policy_meta(residual=True, straight_line=False,
                                                                   perception=True))
    a, b = (ev.evaluate(path, episodes=2, steps=120, scenario_episodes=2) for _ in range(2))
    assert a == b
    assert 0.0 <= a["fall_rate"] <= 1.0 and len(a["track_rms"]) == 3 and a["slip_mm_s"] >= 0.0
    assert tuple(a["scores"]) == ev.CRITERIA and all(0.0 <= v <= 100.0 for v in a["scores"].values())
    assert a["composite"] == pytest.approx(np.mean(list(a["scores"].values())), abs=0.06)


def test_actor_sees_arm_targets_and_no_power_channels():
    """O1: obs 31-34 are the arm targets sent (no arm pots); 60-63 read 0; the critic gets the modelled power."""
    pytest.importorskip("mujoco")
    import yuhou_rl_env as E
    env = E.YuHouEnv(use_perception=True, use_residual=True, privileged=True)
    env.reset(command=np.array([io.V_REF, 0.0, 0.0]))
    for _ in range(5):
        obs, *_ = env.step(np.ones(32) * 0.5)
    assert np.allclose(obs[31:35], env.targets[E.OBS_ARM]) and not np.allclose(obs[31:35], env.q_nominal[E.OBS_ARM])
    assert np.all(obs[60:64] == 0.0)
    power = io.power_vec(*env.power.read(env.data.actuator_force[env.all_act_ids]), env.thermal.temps)
    assert np.allclose(obs[-4:], power, atol=1e-6) and power[1] > 0.0          # the servos draw current

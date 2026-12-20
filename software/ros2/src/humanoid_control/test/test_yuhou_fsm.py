"""yuhou_fsm.RobotFSM without ROS: the Passive -> FixStand -> Policy order, the emergency stop latch, fall detection,
and in MuJoCo a robot that lies limp, stands up smoothly and then walks on the policy."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
fsm = pytest.importorskip("yuhou_fsm")
import yuhou_gait as gait          # noqa: E402
import yuhou_policy_io as io       # noqa: E402


class FakeRunner:
    def __init__(self):
        self.map, self.resets, self.steps = io.ActionMap(residual=True), 0, 0

    def reset(self):
        self.resets += 1

    def step(self, s):
        self.steps += 1
        return self.map.q_nominal + 0.01


def sensors(q, gravity=(0.0, 0.0, -1.0)):
    return dict(q=np.asarray(q, float), gravity=np.asarray(gravity, float))


def test_order_estop_latch_and_fall():
    r = FakeRunner()
    m = fsm.RobotFSM(r)
    q_lying = r.map.q_nominal + 0.3
    q, on = m.step(sensors(q_lying))
    assert m.state == fsm.PASSIVE and not on and np.allclose(q, q_lying)          # limp: follows the joints
    assert not m.request(fsm.POLICY)                                               # not before FixStand
    assert m.request(fsm.FIXSTAND)
    first, _ = m.step(sensors(q_lying))
    assert np.max(np.abs(first - q_lying)) < 0.01                                  # starts where the joints are
    assert not m.request(fsm.POLICY)                                               # not settled yet
    for _ in range(int(fsm.T_STAND / m.dt) + 1):
        q, on = m.step(sensors(r.map.q_nominal))
    assert on and np.allclose(q, r.map.q_nominal) and m.settled
    assert m.request(fsm.POLICY) and r.resets == 1
    m.step(sensors(r.map.q_nominal))
    assert r.steps == 1
    m.estop()
    assert m.state == fsm.PASSIVE and not m.request(fsm.FIXSTAND)                  # latched
    m.clear_estop()
    assert m.request(fsm.FIXSTAND)
    m.step(sensors(r.map.q_nominal, gravity=(0.0, -0.95, -0.3)))                  # 72 deg tilt: fallen
    assert m.state == fsm.PASSIVE


def test_fixstand_blend_is_smooth():
    r = FakeRunner()
    m = fsm.RobotFSM(r)
    m.request(fsm.FIXSTAND)
    q0, prev, jump = r.map.q_nominal + 0.5, None, 0.0
    for _ in range(int(fsm.T_STAND / m.dt) + 5):
        q, _ = m.step(sensors(q0))
        jump, prev = (jump if prev is None else max(jump, float(np.max(np.abs(q - prev))))), q
    assert jump < np.radians(2.0)                                                  # 0.5 rad over 2 s, no step


def test_policy_runs_in_mujoco_after_fixstand(tmp_path):
    """The real PolicyRunner on a tiny ONNX: limp -> stand up -> policy, the robot ends upright."""
    E = pytest.importorskip("yuhou_rl_env")
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort
    from test_yuhou_policy_io import tiny_policy
    from yuhou_rl_node import PolicyRunner
    path = tmp_path / "p.onnx"
    tiny_policy(path, 64, 32, io.policy_meta(True, False, True))
    runner = PolicyRunner(ort.InferenceSession(str(path)))
    env = E.YuHouEnv(use_perception=True, use_residual=True)
    env.reset(command=np.zeros(3))
    m = fsm.RobotFSM(runner)
    m.request(fsm.FIXSTAND)
    for k in range(250):
        d = env.data
        s = dict(q=d.qpos[env.all_joint_qadr].copy(), dq=np.zeros(len(gait.JOINTS)),
                 gravity=d.site_xmat[env.imu_site].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]),
                 gyro=np.zeros(3), acc_z=9.81, foot_forces=np.full(4, 2.5), tof_m=io.TOF_MAX, command=np.zeros(3))
        if k == 120:
            assert m.request(fsm.POLICY)
        q, _ = m.step(s)
        d.ctrl[env.all_act_ids] = q
        for _ in range(env.decimation):
            E.mujoco.mj_step(env.model, d)
    assert m.state == fsm.POLICY and d.xpos[env.base_id][2] > 0.8 * env.nominal_height


def test_autostart_walks_the_order_but_not_after_an_estop_or_a_fall():
    r = FakeRunner()
    m = fsm.RobotFSM(r)
    for _ in range(int(fsm.T_STAND / m.dt) + 3):
        m.autostart()
        m.step(sensors(r.map.q_nominal))
    m.autostart()
    assert m.state == fsm.POLICY
    m.step(sensors(r.map.q_nominal, gravity=(0.0, -0.95, -0.3)))                  # falls
    m.autostart()
    assert m.state == fsm.PASSIVE                                                  # waits for a person
    m = fsm.RobotFSM(r)
    m.estop()
    m.autostart()
    assert m.state == fsm.PASSIVE

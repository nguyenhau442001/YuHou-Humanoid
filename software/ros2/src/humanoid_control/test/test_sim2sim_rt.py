"""sim2sim_rt (gate 3 without ROS): the physics and the FSM + PolicyRunner in two processes at wall-clock rate."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
S = pytest.importorskip("sim2sim_rt")


def test_reference_gait_stands_up_and_runs_at_50_hz():
    res = S.gate3("zero", n_episodes=1, pairs=1, commands=("stand", "fwd_1"), policy_s=1.0)
    for r in res["commands"].values():
        assert r["reached_policy"] == 1 and r["falls"] == 0                   # FixStand handed over, no fall
    assert 19.0 < res["period_ms"]["mean"] < 21.0                            # the 50 Hz timer holds on average
    assert res["latency_ms"]["mean"] < 20.0


def test_env_sensor_readings_build_the_training_observation(tmp_path):
    """YuHouEnv.sensors() through the node's PolicyRunner.observe gives the env's own observation (sensor models
    off; the same readings with them on are the same models, called once)."""
    import numpy as np
    import onnxruntime as ort
    import yuhou_rl_env as E
    from yuhou_rl_node import PolicyRunner
    runner = PolicyRunner(ort.InferenceSession(S.zero_onnx(tmp_path / "z.onnx")))
    env = E.YuHouEnv(use_perception=True, use_residual=True)
    env.reset(command=np.array([E.io.V_REF, 0.0, 0.0]))
    for _ in range(30):
        env.step(np.zeros(env.act_dim))
    runner.targets, runner.prev_action, runner.t = env.targets, env.prev_action, env.step_count * env.control_dt
    assert np.allclose(runner.observe(env.sensors()), env._sensor_obs(), atol=1e-6)

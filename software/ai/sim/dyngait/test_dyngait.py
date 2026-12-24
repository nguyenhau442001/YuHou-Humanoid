"""Tests of the dynamic reference gait (yuhou_dyngait) and its open-loop walk in the twin.

    OMP_NUM_THREADS=1 python3 -m pytest -q software/ai/sim/dyngait/
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yuhou_dyngait as dg  # noqa: E402
import yuhou_policy_io as io  # noqa: E402
import sim_realism  # noqa: E402

G = dg.GAIT
T = G.T
STEADY = G.t_lead + 4 * T            # past the start-up steps and their CoM transient


def test_interface_matches_policy_io():
    assert dg.LEG_JOINTS == io.LEG_JOINTS
    q = dg.reference(STEADY, (dg.V_MAX, 0.0, 0.0))
    assert q.shape == (12,) and np.all(np.isfinite(q))
    lim = np.array([dg.gait.LIMIT[j] for j in io.LEG_JOINTS])
    assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1])


def test_starts_from_the_stand_pose():
    stand = dg.gait.crouch_pose(1.0)[0]
    q = dg.targets(0.0, (dg.V_MAX, 0.0, 0.0))
    assert max(abs(q[j] - stand[j]) for j in io.LEG_JOINTS) < 0.05


def test_com_is_the_lipm_solution():
    cmd, dt = (dg.V_MAX, 0.0, 0.0), 0.01        # finer steps see the kernel's 3.75 ms grid
    s = np.arange(2 * T, 4 * T, dt)
    c = np.array([G.com(cmd, x) for x in s])
    acc = (c[2:] - 2 * c[1:-1] + c[:-2]) / dt ** 2
    p = G.zmp(cmd, s[1:-1])
    assert np.abs(acc - G.w ** 2 * (c[1:-1] - p)).max() < 0.1       # m/s^2, out of about 1.2
    assert 0.01 < np.abs(c[:, 1]).max() < 0.025                     # sway: small, but there


@pytest.mark.parametrize("cmd", [(dg.V_MAX, 0.0, 0.0), (0.0, 0.0, 0.0)])
def test_steady_walk_is_periodic_and_mirrored(cmd):
    for t in np.arange(STEADY, STEADY + 2 * T, 0.05):
        a, b = dg.targets(t, cmd), dg.targets(t + T, cmd)
        m = io.mirror(a)
        assert max(abs(m[j] - b[j]) for j in io.LEG_JOINTS) < 5e-3      # next step mirrored (CAD not quite symmetric)
        c = dg.targets(t + 2 * T, cmd)
        assert max(abs(a[j] - c[j]) for j in io.LEG_JOINTS) < 2e-3


def test_planned_knee_near_straight_and_under_no_load_speed():
    cmd, dt = (dg.V_MAX, 0.0, 0.0), 0.01
    ts = np.arange(STEADY, STEADY + 2 * T, dt)
    q = np.array([dg.reference(t, cmd) for t in ts])
    knee = q[:, [3, 9]]
    assert knee.min() > np.radians(12)                                # off the straight-leg singularity
    single = [((t - G.t_lead) % T) > G.ds * T for t in ts]            # one foot loaded
    stance = np.where(q[single][:, 3] < q[single][:, 9], q[single][:, 3], q[single][:, 9])
    assert stance.max() < np.radians(20)                              # human-like stance knee (5-20 deg)
    assert knee.max() > np.radians(40)                                # swing bends it
    w0 = sim_realism.urdf_velocity(dg.gait.URDF, io.LEG_JOINTS)        # catalogue no-load speed
    assert np.all(np.abs(np.gradient(q, dt, axis=0)).max(0) < 0.75 * w0)


def test_swing_foot_clears_and_lands_at_rest():
    cmd, dt = G.clip((dg.V_MAX, 0.0, 0.0)), 0.002
    off, on = (3 + G.ds) * T, 4 * T                                   # left foot: lift-off, touch-down
    fz = np.array([G.plan(cmd, s)[0]["l"][2] for s in np.arange(off, on + dt / 2, dt)])
    assert fz.min() > -1e-3 and fz.max() > 0.012                     # m
    assert max(fz[1], fz[-2]) / dt < 0.02                              # m/s at lift-off and touch-down


def test_command_is_clipped_to_the_envelope():
    vx, vy, wz = G.clip((5.0, -5.0, 5.0))
    assert vx == pytest.approx(dg.V_MAX) and vy == pytest.approx(-G.side_max / T)
    assert wz == pytest.approx(G.turn_max / T)


def test_walks_open_loop_in_the_twin():
    import check_dyngait as cd
    r = cd.rollout({}, (dg.V_MAX, 0.0, 0.0), seconds=5.0)
    assert r["fell"] is None
    assert 0.8 * dg.V_MAX < r["v"][0] < 1.3 * dg.V_MAX

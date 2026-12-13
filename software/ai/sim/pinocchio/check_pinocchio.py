#!/usr/bin/env python3
"""Pinocchio against MuJoCo and against the gait's own statics, on the same CAD URDF (yuhou00_cad.urdf).

    python3 sim/pinocchio/check_pinocchio.py            # report
    python3 sim/pinocchio/check_pinocchio.py --poses 200

At random poses (joints inside their limits, base anywhere, any orientation) it compares total mass, whole-body
CoM, sole poses and Jacobians, the mass matrix and inverse dynamics (RNEA, random v and a) with MuJoCo's
yuhou00.xml model (cad_mjcf: armature, damping and contacts taken out). Then it checks
yuhou00_gait.Model.hold_torques, the hand-written statics behind the servo sag feed-forward, against Pinocchio's
contact statics on one foot, at random poses and along the demo plan. Exit 1 if any error is above its tolerance.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mujoco"))
from yuhou00_pin import JOINTS, SOLES, YuHou00Pin, gait  # noqa: E402
from yuhou00_mjcf import mm  # noqa: E402

TOL = {"mass_g": 1e-3, "com_mm": 1e-3, "sole_mm": 1e-3, "jac": 1e-6, "M": 1e-7, "rnea": 1e-6, "hold_Nm": 1e-4}


def mujoco_model():
    """yuhou00.xml as the bridge builds it, minus what Pinocchio does not model: rotor armature, joint damping,
    contacts and limits."""
    m = mujoco.MjModel.from_xml_string(mm.cad_mjcf(armature=0.0))
    m.dof_damping[:] = 0.0
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    return m


def random_pose(robot, rng):
    lim = {j: gait.LIMIT[j] for j in JOINTS}
    joints = {j: rng.uniform(*lim[j]) for j in JOINTS}
    R = pin.Quaternion(*rng.normal(size=4)).normalized().matrix()
    return robot.q(joints, rng.uniform(-1, 1, 3), R), joints, R


def to_mujoco(robot, m, d, q, v=None, a=None):
    """Same state in MuJoCo. Its free joint takes the base linear velocity in the world frame (Pinocchio: base
    frame), so v_mj = T v and a_mj = T a + (R (w x v_lin), 0); returns T (nv x nv, Pinocchio -> MuJoCo order)."""
    nv = robot.model.nv
    R = pin.Quaternion(q[3:7]).matrix()
    T = np.zeros((nv, nv))
    T[:3, :3], T[3:6, 3:6] = R, np.eye(3)
    d.qpos[:3], d.qpos[3:7] = q[:3], np.r_[q[6], q[3:6]]
    for j, iq, iv in zip(JOINTS, robot.iq, robot.iv):
        jid = m.joint(j).id
        d.qpos[m.jnt_qposadr[jid]] = q[iq]
        T[m.jnt_dofadr[jid], iv] = 1.0
    d.qvel[:] = 0.0 if v is None else T @ v
    mujoco.mj_forward(m, d)                                    # computes qacc: set a after it
    if a is not None:
        d.qacc[:] = T @ a
        d.qacc[:3] += R @ np.cross(v[3:6], v[:3])
    return T


def compare_mujoco(robot, n, rng):
    m = mujoco_model()
    d = mujoco.MjData(m)
    err = dict.fromkeys(("mass_g", "com_mm", "sole_mm", "jac", "M", "rnea"), 0.0)
    err["mass_g"] = abs(m.body_mass.sum() - robot.mass) * 1e3
    nv = robot.model.nv
    for _ in range(n):
        q, _, _ = random_pose(robot, rng)
        v, a = rng.normal(size=nv), rng.normal(size=nv)
        T = to_mujoco(robot, m, d, q)
        err["com_mm"] = max(err["com_mm"], np.abs(d.subtree_com[0] - robot.com(q)).max() * 1e3)
        for s, frame in SOLES.items():
            b = m.body(frame).id
            X = robot.frame_pose(q, frame)
            err["sole_mm"] = max(err["sole_mm"], np.abs(d.xpos[b] - X.translation).max() * 1e3,
                                 np.abs(d.xmat[b].reshape(3, 3) - X.rotation).max() * 1e3)
            jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
            mujoco.mj_jacBody(m, d, jp, jr, b)
            err["jac"] = max(err["jac"], np.abs(np.r_[jp, jr] @ T - robot.frame_jacobian(q, frame)).max())
        Mmj = np.zeros((nv, nv))
        try:
            mujoco.mj_fullM(m, d, Mmj)                          # MuJoCo 4
        except TypeError:
            mujoco.mj_fullM(m, Mmj, d.qM)                       # MuJoCo 3
        err["M"] = max(err["M"], np.abs(T.T @ Mmj @ T - robot.mass_matrix(q)).max())
        to_mujoco(robot, m, d, q, v, a)
        mujoco.mj_inverse(m, d)
        err["rnea"] = max(err["rnea"], np.abs(T.T @ d.qfrc_inverse - robot.rnea(q, v, a)).max())
    return err


def compare_gait(robot, n, rng):
    """Largest |gait hold torque - Pinocchio| (N.m) with all the weight on the left foot: random poses, then every
    single-support instant of the demo plan. Also the largest single-support torque per joint along the plan."""
    worst, peak = 0.0, dict.fromkeys(JOINTS, 0.0)
    for _ in range(n):
        q, joints, R = random_pose(robot, rng)
        ht = gait.MODEL.hold_torques(gait.MODEL.fk(joints), R, {"l": 1.0})
        tau, _ = robot.stance_torques(q, "l")
        worst = max(worst, max(abs(ht[j] - t) for j, t in zip(JOINTS, tau)))
    plan = gait.Plan()
    for t in np.arange(0.0, plan.duration, 0.05):
        com, yaw, feet, upper = plan.sample(t)
        air = [s for s, ft in feet.items() if ft[2] > 1e-6]                 # a swing foot in the air
        if not air:
            continue
        stance = "r" if air[0] == "l" else "l"
        joints, _ = gait.pose(com, yaw, feet, upper, sag=False)
        R = gait.Rz(yaw) @ gait.Rx(-gait.LEAN * (1.0 if stance == "l" else -1.0))
        ht = gait.MODEL.hold_torques(gait.MODEL.fk(joints), R, {stance: 1.0})
        tau, _ = robot.stance_torques(robot.q(joints, base_rot=R), stance)
        worst = max(worst, max(abs(ht[j] - x) for j, x in zip(JOINTS, tau)))
        for j, x in zip(JOINTS, tau):
            peak[j] = max(peak[j], abs(x))
    return worst, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", type=int, default=50, help="random poses per comparison")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    robot = YuHou00Pin()
    print(f"Pinocchio {pin.__version__}: {len(JOINTS)} joints + free base, nq {robot.model.nq}, nv {robot.model.nv}, "
          f"mass {robot.mass * 1e3:.1f} g")
    err = compare_mujoco(robot, args.poses, rng)
    err["hold_Nm"], peak = compare_gait(robot, args.poses, rng)
    print(f"max error over {args.poses} random poses (MuJoCo {mujoco.__version__}) and the demo plan:")
    bad = 0
    for k, e in err.items():
        ok = e <= TOL[k]
        bad += not ok
        print(f"  {k:8s} {e:.2e}  (tol {TOL[k]:.0e})  {'ok' if ok else 'FAIL'}")
    effort = {j: gait.MODEL.joints[j]["effort"] for j in JOINTS}
    print("single-support hold torque along the plan, largest (N.m, % of stall):")
    for j in sorted(peak, key=lambda j: peak[j] / effort[j], reverse=True)[:6]:
        print(f"  {j:18s} {peak[j]:.3f}  {100 * peak[j] / effort[j]:5.1f}%")
    print("result:", "match" if not bad else f"{bad} mismatch(es)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

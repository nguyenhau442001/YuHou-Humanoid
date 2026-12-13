"""YuHou-00 in Pinocchio: the CAD URDF that MuJoCo also loads (yuhou00_cad.urdf, from hardware/mechanical/gen_urdf.py),
for the rigid-body algorithms the servo sizing and the gait lean on: CoM, frame Jacobians, mass matrix, inverse
dynamics (RNEA) and the joint torques that hold a pose still on one foot.

    from yuhou00_pin import YuHou00Pin
    robot = YuHou00Pin()
    q = robot.q({"l_knee": 0.5}, base_rot=np.eye(3))
    robot.com(q), robot.stance_torques(q, "l")

Conventions are Pinocchio's: a free-flyer base, q = (xyz, quaternion x y z w, 20 joints), v = (base linear and
angular velocity in the base_link frame, 20 joint rates). Needs `pip install pin` (the `cad` group of
pyproject.toml); no ROS.
"""
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

REPO = Path(__file__).resolve().parent
while REPO.parent != REPO and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou00_gait as gait  # noqa: E402

JOINTS = gait.JOINTS
SOLES = {"l": "l_sole", "r": "r_sole"}
LWA = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED


class YuHou00Pin:
    def __init__(self, urdf=gait.URDF):
        self.model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        jnt = {j: self.model.joints[self.model.getJointId(j)] for j in JOINTS}
        self.iq = np.array([jnt[j].idx_q for j in JOINTS])          # JOINTS order -> q index
        self.iv = np.array([jnt[j].idx_v for j in JOINTS])          # JOINTS order -> v index

    @property
    def mass(self):
        return pin.computeTotalMass(self.model)

    def q(self, joints=None, base_xyz=(0.0, 0.0, 0.0), base_rot=None):
        """Configuration from a {joint: rad} dict (missing joints at 0) and the base pose in the world."""
        q = pin.neutral(self.model)
        q[:3] = base_xyz
        if base_rot is not None:
            q[3:7] = pin.Quaternion(np.asarray(base_rot, float)).coeffs()       # x y z w
        for j, a in (joints or {}).items():
            q[self.iq[JOINTS.index(j)]] = a
        return q

    def joint_dict(self, x, v_space=True):
        """{joint: value} of a q (v_space=False) or v / torque (v_space=True) vector."""
        idx = self.iv if v_space else self.iq
        return {j: float(x[i]) for j, i in zip(JOINTS, idx)}

    def com(self, q):
        """Whole-body centre of mass in the world (m)."""
        return pin.centerOfMass(self.model, self.data, q).copy()

    def frame_pose(self, q, frame):
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.data.oMf[self.model.getFrameId(frame)].copy()

    def frame_jacobian(self, q, frame):
        """6 x nv Jacobian of a frame (linear, angular), world-aligned axes at the frame origin."""
        return pin.computeFrameJacobian(self.model, self.data, q, self.model.getFrameId(frame), LWA).copy()

    def gravity(self, q):
        """Generalized gravity g(q) = RNEA(q, 0, 0): the forces that hold q still with no support (N.m, N)."""
        return pin.computeGeneralizedGravity(self.model, self.data, q).copy()

    def rnea(self, q, v, a):
        return pin.rnea(self.model, self.data, q, v, a).copy()

    def mass_matrix(self, q):
        M = pin.crba(self.model, self.data, q)
        return np.triu(M) + np.triu(M, 1).T

    def stance_torques(self, q, stance):
        """Joint torques (JOINTS order) that hold q still with all the weight on one sole ("l" or "r").
        Statics with the sole wrench f: g(q) = S^T tau + J^T f. The 6 base rows fix f (single support is
        statically determinate), the joint rows give tau. Also returns f (force, moment at the sole origin)."""
        g = self.gravity(q)
        J = self.frame_jacobian(q, SOLES[stance])
        f = np.linalg.solve(J[:, :6].T, g[:6])
        tau = g - J.T @ f
        return tau[self.iv], f

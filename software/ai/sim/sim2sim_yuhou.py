#!/usr/bin/env python3
"""Sim-to-sim check: the same controller drives the same CAD robot in two independent physics engines, MuJoCo and
Drake, and the walks are compared. Controller: the yuhou_gait trajectory through the position-servo model of the
ROS 2 bridge (torque = kp (target - q) - kv dq, clipped at the URDF stall torque, rotor armature), so any difference
comes from the engines: contact model and solver, integrator, how each reads the same URDF.

Both load hardware/mechanical's yuhou_cad.urdf (MuJoCo through yuhou_mujoco.build_mjcf, Drake through its own URDF
parser, box collisions, friction 1 on the floor). Contacts match yuhou_mujoco: robot <-> floor; the robot's own links
do not collide in Drake (MuJoCo lets the two legs touch, which a straight walk does not use).

    uv sync --group sim2sim && uv run python software/ai/sim/sim2sim_yuhou.py
    uv run python software/ai/sim/sim2sim_yuhou.py --friction 0.6 --mass 1.15   # Drake with other parameters

Exit code 1 if the robot falls in either engine, or the walks differ by more than the tolerances below.
"""
import argparse
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou_mujoco as mm  # noqa: E402
import yuhou_policy_io as io  # noqa: E402

gait = mm.gait
JOINTS = gait.JOINTS
DT = mm.TIMESTEP
FALLEN_Z = 0.6 * (gait.SOLE + gait.ROLL_DOWN + gait.H0)
TOL = {"dx_mm": 15.0, "yaw_deg": 10.0, "leg_rmse_deg": 3.0}     # MuJoCo vs Drake, same parameters
# Drake contact: hydroelastic (a pressure field over the whole sole); point contact gives one box corner per
# foot, on which the robot spins. 5 MPa: a hard printed sole on a floor, about MuJoCo's default 2 ms stiffness.
MODULUS = 5e6


def drake_urdf(friction):
    """yuhou_cad.urdf without visuals (no meshes needed), each collision box with Drake friction."""
    text = Path(gait.URDF).read_text()
    text = re.sub(r"<visual>.*?</visual>", "", text, flags=re.S)
    props = (f'<drake:proximity_properties><drake:compliant_hydroelastic/>'
             f'<drake:hydroelastic_modulus value="{MODULUS}"/><drake:mu_dynamic value="{friction}"/>'
             f'<drake:mu_static value="{friction}"/></drake:proximity_properties></collision>')
    text = text.replace("</collision>", props)
    return re.sub(r"<robot ", '<robot xmlns:drake="http://drake.mit.edu" ', text, count=1)


class DrakeYuHouSim:
    """YuHouSim's interface (reset, set_trajectory, step, base_pose, tilt, joint_positions) on Drake."""

    def __init__(self, friction=1.0, mass_scale=1.0, kv=mm.KV, armature=mm.ARMATURE):
        from pydrake.all import (AddMultibodyPlant, CollisionFilterDeclaration, CoulombFriction, DiagramBuilder,
                                 GeometrySet, HalfSpace, MultibodyPlantConfig, Parser, ProximityProperties,
                                 RigidTransform, Simulator, AddRigidHydroelasticProperties,
                                 AddContactMaterial)
        b = DiagramBuilder()
        plant, sg = AddMultibodyPlant(MultibodyPlantConfig(time_step=DT, contact_model="hydroelastic_with_fallback",
                                                           discrete_contact_approximation="sap"), b)
        model = Parser(plant).AddModelsFromString(drake_urdf(friction), "urdf")[0]
        floor = ProximityProperties()
        AddRigidHydroelasticProperties(floor)            # compliant soles on a rigid floor (compliant x half
        #                                                   space is refused, and Drake falls back to point contact)
        AddContactMaterial(properties=floor, friction=CoulombFriction(friction, friction))
        plant.RegisterCollisionGeometry(plant.world_body(), RigidTransform(), HalfSpace(), "floor", floor)
        self.joints = [plant.GetJointByName(j) for j in JOINTS]
        for j in self.joints:
            plant.AddJointActuator(j.name(), j).set_default_rotor_inertia(armature)
        bodies = [plant.get_body(i) for i in plant.GetBodyIndices(model)]
        plant.Finalize()
        geoms = GeometrySet([g for body in bodies for g in plant.GetCollisionGeometriesForBody(body)])
        sg.collision_filter_manager().Apply(CollisionFilterDeclaration().ExcludeWithin(geoms))
        self.plant, self.diagram = plant, b.Build()
        self.sim = Simulator(self.diagram)
        self.ctx = self.plant.GetMyMutableContextFromRoot(self.sim.get_mutable_context())
        for body in bodies:
            body.SetMass(self.ctx, body.default_mass() * mass_scale)
        self.base = plant.GetBodyByName("base_link")
        self.soles = [plant.GetBodyByName(s) for s in ("l_sole", "r_sole")]
        self.kp = np.array([mm.KP or gait.SERVO_KP[j] for j in JOINTS])
        self.kv = kv
        self.stall = np.array([gait.MODEL.joints[j]["effort"] for j in JOINTS])
        self.u = self.plant.get_actuation_input_port()
        self.traj, self.target = None, np.zeros(len(JOINTS))

    @property
    def time(self):
        return self.sim.get_context().get_time()

    def reset(self, pose=None, clearance=0.001):
        from pydrake.all import RigidTransform
        q = np.array([(pose or {}).get(j, 0.0) for j in JOINTS])
        for j, v in zip(self.joints, q):
            j.set_angle(self.ctx, v)
        self.plant.SetFreeBodyPose(self.ctx, self.base, RigidTransform())
        low = min(self.plant.EvalBodyPoseInWorld(self.ctx, s).translation()[2] for s in self.soles)
        self.plant.SetFreeBodyPose(self.ctx, self.base, RigidTransform([0, 0, -low + clearance]))
        self.target, self.traj = q.copy(), None

    def set_trajectory(self, joint_names, times, positions):
        self.q_from = self.current_target().copy()
        self.traj = mm.Trajectory(self.time, times, positions, self.time)

    def current_target(self):
        return self.traj.sample(self.time, self.q_from) if self.traj is not None else self.target

    def set_target(self, q):
        self.traj, self.target = None, np.asarray(q, float).copy()

    def sense(self):
        """Gravity direction and angular rate in imu_link, joint angles and rates."""
        imu = self.plant.GetBodyByName("imu_link")
        R = self.plant.EvalBodyPoseInWorld(self.ctx, imu).rotation().matrix()
        w = self.plant.EvalBodySpatialVelocityInWorld(self.ctx, imu).rotational()
        dq = np.array([j.get_angular_rate(self.ctx) for j in self.joints])
        return R.T @ [0, 0, -1.0], R.T @ w, self.joint_positions(), dq

    def joint_positions(self):
        return np.array([j.get_angle(self.ctx) for j in self.joints])

    def step(self, n=1):
        for _ in range(n):
            q = self.joint_positions()
            dq = np.array([j.get_angular_rate(self.ctx) for j in self.joints])
            tau = np.clip(self.kp * (self.current_target() - q) - self.kv * dq, -self.stall, self.stall)
            self.u.FixValue(self.ctx, tau)
            self.sim.AdvanceTo(self.time + DT)

    def base_pose(self):
        X = self.plant.EvalBodyPoseInWorld(self.ctx, self.base)
        w, x, y, z = X.rotation().ToQuaternion().wxyz()
        return X.translation().copy(), np.array([w, x, y, z])

    def tilt(self):
        zz = self.plant.EvalBodyPoseInWorld(self.ctx, self.base).rotation().matrix()[2, 2]
        return math.acos(min(max(zz, -1.0), 1.0))


def sense(sim):
    if isinstance(sim, DrakeYuHouSim):
        return sim.sense()
    R = sim.data.site_xmat[sim.model.site("imu").id].reshape(3, 3)
    return R.T @ [0, 0, -1.0], sim.imu()[1], sim.joint_positions(), sim.joint_velocities()


class PolicyDriver:
    """A trained policy (ONNX, 47-dim phase observation, 12 residual leg actions) at 50 Hz, observation and action
    mapping as yuhou_rl_env builds them, so it runs on any sim that `sense` reads."""

    def __init__(self, onnx_path, command=(io.V_REF, 0.0, 0.0), residual=True):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path))
        self.inp = self.sess.get_inputs()[0].name
        self.map = io.ActionMap(io.ACTION_SCALE, io.ACTION_FILTER, residual)
        self.command = np.asarray(command, float)
        self.leg = [JOINTS.index(j) for j in io.LEG_JOINTS]
        self.prev = np.zeros(12)

    def start_pose(self):
        return dict(zip(JOINTS, self.map.q_nominal))

    def __call__(self, t, gravity, gyro, q, dq):
        obs = np.concatenate([gravity, gyro, q[self.leg] - self.map.q_nominal[self.leg], dq[self.leg], self.prev,
                              self.command, io.phase_vec(t)]).astype(np.float32)
        a = self.sess.run(None, {self.inp: obs[None]})[0][0]
        self.prev = np.asarray(a[:12], float)
        return self.map(a, t, self.command)


def walk_policy(sim, driver, seconds=10.0, every=10, push=None):
    """The policy from its standing pose for `seconds` (the training episode length); push = (t, impulse N s,
    angle deg) applies a 50 ms horizontal push on base_link (MuJoCo only)."""
    sim.reset(driver.start_pose())
    driver.map.reset()
    driver.prev[:] = 0.0
    start = sim.base_pose()[0]
    q, xyz, tilt, fell, target = [], [], 0.0, None, None
    decim = int(round(io.CONTROL_DT / DT))
    for i in range(int(seconds / DT)):
        t = i * DT
        if i % decim == 0:
            target = driver(t, *sense(sim))
            sim.set_target(target)
        if push and abs(t - push[0]) < 1e-9:
            sim.data.xfrc_applied[sim.base, :3] = push[1] / 0.05 * np.array(
                [math.cos(math.radians(push[2])), math.sin(math.radians(push[2])), 0.0])
        if push and abs(t - push[0] - 0.05) < 1e-9:
            sim.data.xfrc_applied[sim.base, :3] = 0.0
        sim.step()
        if i % every == 0:
            p = sim.base_pose()[0]
            q.append(sim.joint_positions())
            xyz.append(p)
            tilt = max(tilt, sim.tilt())
            if fell is None and (p[2] < FALLEN_Z or sim.tilt() > math.radians(45)):
                fell = t
    p, (w, x, y, z) = sim.base_pose()
    return {"fell": fell, "dx": p[0] - start[0], "dy": p[1] - start[1],
            "yaw": math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))),
            "tilt": math.degrees(tilt), "q": np.array(q), "xyz": np.array(xyz), "wall": 0.0}


def walk(sim, start_delay=2.0, settle=1.0, every=10):
    """check_mujoco.run's protocol: settle, send the gait, follow it to the end. Samples every `every` steps."""
    sim.reset()
    sim.step(int(settle / DT))
    times, positions = gait.trajectory_points(50.0, start_delay)
    sim.set_trajectory(JOINTS, times, positions)
    start = sim.base_pose()[0]
    q, xyz, tilt, fell, t0 = [], [], 0.0, None, time.perf_counter()
    for i in range(int((start_delay + gait.T_END + 1.0) / DT)):
        sim.step()
        if i % every == 0:
            p = sim.base_pose()[0]
            q.append(sim.joint_positions())
            xyz.append(p)
            tilt = max(tilt, sim.tilt())
            if fell is None and (p[2] < FALLEN_Z or sim.tilt() > math.radians(45)):
                fell = sim.time
    p, (w, x, y, z) = sim.base_pose()
    return {"fell": fell, "dx": p[0] - start[0], "dy": p[1] - start[1],
            "yaw": math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))),
            "tilt": math.degrees(tilt), "q": np.array(q), "xyz": np.array(xyz),
            "wall": time.perf_counter() - t0}


def compare(a, b):
    legs = [JOINTS.index(j) for j in JOINTS if any(k in j for k in ("hip", "knee", "ankle"))]
    n = min(len(a["q"]), len(b["q"]))
    err = np.degrees(a["q"][:n, legs] - b["q"][:n, legs])
    return {"dx_mm": abs(a["dx"] - b["dx"]) * 1e3, "yaw_deg": abs(a["yaw"] - b["yaw"]),
            "leg_rmse_deg": float(np.sqrt((err ** 2).mean())),
            "base_rmse_mm": float(np.sqrt(((a["xyz"][:n] - b["xyz"][:n]) ** 2).sum(1).mean()) * 1e3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--friction", type=float, default=1.0, help="Drake floor and foot friction")
    ap.add_argument("--mass", type=float, default=1.0, help="Drake link mass scale")
    ap.add_argument("--policy", type=Path, help="a trained ONNX policy instead of the gait (47-dim, residual)")
    a = ap.parse_args()
    sims = {"MuJoCo": mm.YuHouSim(mm.cad_mjcf()), "Drake": DrakeYuHouSim(a.friction, a.mass)}
    runs = {n: walk_policy(s, PolicyDriver(a.policy)) if a.policy else walk(s) for n, s in sims.items()}
    for name, r in runs.items():
        fell = "no" if r["fell"] is None else f"at {r['fell']:.1f} s"
        print(f"{name:7s} fell: {fell}, walked "
              f"{r['dx'] * 1e3:.0f} mm, {r['dy'] * 1e3:+.0f} mm sideways, heading {r['yaw']:+.1f} deg, "
              f"max tilt {r['tilt']:.1f} deg ({r['wall']:.0f} s wall)")
    c = compare(runs["MuJoCo"], runs["Drake"])
    same = a.friction == 1.0 and a.mass == 1.0
    print("difference: " + ", ".join(f"{k} {v:.1f}" + (f" (tol {TOL[k]})" if same and k in TOL else "")
                                     for k, v in c.items()))
    bad = any(r["fell"] is not None for r in runs.values()) or (same and any(c[k] > TOL[k] for k in TOL))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

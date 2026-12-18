#!/usr/bin/env python3
"""Robot model (block 1 of the RL pipeline): the MuJoCo twin generated from the CAD (yuhou_mujoco.cad_mjcf, from
yuhou_cad.urdf: masses, inertias, joint limits, servo torque), one robot or n robots in one scene, and the ids,
nominal pose and heights the env reads it by. A mixin of yuhou_rl_env.YuHouEnv."""
import mujoco
import numpy as np

import yuhou_gait as gait
import yuhou_mujoco as mm
import yuhou_policy_io as io

LEG_JOINTS, ARM_JOINTS, NECK_JOINTS = io.LEG_JOINTS, io.ARM_JOINTS, io.NECK_JOINTS


def build_yuhou_model():
    """YuHou MuJoCo model: the twin generated from the CAD (yuhou_cad.urdf)."""
    xml = mm.cad_mjcf()
    return mujoco.MjModel.from_xml_string(xml), xml


def build_scene_model(n, spacing=1.0):
    """n YuHou robots (names r<k>_...) on one floor, a grid `spacing` m apart."""
    xml = mm.cad_mjcf()
    scene = mujoco.MjSpec.from_string(xml)
    scene.delete(scene.body("base_link"))
    cols = int(np.ceil(np.sqrt(n)))
    for k in range(n):
        robot = mujoco.MjSpec.from_string(xml)
        robot.delete(robot.geom("floor"))
        scene.worldbody.add_frame(pos=[(k % cols) * spacing, (k // cols) * spacing, 0.0]).attach_body(
            robot.body("base_link"), f"r{k}_", "")
    return scene.compile()


class RobotModel:
    def _bind_model(self):
        """Ids of this robot's joints, actuators, bodies and sensors (prefix: its names in a scene), its nominal
        pose and heights, and the model values domain randomization restores."""
        m, P = self.model, self.prefix
        base_jnt = m.joint(P + "floating_base").id
        self.qa, self.va = int(m.jnt_qposadr[base_jnt]), int(m.jnt_dofadr[base_jnt])
        self.origin = m.qpos0[self.qa:self.qa + 3].copy()             # spawn position in the scene
        self.base_id = m.body(P + "base_link").id
        self.sole_ids = [m.body(P + s).id for s in ("l_sole", "r_sole")]
        self.all_joint_qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in gait.JOINTS])
        self.leg_joint_qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in LEG_JOINTS])
        self.leg_joint_dadr = np.array([m.jnt_dofadr[m.joint(P + j).id] for j in LEG_JOINTS])
        self.leg_act_ids = np.array([m.actuator(P + j).id for j in LEG_JOINTS])
        self.arm_6_act_ids = np.array([m.actuator(P + j).id for j in ARM_JOINTS])
        self.neck_act_ids = np.array([m.actuator(P + j).id for j in NECK_JOINTS])
        self.obs_arm_joint_qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in io.OBS_ARM_JOINTS])
        self.all_act_ids = np.array([m.actuator(P + j).id for j in gait.JOINTS])
        self.imu_site = m.site(P + "imu").id
        self.imu_sens = {n: slice(m.sensor_adr[m.sensor(P + n).id], m.sensor_adr[m.sensor(P + n).id] + 3)
                         for n in ("imu_acc", "imu_gyro")}
        self.hip_roll_act = self.leg_act_ids[list(io.HIP_ROLL)]

        # Floor geom ID for friction randomization
        try:
            self.floor_geom_id = m.geom("floor").id
            self.default_friction = float(m.geom_friction[self.floor_geom_id, 0])
        except Exception:
            self.floor_geom_id = None
            self.default_friction = 1.0

        # Nominal stand pose: the gait's start pose, CoM between the feet
        self.q_nominal = self.action_map.q_nominal.copy()

        self.leg_q_nominal = np.array([self.q_nominal[gait.JOINTS.index(j)] for j in LEG_JOINTS])
        self.arm_q_nominal = np.array([self.q_nominal[gait.JOINTS.index(j)] for j in ARM_JOINTS])
        self.neck_q_nominal = np.array([self.q_nominal[gait.JOINTS.index(j)] for j in NECK_JOINTS])
        self.nominal_height = gait.SOLE + gait.ROLL_DOWN + gait.H0   # pelvis above the floor
        self.fall_height = 0.6 * self.nominal_height

        # Physics baseline snapshots for domain randomization
        self.orig_gravity = self.model.opt.gravity.copy()
        self.orig_mass = float(self.model.body_mass[self.base_id])
        self.orig_forcerange = self.model.actuator_forcerange.copy()

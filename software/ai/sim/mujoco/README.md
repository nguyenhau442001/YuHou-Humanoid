# YuHou-00 in MuJoCo — physics on the robot generated from the CAD

One robot description: `software/ros2/src/humanoid_description/urdf/yuhou00_cad.urdf`, written by
`hardware/mechanical/gen_urdf.py` from the printable CAD (joint axes where the parts put them, joint limits the
parts are checked for, every link's mass, CoM and inertia from its solids, servo ratings from `hardware.py`).
MuJoCo, the gait, RViz2, MoveIt, the RL environment and the firmware joint table are all built from it.

```text
hardware/mechanical (CAD) ──gen_urdf.py──▶ yuhou00_cad.urdf ──yuhou00_mujoco.cad_mjcf()──▶ yuhou00.xml / bridge / RL env
                                                  │
                                                  └──▶ yuhou00_gait.py (leg geometry, masses) ──JointTrajectory──▶ MuJoCo
```

| Component | Model |
| --- | --- |
| Kinematics, limits, inertials | `yuhou00_cad.urdf` (1083 g, hip pitch axes 137 mm above the floor) |
| Collision | Each link's bounding box (group 0); legs collide with the floor and with each other |
| Servo | `τ = kp (q* − q) − kv q̇`, clipped at the URDF effort (catalogue stall torque); `kp` = `yuhou00_gait.SERVO_KP` = 6 N·m/rad, `kv` = 0.03, armature 2e-5 kg·m² |
| IMU | Site on `imu_link` (MPU6050 on deck 1): accelerometer, gyro, orientation |
| Camera | `head_camera` on `camera_link` (camera mount on the head, 15° down) |
| Trajectories | Linear interpolation like `joint_trajectory_controller`; stamp 0 executes immediately |

The gait (`yuhou00_gait.py`) plans on the same URDF: the pelvis is placed by whole-body IK so the CoM of the CAD masses
sits over the stance foot, the pelvis rolls toward the loaded foot (`LEAN`) to unload the stance hip roll, and each
command carries the static servo sag (hold torque / `SERVO_KP`, ×`SAG_FF`).

## Running

```zsh
python3 sim/mujoco/yuhou00_mjcf.py            # regenerate yuhou00.xml after gen_urdf.py changed the URDF (--check in CI)
python3 sim/mujoco/check_mujoco.py          # headless demo: fell or not, distance, heading, servo loads -> servo_loads.csv
python3 sim/mujoco/servo_sizing.py --check  # leg servos: needed torque (x2.5, today and +110 g) vs stall, exit 1 if short
mjpython sim/mujoco/yuhou00_viewer.py --physics
python3 sim/mujoco/yuhou00_viewer.py --png yuhou00.png
mjpython sim/mujoco/yuhou00_drive.py       # drive it: gamepad (hold LB / L1, pip install pysdl2 pysdl2-dll) or arrows, X stop
python3 sim/mujoco/yuhou00_drive.py --check  # headless: walk 6 s on the reference gait (--model p.onnx: a policy)

conda activate ros2_jazzy && source .mac/install/setup.zsh
ros2 launch humanoid_description yuhou00_mujoco.launch.py gait:=true      # physics + RViz2 + demo gait
ros2 launch humanoid_description yuhou00_view.launch.py                   # kinematic playback, no physics
```

`yuhou00.xml` runs with `pip install mujoco` alone (no ROS, no xacro).

## Results on the CAD robot (MuJoCo 4.0, 1 ms step)

`check_mujoco.py`: no fall, 170 mm forward, heading +63° (target +60°), max tilt 15° (the planned 11.5° pelvis roll
plus servo sag). Loads (99th percentile of stall): knee 76 %, hip roll 51 %, ankle roll 33 %; knee and hip roll spend
most of the demo above 1/3 stall, see `docs/engineering/torque_validation.md`.

The same open-loop trajectory was also run against servo and floor variations (not in CI):

| Variation | Result |
| --- | --- |
| 50 Hz servo frame + 15 ms delay | walks |
| Robot mass ±10 % (gait planned on the nominal mass) | walks |
| Servo stiffness 5 or 8 N·m/rad (gait assumes 6) | walks |
| Floor friction 0.42 | walks |
| Servo deadband ±0.25° | walks |
| Floor friction 0.35 | falls |
| Servo deadband ±0.5° | falls |

There is no feedback in this gait. Measure deadband, stiffness and stall on the P0 bench before trusting it on the
real robot, and keep a TPU sole for friction.

## YuHou-01, the human-size model (simulation only)

`yuhou01_mjcf.py` holds the spec of YuHou-01 (1.74 m, about 48 kg, 23 joints) and writes `yuhou01.xml`: segment heights of a
1.74 m adult, a mass budget per link and actuators assumed from the RobStride datasheets (RS04 at hip roll and pitch,
knee and waist, RS03 at hip yaw, ankle and shoulder, RS02 at the arm and neck). There is no CAD for it yet.

```zsh
python3 sim/mujoco/yuhou01_mjcf.py            # regenerate yuhou01.xml (--check in CI)
python3 sim/mujoco/check_yuhou01.py           # mass, height, stand and squat torques against rated and peak
```

`check_yuhou01.py` today: 47.5 kg, 1.740 m. Standing (knees 10°) every joint stays under 20 % of its rated torque. In a
60° squat the knees need 44 Nm, 1.09 × the RS04 rated torque and 0.36 × its peak: the knee is the joint to watch.

Rev.B (`yuhou01b_mjcf.py`, `yuhou01b.xml`) is the athletic redesign at the same height: 7.4 heads, 478 mm shoulders, a 2:1
knee linkage, a modular shell that clears 18 test poses (`clearance_yuhou01.py --rev b`). See
`docs/engineering/yuhou01_revb.md`. `check_yuhou01.py --rev b` and `render_yuhou01.py --rev b` work on it.

`statics_yuhou01.py` gives the joint loads of a one-foot stance (CoM over the stance foot) with an optional sideways
acceleration; `clearance_yuhou01.py --sweep --random N` sweeps each joint alone and samples random poses. Their Rev.B
results and the Rev.C plan are in `docs/engineering/yuhou01_revc_proposal.md`.

Rev.C Phase 1 (`yuhou01c_mjcf.py`, `yuhou01c.xml`): new hip (RS04 + 2:1 belt hip roll, 200 mm hip spacing, real-size
actuator envelopes) and a two-RS03 parallel ankle (`ankle_linkage.py`). `phase1_yuhou01c.py` sizes the hip transmission,
the pelvis beam and the cable loops; `clearance_yuhou01.py --rev c --sweep --envelopes` checks the workspace. Results:
`docs/engineering/yuhou01_revc_phase1.md`.
`thermal_yuhou01c.py` turns the RS04 datasheet ratings into a heat-path requirement for the hip roll and checks two
pelvis designs against it (unvalidated model); `ankle_linkage.limit_ankle_torque()` is the ankle guard a balance
controller calls.

Rev.C Phase 2 (`yuhou01c2_mjcf.py`, `yuhou01c2.xml`): 1,750 mm arm span, 2-DoF wrist on two RS00, five-finger hand with six
actuators. `reach_yuhou01.py` (inverse-kinematics reachability and workspace), `hand_rig.py` (power grasp and pinch on a
fixed palm) and `phase2_yuhou01c.py` (arm actuator sizing, lower-body effect). Results:
`docs/engineering/yuhou01_revc_phase2.md`.

RL-ready twin: `yuhou01c2.xml` carries a pelvis IMU (`imu_quat`, `imu_gyro`, `imu_acc`, `imu_linvel`), sole touch
sensors (`l_foot_touch`, `r_foot_touch`) and a `home` keyframe (knees bent 0.5 rad, soles on the floor).
`yuhou01c2_loco_mjcf.py` derives `yuhou01c2_loco.xml` from it with the finger joints removed (hands rigid, same mass),
for locomotion RL: about 1.7x faster to step, and it loads in MJX.


Webcam imitation on Rev.C2 (no ROS, run from a terminal on the Mac): `yuhou_webcam.py` feeds MediaPipe Pose and Hands
through `yuhou_retarget.py` (6-DoF arms, waist, neck) and `yuhou_hand_retarget.py` (five fingers, six actuators per hand)
in `humanoid_perception/scripts`, and poses `yuhou01c2.xml` kinematically (legs at zero) beside the selfie view. On exit
it prints the frame rate and the latency of each stage.

```bash
python3 -m pip install "mediapipe==0.10.*" mujoco opencv-python
python3 sim/mujoco/yuhou_webcam.py                    # q quits; --pose-model lite, --no-hands, --no-mirror
python3 sim/mujoco/yuhou_webcam.py --source clip.mp4 --seconds 20 --headless       # benchmark
python3 sim/mujoco/yuhou_webcam.py --record wave --seconds 20   # takes/wave.npz
python3 sim/mujoco/yuhou_webcam.py --replay wave --headless      # no camera, no MediaPipe
```

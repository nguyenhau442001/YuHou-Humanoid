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

## Webcam imitation

Webcam imitation (no ROS, run from a terminal on the Mac): `yuhou_webcam.py` feeds MediaPipe Pose through
`pose_retarget.py` in `humanoid_perception/scripts` (shoulder pitch and roll, elbow, neck yaw, head pitch; the same
retarget as `pose_imitation_node.py`) and poses `yuhou00.xml` kinematically (legs at zero) beside the selfie view. On
exit it prints the frame rate and the latency of each stage.

```bash
python3 -m pip install "mediapipe==0.10.*" mujoco opencv-python
python3 sim/mujoco/yuhou_webcam.py                    # q quits; --pose-model lite, --no-mirror
python3 sim/mujoco/yuhou_webcam.py --source clip.mp4 --seconds 20 --headless       # benchmark
python3 sim/mujoco/yuhou_webcam.py --record wave --seconds 20   # takes/wave.npz
python3 sim/mujoco/yuhou_webcam.py --replay wave --headless      # no camera, no MediaPipe
```

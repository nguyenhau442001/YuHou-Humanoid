# YuHou-00 in Pinocchio — rigid-body dynamics on the robot generated from the CAD

Pinocchio loads the same `yuhou00_cad.urdf` as MuJoCo (written by `hardware/mechanical/gen_urdf.py`), with a free-flyer
base. It is not a second simulator (no contacts, no stepping): it gives the analytic quantities that the gait, the
servo sizing and later model-based control need, and checks them against MuJoCo.

```text
yuhou00_cad.urdf ──yuhou00_mujoco.cad_mjcf()──▶ MuJoCo (physics, sensors, servos)
        │
        └──yuhou00_pin.YuHou00Pin──▶ Pinocchio: CoM, Jacobians, mass matrix, RNEA, one-foot statics
```

| `YuHou00Pin` | What it returns |
| --- | --- |
| `q(joints, base_xyz, base_rot)` | configuration from a `{joint: rad}` dict and the base pose |
| `com(q)`, `mass` | whole-body CoM in the world, total mass |
| `frame_pose(q, f)`, `frame_jacobian(q, f)` | pose and 6×26 Jacobian of any frame (`l_sole`, `imu_link`, ...) |
| `mass_matrix(q)`, `gravity(q)`, `rnea(q, v, a)` | joint-space dynamics, inverse dynamics |
| `stance_torques(q, "l")` | joint torques that hold `q` still with all the weight on one sole, and the sole wrench |

## Running

```zsh
python3 sim/pinocchio/check_pinocchio.py              # Pinocchio vs MuJoCo vs the gait's statics; exit 1 on a mismatch
python3 -m pytest src/humanoid_control/test/test_yuhou00_pinocchio.py
```

Needs `pip install pin mujoco` (both in `uv sync`); no ROS.

## Results (Pinocchio 4.1, MuJoCo 4.1, 50 random poses)

| Compared with MuJoCo | Largest error |
| --- | --- |
| Total mass, whole-body CoM, sole poses | < 1e-9 g / mm |
| Sole Jacobians | 1e-15 |
| Mass matrix (armature taken out) | 1.4e-9 |
| Inverse dynamics, random v and a (damping, contacts taken out) | 7e-9 |

`yuhou00_gait.Model.hold_torques`, the hand-written statics behind the servo sag feed-forward, equals Pinocchio's
one-foot statics to 3e-15 N·m at random poses and at the 413 single-support instants of the demo plan. Largest
single-support hold torque along the plan: knee 0.72 N·m (33 % of the DS3225 stall), hip roll 0.56 N·m (28 %).

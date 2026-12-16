# Mass budget

The single mass model for YuHou-00: the robot generated from the printable CAD. `hardware/mechanical/gen_urdf.py`
weighs every component once (`audit.weigh`: printed parts with their print recipe, servos with a horn and screw
allowance, boards, battery, shell, TPU soles, wiring) and writes both `yuhou00_cad.urdf` (what MuJoCo, the gait and the
firmware use) and `docs/engineering/cad_mass.json` (what this page shows).

Tables between `gen:` markers are written by `python docs/engineering/gen_docs.py` from those sources. Do not edit
them by hand; CI fails if they drift.

<!-- gen:stamp -->
Generated from `docs/engineering/cad_mass.json`, `software/ros2/src/humanoid_description/urdf/yuhou00_cad.urdf`, `software/ai/sim/mujoco/servo_loads.csv`, `software/ros2/src/humanoid_control/scripts/yuhou00_gait.py`, `hardware/mechanical/hardware.py`, `docs/engineering/bom_aplus.csv` · source hash `4de53408d6e5`
<!-- /gen:stamp -->

## Current configuration

<!-- gen:summary -->
| Quantity | Value |
| --- | ---: |
| Total | **1790 g** |
| Height (floor to the top of the head) | 570 mm |
| CoM above the floor (straight legs) | 252 mm |
| CoM x / y from the middle of the hip points | 0.5 / -0.1 mm |
| Whole-body inertia about CoM (roll, pitch, yaw) | 50.70 / 47.74 / 3.85 ×10⁻³ kg·m² |
| LIPM time constant √(z/g) | 160 ms |
<!-- /gen:summary -->

Mass figures that still appear in older documents describe robots that will not be built:

| Figure | What it was |
| --- | --- |
| 536 g | the old simulation box model (`mass:=sim`), 303 mm tall, retired |
| 677 g | the Design C Blender shell on the old 303 mm skeleton (`design/blender`), retired as a mass source |

## By group

<!-- gen:groups -->
| Group | g | Share |
| --- | ---: | ---: |
| Printed frame | 781.1 | 44% |
| Servos (with horn and screw allowance) | 755.6 | 42% |
| Electronics and sensors | 95.5 | 5% |
| TPU soles | 68.2 | 4% |
| Battery 2S | 57.0 | 3% |
| Wiring | 30.0 | 2% |
| Metal parts | 2.7 | 0% |
<!-- /gen:groups -->

## Per link

CoM in the link frame, inertia about the link CoM (diagonal shown; the full tensor is in `yuhou00_cad.urdf`). Right
side mirrors left.

<!-- gen:links -->
| Link | g | CoM x / y / z (mm) | Ixx / Iyy / Izz (g·mm²) |
| --- | ---: | ---: | ---: |
| `base_link` | 457.0 | -1.8 / -0.5 / 130.3 | 1,123,750 / 898,651 / 533,823 |
| `neck_yaw_link` | 18.1 | -4.5 / -1.7 / -1.2 | 1,632 / 1,711 / 2,331 |
| `head_pitch_link` | 30.9 | 16.3 / 0.0 / 17.2 | 12,333 / 14,134 / 15,405 |
| `l_shoulder_pitch_link` | 19.4 | -3.3 / -2.4 / -16.5 | 2,830 / 3,057 / 2,108 |
| `l_shoulder_roll_link` | 24.1 | 6.0 / 2.6 / -52.5 | 10,092 / 10,737 / 3,021 |
| `l_elbow_link` | 14.4 | 0.0 / 0.0 / -39.1 | 11,826 / 9,320 / 3,073 |
| `l_hip_yaw_link` | 18.8 | 5.2 / 0.0 / 19.8 | 3,993 / 9,956 / 9,256 |
| `l_hip_roll_link` | 165.9 | 1.8 / 6.7 / -19.2 | 108,308 / 94,696 / 42,333 |
| `l_hip_pitch_link` | 119.0 | -2.8 / 1.0 / -91.7 | 136,817 / 117,343 / 34,730 |
| `l_knee_link` | 37.6 | 6.5 / 5.2 / -56.9 | 67,427 / 49,497 / 24,293 |
| `l_ankle_pitch_link` | 168.1 | 1.7 / 6.7 / -10.5 | 116,330 / 102,466 / 42,794 |
| `l_ankle_roll_link` | 74.9 | 0.0 / 17.1 / -24.7 | 41,205 / 86,001 / 120,713 |
<!-- /gen:links -->

## Assumptions to check on the bench

- Printed parts: the wall and infill recipe per part group in `hardware/mechanical/audit.py` (`printed_g`). Weigh
  the first prints and correct the recipe if a part differs by more than 10% (test T8 in `mechanical_verification.md`).
- Servos carry a hardware allowance (3 g per leg servo, 1.5 g per arm and neck servo).
- Wiring is a flat 30 g allowance in the pelvis.

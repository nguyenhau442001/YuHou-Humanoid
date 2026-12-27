# Mass budget

The single mass model for YuHou: the robot generated from the printable CAD. `hardware/mechanical/gen_urdf.py`
weighs every component once (`audit.weigh`: printed parts with their print recipe, servos with a horn and screw
allowance, boards, battery, shell, TPU soles, wiring) and writes both `yuhou_cad.urdf` (what MuJoCo, the gait and the
firmware use) and `docs/engineering/cad_mass.json` (what this page shows).

Tables between `gen:` markers are written by `python docs/engineering/gen_docs.py` from those sources. Do not edit
them by hand; CI fails if they drift.

<!-- gen:stamp -->
Generated from `docs/engineering/cad_mass.json`, `software/ros2/src/humanoid_description/urdf/yuhou_cad.urdf`, `software/ai/sim/mujoco/servo_loads.csv`, `software/ros2/src/humanoid_control/scripts/yuhou_gait.py`, `hardware/mechanical/hardware.py`, `docs/engineering/bom_aplus.csv` · source hash `e89a04c015db`
<!-- /gen:stamp -->

## Current configuration

<!-- gen:summary -->
| Quantity | Value |
| --- | ---: |
| Total | **2047 g** |
| Height (floor to the top of the head) | 584 mm |
| CoM above the floor (straight legs) | 250 mm |
| CoM x / y from the middle of the hip points | -0.3 / -0.1 mm |
| Whole-body inertia about CoM (roll, pitch, yaw) | 63.77 / 60.54 / 5.15 ×10⁻³ kg·m² |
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
| Printed frame | 876.4 | 43% |
| Servos (with horn and screw allowance) | 848.8 | 41% |
| TPU soles | 121.0 | 6% |
| Electronics and sensors | 95.5 | 5% |
| Battery 2S | 57.0 | 3% |
| Wiring | 30.0 | 1% |
| Metal parts | 18.7 | 1% |
<!-- /gen:groups -->

## Per link

CoM in the link frame, inertia about the link CoM (diagonal shown; the full tensor is in `yuhou_cad.urdf`). Right
side mirrors left.

<!-- gen:links -->
| Link | g | CoM x / y / z (mm) | Ixx / Iyy / Izz (g·mm²) |
| --- | ---: | ---: | ---: |
| `base_link` | 577.9 | -4.1 / -0.4 / 130.5 | 1,674,168 / 1,345,940 / 710,539 |
| `neck_yaw_link` | 18.0 | -4.5 / -1.7 / -1.2 | 1,616 / 1,692 / 2,308 |
| `head_pitch_link` | 30.9 | 16.3 / 0.0 / 17.2 | 12,333 / 14,134 / 15,405 |
| `l_shoulder_pitch_link` | 19.1 | -3.3 / -2.4 / -16.5 | 2,780 / 3,016 / 2,064 |
| `l_shoulder_roll_link` | 23.9 | 6.0 / 2.6 / -52.4 | 10,027 / 10,663 / 2,988 |
| `l_elbow_link` | 14.2 | 0.0 / 0.0 / -39.1 | 11,780 / 9,281 / 3,057 |
| `l_hip_yaw_link` | 28.5 | 3.3 / 0.0 / 24.1 | 6,151 / 12,179 / 11,704 |
| `l_hip_roll_link` | 165.6 | 1.8 / 6.7 / -19.2 | 107,923 / 94,371 / 42,177 |
| `l_hip_pitch_link` | 118.8 | -2.8 / 1.0 / -91.7 | 136,241 / 116,821 / 34,589 |
| `l_knee_link` | 37.6 | 6.5 / 5.2 / -56.9 | 67,427 / 49,497 / 24,293 |
| `l_ankle_pitch_link` | 168.6 | 1.7 / 6.7 / -10.5 | 116,111 / 102,310 / 42,856 |
| `l_ankle_roll_link` | 134.0 | 0.0 / 24.4 / -25.1 | 102,449 / 320,696 / 415,383 |
<!-- /gen:links -->

## Assumptions to check on the bench

- Printed parts: the wall and infill recipe per part group in `hardware/mechanical/audit.py` (`printed_g`). Weigh
  the first prints and correct the recipe if a part differs by more than 10% (test T8 in `mechanical_verification.md`).
- Servos carry a hardware allowance (3 g per leg servo, 1.5 g per arm and neck servo).
- Wiring is a flat 30 g allowance in the pelvis.

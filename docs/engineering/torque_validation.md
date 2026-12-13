# Torque validation

Which servos are loaded, how hard, and against which limit. Tables between `gen:` markers are written by
`python docs/engineering/gen_docs.py`; CI fails if they drift from the sources.

<!-- gen:stamp -->
Generated from `docs/engineering/cad_mass.json`, `software/ros2/src/humanoid_description/urdf/yuhou00_cad.urdf`, `software/ai/sim/mujoco/servo_loads.csv`, `software/ros2/src/humanoid_control/scripts/yuhou00_gait.py`, `hardware/mechanical/hardware.py`, `docs/engineering/bom_aplus.csv` · source hash `1c9c2de99a32`
<!-- /gen:stamp -->

## Which number to compare with which limit

Two different limits, two different questions:

| Load | Compared with | Question it answers |
| --- | --- | --- |
| Peak (MuJoCo p99) | **stall torque** | Can the servo push through the worst moments at all? |
| RMS over the gait | **continuous limit = 1/3 stall** | Will it overheat over a long run? |
| Static worst case | continuous limit | Can it hold the pose indefinitely? |

1/3 stall is this project's design rule for continuous load, not a manufacturer rating. TowerPro does not
publish one for the MG92B, which is why P0 measures it.

Comparing p99 peaks against the continuous limit (an earlier review did) makes every leg servo look like it
fails. That pairing is wrong; peaks are short by definition.

## Leg servos on the CAD robot

MuJoCo (`sim/mujoco/check_mujoco.py`) runs the demo gait on the robot generated from the CAD (`yuhou00_cad.urdf`,
the same masses as `mass_budget.md`), so peaks and RMS are measured on the robot that will be printed, not scaled.
Static loads come from the gait's planned poses on the same URDF.

<!-- gen:legs -->
MuJoCo on the CAD robot (1737 g), the demo gait (53.5 s). Static worst is the larger of the left and right joint over two planned poses: the gait's start pose and halfway through a swing on one foot.

| Joint | Servo | Stall kg·cm | Peak p99 (/ stall) | RMS (/ continuous) | Time above continuous | Static worst (/ continuous) | Flag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `l_hip_yaw` | MG90S | 2.20 | 0.61 (28%) | 0.23 (31%) | 0% | 0.16 (22%) | – |
| `l_hip_roll` | DS3218 | 20.00 | 6.32 (32%) | 3.54 (53%) | 0% | 5.72 (86%) | – |
| `l_hip_pitch` | DS3218 | 20.00 | 2.48 (12%) | 1.03 (15%) | 0% | 0.84 (13%) | – |
| `l_knee` | DS3225 | 22.00 | 7.37 (33%) | 3.58 (49%) | 1% | 6.06 (83%) | – |
| `l_ankle_pitch` | DS3218 | 20.00 | 2.94 (15%) | 0.91 (14%) | 0% | 0.20 (3%) | – |
| `l_ankle_roll` | DS3218 | 20.00 | 3.09 (15%) | 1.12 (17%) | 0% | 2.89 (43%) | – |
| `r_hip_yaw` | MG90S | 2.20 | 0.61 (28%) | 0.22 (30%) | 0% | 0.16 (22%) | – |
| `r_hip_roll` | DS3218 | 20.00 | 6.11 (31%) | 3.47 (52%) | 0% | 5.72 (86%) | – |
| `r_hip_pitch` | DS3218 | 20.00 | 2.47 (12%) | 1.00 (15%) | 0% | 0.84 (13%) | – |
| `r_knee` | DS3225 | 22.00 | 7.12 (32%) | 3.53 (48%) | 1% | 6.06 (83%) | – |
| `r_ankle_pitch` | DS3218 | 20.00 | 3.55 (18%) | 0.96 (14%) | 0% | 0.20 (3%) | – |
| `r_ankle_roll` | DS3218 | 20.00 | 2.11 (11%) | 1.01 (15%) | 0% | 2.89 (43%) | – |
<!-- /gen:legs -->

Flags: **peak** when p99 is above 80% of stall, **thermal** when RMS is above 60% of the continuous limit
or the joint spends more than 10% of the run above it.

## Verdict

<!-- gen:verdict -->
No leg joint is flagged at the current mass.
<!-- /gen:verdict -->

Both flags come from single support, not from fast motion. The stance hip roll holds the torso and the swing
leg; the gait already rolls the pelvis toward the stance foot (`LEAN` in `yuhou00_gait.py`) to cut that load. The
stance knee is bent further than in double support (`H0_LEANED`) so the free foot still reaches the floor under
the leaned pelvis. Less lean means a straighter knee but more hip-roll load: the two trade against each other.
The fixes, in order of cost:

1. Measure it: the P0 thermal test in `hardware_architecture.md`, on the knee as well as the hip roll.
2. Lower the load: lighter printed frame and shell (`mass_budget.md`: the printed frame is the largest group),
   shorter single-support phase (`T_SWING`), or a `LEAN` / `H0` trade-off chosen from the P0 data.
3. Only if P0 fails: a stronger servo on the joints that fail.

## Arms, neck and the other joints

<!-- gen:others -->
| Joint | Servo | Stall kg·cm | Peak p99 (/ stall) | RMS (/ continuous) | Time above continuous | Static worst (/ continuous) | Flag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `l_shoulder_pitch` | MG90S | 2.20 | 0.17 (8%) | 0.05 (7%) | 0% | 0.09 (13%) | – |
| `l_shoulder_roll` | SG90 | 1.80 | 0.03 (2%) | 0.02 (3%) | 0% | 0.07 (11%) | – |
| `l_elbow` | SG90 | 1.80 | 0.09 (5%) | 0.02 (3%) | 0% | 0.02 (4%) | – |
| `r_shoulder_pitch` | MG90S | 2.20 | 0.67 (30%) | 0.11 (15%) | 1% | 0.09 (13%) | – |
| `r_shoulder_roll` | SG90 | 1.80 | 0.05 (3%) | 0.02 (3%) | 0% | 0.07 (11%) | – |
| `r_elbow` | SG90 | 1.80 | 0.37 (21%) | 0.08 (13%) | 0% | 0.02 (4%) | – |
| `neck_yaw` | SG90 | 1.80 | 0.13 (7%) | 0.03 (4%) | 0% | 0.01 (1%) | – |
| `head_pitch` | SG90 | 1.80 | 0.06 (3%) | 0.05 (8%) | 0% | 0.05 (8%) | – |
<!-- /gen:others -->

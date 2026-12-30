# Design Decisions

One entry per design decision, newest first, 3–5 lines each: what was chosen, why, and which alternatives were
dropped. Add the entry in the same change as the code (see `AGENTS.md` §1.2).

Template:

```markdown
## YYYY-MM-DD — <short title>
- **Chose:** <what>
- **Why:** <the reason, with the number or constraint behind it>
- **Dropped:** <alternative> — <why not>
- **Files:** <paths>
```

---

## 2026-12-13 — YuHou in Pinocchio, checked against MuJoCo and the gait's statics
- **Chose:** `sim/pinocchio/yuhou_pin.py` loads the same `yuhou_cad.urdf` into Pinocchio (free-flyer base): CoM,
  frame Jacobians, mass matrix, RNEA and one-foot contact statics. `check_pinocchio.py` compares it with MuJoCo at
  50 random poses (mass, CoM, sole poses and Jacobians, mass matrix, RNEA: all within 1e-8) and with
  `yuhou_gait.Model.hold_torques` at 413 single-support instants of the demo plan (3e-15 N·m).
- **Why:** The servo sag feed-forward and the servo sizing rest on the gait's hand-written statics; Pinocchio checks
  them, and the MuJoCo twin's rigid-body model, independently. It is also the base for model-based control later
  (whole-body IK, inverse-dynamics feed-forward, centroidal MPC), which MuJoCo does not offer as an API.
- **Dropped:** Pinocchio as a third simulator (no contact solver; Drake already gives a second engine); replacing
  the gait's statics with Pinocchio (the ROS node would need `pin` on the robot); a separate URDF for Pinocchio.
- **Files:** `software/ai/sim/pinocchio/`, `humanoid_control/test/test_yuhou_pinocchio.py`, `Makefile`,
  `.github/workflows/mechanical.yaml`, `README.md`, `software/ai/README.md`

## 2026-12-13 — Leg servo sizing script with `--check`
- **Chose:** `software/ai/sim/mujoco/servo_sizing.py`: needed torque per leg joint = 2.5 x the larger of the static
  hold torque over every instant of the demo plan (with and without the 0.20 rad pelvis lean) and the MuJoCo walk p99,
  today and with +110 g on the torso; `--check` fails under a 1.10 margin on the 6 V catalogue stall. Result: hip roll
  needs 19.6 kg.cm (DS3218 margin 1.02, short; DS3225 1.12), knee 19.8 (DS3225 1.11), the rest above 1.6.
- **Why:** The 11/12 estimate (18.4 / 19.6) assumed no lean; the planned gait's lean drops the hip roll hold to 5.8 but
  an RL policy may not lean, so both count. The 10 % margin covers stall ratings not measured yet (`hw.UNMEASURED`).
- **Dropped:** p99 peaks against 1/3 stall (thermal is RMS, `torque_validation.md`); scaling every torque by total
  mass (the lean puts the extra mass on the knee, not the hip roll).
- **Files:** `software/ai/sim/mujoco/servo_sizing.py`, `software/ros2/src/humanoid_control/test/test_servo_sizing.py`,
  `software/ai/sim/mujoco/README.md`, `docs/DECISIONS.md`

## 2026-12-11 — Drive YuHou in MuJoCo without ROS; a stop freezes the reference gait
- **Chose:** `software/ai/sim/mujoco/yuhou_drive.py`: teleop (`yuhou_teleop.Teleop`, gamepad through SDL2 or
  the viewer's arrow keys) -> command -> `PolicyRunner` with `--model`, else the residual base with zero action
  (`io.ActionMap`, the reference gait) -> `YuHouSim`. With the reference gait a zero command freezes the gait clock
  and holds the pose; moving again resumes it.
- **Why:** No policy is trained on the CAD twin yet, and the residual base is what a policy adds to, so both modes
  share one pipeline. The gait is quasi-static (CoM over the support at every instant): frozen mid-step the twin
  turns 0.5 deg in 3 s; jumping to the standing pose drags the split feet, 9-11 deg of yaw per stop.
- **Dropped:** Standing pose on stop as in `yuhou_rl_node.py` (the yaw above); blending to it over 0.6 s, with or
  without finishing the step (still 3-11 deg); extending the old `yuhou_visualizer.py` (its 0.2 m/s keys are 10x
  the trained range); key-hold driving (the MuJoCo viewer reports presses, not releases).
- **Files:** `software/ai/sim/mujoco/yuhou_drive.py`, `software/ros2/src/humanoid_control/test/test_yuhou_drive.py`

## 2026-12-11 — One robot to build: YuHou at 1/3 scale, with YuHou's waist, arms and look
- **Chose:** YuHou (570 mm, hobby servos) is the main robot; the 1.74 m YuHou is archived as the reference
  design. YuHou takes from YuHou: waist yaw (+1 servo), 4-DoF arms (+1 shoulder yaw each) and the Mico shell
  look: 23 DoF, about +110 g. Hip roll moves from DS3218 to DS3225. Plan, one step per commit: decision -> servo
  sizing script with `--check` -> hip roll DS3225 -> waist yaw -> shoulder yaw -> shell -> lessons on the new robot.
- **Why:** The twin must model the motors that get built; a 1.74 m robot on RobStride actuators was never going to
  be built, so its sim-to-real gap was total. YuHou is already YuHou at 1/3 (hips +-33 mm, 1.72 kg vs 2.03 kg
  ideal) and has CAD, firmware, BOM, a servo model and the ROS 2 bridge. Single-support statics on the YuHou
  twin (CoM over the stance ankle, x2.5 dynamic factor): hip roll 18.4 kg.cm, knee 13.1-18.9, ankle pitch 12.8 and
  ankle roll 8.8 with the ZMP at the foot edge (x1.5); at +6.5 % mass the hip roll needs 19.6 kg.cm, past DS3218 (20)
  margin, within DS3225 (25). Axis offsets along the leg (hip 28.4 mm, ankle 30.7 mm) keep the analytic IK exact.
- **Dropped:** scaling YuHou to 1/3 as-is (27 servos, a parallel ankle on hobby servos, new CAD from scratch);
  YuHou unchanged (no waist, 3-DoF arms too few for the imitation work); a MuJoCo ball joint at the hip (no real
  actuator matches it); a parallel ankle on YuHou (linkages for hobby servos, little gain at this size).
- **Files:** `README.md`, `docs/DECISIONS.md`

## 2026-12-11 — Expand Claude's write authority; allow push after owner approval
- **Chose:** Claude may write all code — firmware, control loops, kinematics — in small pieces (≤ ~200 lines per
  diff). Owner reviews every line before commit. Claude commits **and pushes** after explicit "ok, commit". Removed
  `Bash(git push:*)` from `.claude/settings.json` deny list; `git add .`, `git add -A`, `rm -rf` remain blocked.
- **Why:** The old "core = owner only" rule created bottlenecks on I1–I3 (MuJoCo ↔ ROS 2 bridge, rosbag, teleop)
  where Claude would draft glue code, owner would rewrite the same logic. The review gate is unchanged; the
  restriction on who drafts the code is removed.
- **Dropped:** keeping "never push" — the owner had already been approving push prompts case-by-case; formalising it
  removes that friction without changing the safety guarantee (every diff reviewed before push).
- **Files:** `AGENTS.md` (§1.1.3, §1.2.1, §1.2.6), `CLAUDE.md` (§1 Authority, §4 Verification), `.claude/settings.json`

## 2026-12-08 — One project name: Bazan and Mico become YuHou; a short README that follows every change
- **Chose:** The 570 mm 20-DoF robot (Bazan BZN-01, earlier Mico) is now YuHou: files `bazan_*`/`mico_*` →
  `yuhou_*`, classes `Bazan*` → `YuHou*`, drawing numbers `BZN-*` → `YH0-*` (drawings, URDF, MJCF regenerated).
  The stale `mico_*` copies left by the Mico → Bazan migration are deleted; callers now import the maintained
  modules. The README is cut to ~60 lines; architecture, RL and roadmap move to sub-docs; `AGENTS.md` §1.2.4 makes
  every change reread the README, and `scripts/check_readme.py` (CI) fails on dead links or a README over 100 lines.
- **Why:** Three names for one robot confused readers; the 658-line README was stale (407 mm, retired policies).
- **Dropped:** plain `yuhou` (collides with YuHou in names like `yuhou.xml` vs `yuhou.xml`); keeping Bazan as
  history (the owner chose one name); a README length rule without a check (drifts).
- **Files:** every former `bazan_*`/`mico_*` path, `README.md`, `docs/{architecture,roadmap}.md`,
  `software/ai/README.md`, `hardware/README.md`, `software/README.md`, `scripts/check_readme.py`, `AGENTS.md`,
  `CLAUDE.md`, `.github/workflows/lint.yaml`, `Makefile`

## 2026-12-08 — Agents commit after the owner reviews; the owner pushes
- **Chose:** The agent commits once the owner approves a review package: what changes, the solution and an
  alternative dropped, the full diff with check results, and the proposed message. Approval covers that diff only.
  Push, `git add .` / `-A` and `rm -rf` stay denied.
- **Why:** The owner reviews rather than stages by hand; the package keeps the understanding the old rule protected.
- **Dropped:** Owner stages with `git add -p` and commits (slower, same review); agent commits freely (no review).
- **Files:** `AGENTS.md`, `CLAUDE.md`, `docs/DECISIONS.md`

## 2026-12-07 — YuHou Rev.C shells: pelvis and waist, fewer leg segments, flat chest
- **Chose:** Visual shells only. White pelvis (belt over the hip yaw RS03s, white hip yaw covers) so the leg reads from the hip ball top (1.0 m, 0.58 H; was 1.16 m, 0.66 H); a navy waist band under a chest
  shell that now starts 70 mm higher; one white block per thigh and shank; chest screen and flag 1-3 mm proud
  (were 6-12 mm). Dropped the white post between the thighs. Rev.C shells use supersphere resolution 32 (Rev.A/B stay
  16): 16 showed facets on the long leg blocks; 4x the shell vertices, clearance still runs in about 1 s.
- **Why:** The torso looked short and the legs long, but the joint heights already follow 1.74 m adult ratios
  (hip axis 0.53 H): the navy hip yaw shells read as thigh. Hip pitch free −120° to +32° (targets −100° / +30°),
  no new contacts, every load unchanged.
- **Dropped:** Lengthening the torso link 15-20 % (breaks the anthropometric spec, reruns every load); a front plate
  under the belt (owner disliked it, "apron"; it also stopped hip flexion at −111°), narrow or full width; a pelvis shell
  around the hip yaw sweep (the belt housing swings 0.2 m out at 45° yaw: 0.42 m wide hips).
- **Fingers:** every finger segment now shows a navy capsule (the old build showed only the tips, floating under
  the hand: the generator hides massed geoms ending in rgba as collision, and only the tips ended in friction).
  Masses and contacts unchanged. The finger shells now enter the clearance check: thumb opposition is shell-free
  only to −37° (its pivot sits inside the palm shell), wrist pitch hanging to −53° (was reported −65°).
- **Not z-fighting:** the grey patches on the thighs are shadow-map shadows; they vanish with shadows off.
- **Files:** `software/ai/sim/mujoco/{yuhou_mjcf,yuhouc_mjcf,yuhouc2_mjcf}.py`, `yuhouc.xml`, `yuhouc2.xml`,
  `docs/engineering/yuhou_revc_phase{1,2}.md`

## 2026-12-07 — YuHou webcam: the person drawn from landmarks, replay exported as video
- **Chose:** A replay draws the person as a figure from the take's landmarks (filled torso, head, limbs, fingers);
  live, the same bones are drawn thin over the camera. `--replay T --out x.mp4` writes the view as H.264 at the
  take's pace. The robot now starts with a solid shell (key a still shows frames, see-through).
- **Why:** The owner wants to see their motion beside the robot and share it without showing their face or room;
  the figure needs nothing beyond the take. OpenCV's `avc1` writer gives H.264 yuv420p, which Instagram accepts.
- **Dropped:** Recording the camera video next to the take (face and room in the file, far larger); `mp4v`
  (MPEG-4 part 2, rejected by most social uploads).
- **Files:** `software/ai/sim/mujoco/yuhou_webcam.py`

## 2026-12-07 — YuHou webcam: record and replay landmarks, not video
- **Chose:** `--record` / `--replay` in `yuhou_webcam.py` save MediaPipe's output per frame (Pose world + image
  landmarks, visibility, labelled Hands, time stamps) to one compressed `.npz` in `sim/mujoco/takes/` (in the repo),
  NaN for a missing person or hand, no pickle (`landmark_log.py`). A replay runs as fast as it can.
- **Why:** The retarget and IK can be rerun and compared on the same motion, with no camera or MediaPipe: the same
  take gives the same angles every time. MediaPipe gives float32, so float32 storage is exact (tested). Size: ~1.7 MB a minute.
- **Dropped:** Recording video (~100x larger, holds the face, reruns MediaPipe on changing time stamps; `--source
  clip.mp4` already covers it); replay at recorded speed (the owner prefers fast); pickled frame lists (unsafe to load).
- **Not replayed:** `label_hands` (the take holds labelled hands); it has its own tests.
- **Files:** `humanoid_perception/scripts/landmark_log.py`, its test, `sim/mujoco/yuhou_webcam.py`, `sim/mujoco/takes/`

## 2026-12-07 — YuHou arms: wrist-position IK over the angle retarget
- **Chose:** Keep the angle retarget, then move shoulder pitch/roll/yaw and elbow by damped least squares (MuJoCo
  `mj_jacBody`) so each robot wrist reaches the person's wrist relative to the chest, scaled by shoulder width
  (`yuhou_arm_ik.py`); wrist and finger angles stay as retargeted; `--no-ik` in the webcam viewer compares.
- **Why:** Palms pressed together left the robot's hands 0.81 shoulder widths apart (person 0.45): close to the
  camera MediaPipe reads the upper arm at 0.10-0.14 m (real ~0.28 m), and copied angles amplify that. With IK the
  real clip gives 0.43; with a misread elbow the wrist error falls from 10.7 cm to 0.07 mm (median).
- **Dropped:** A shoulder-yaw bias when the wrists are close (fixes one gesture only); scaling the shoulder angles
  (wrong elsewhere); full IK from scratch (loses the elbow plane the angle retarget reads, the arm's free DoF).
- **Files:** `software/ros2/src/humanoid_perception/scripts/yuhou_arm_ik.py`, its test, `yuhou_webcam.py`

## 2026-12-07 — YuHou Rev.C: leg shells closed, motor masses on the motors
- **Chose:** Each RS04 / RS03 / XM430 envelope carries the motor's datasheet mass, taken off its link's collision geom
  (body totals unchanged). Shell gaps closed with an 85 mm navy ball at the hip centre (thigh block raised to 83 mm
  below the hip axis to meet it) and a cardan cylinder plus cuff at the ankle. `assembly_yuhouc.py` gates both in CI. Added the missing right shoulder-pitch envelope in Rev.C2.
- **Why:** Link CoMs sat up to 86 mm from the motors (hip yaw link), and the legs showed 11–38 mm gaps. The hip ball
  is centred where all three hip axes cross, so no hip motion sweeps it. 85 mm is the smallest ball that keeps hip
  extension at the +30° target (+31°); 90 mm gave +38°, 80 mm +28°.
- **Dropped:** Lengthening the thigh block (hit the belt housing in hip extension, 6–13 mm); a hip-pitch cylinder on
  the thigh or hip_roll link (turned against hip_yaw in roll, or hit the pelvis post in yaw); a smaller ball over the
  unchanged thigh (keeps +38°, but leaves a visible 10-15 mm ring gap).
- **Hip pitch motor moved in:** RS04 centre 78 → 56 mm off the leg axis, so its cover stands 3 mm proud of the ball
  instead of 25 mm (owner disliked the side bump). No joint range lost; the 3 mm cross-step forearm contact is gone.
  Cost on hardware: the motor's inner face is 28 mm from the leg centre, so the hip yoke and thigh bearing must fit
  inboard of it. Dropped: a softer dome over the 78 mm motor (still 25 mm proud).
- **Also fixed:** `clearance_yuhou.py` subtracted standing contact per body pair, so one touch at qpos0 hid later
  hits between other shells of the same links (hip pitch showed "full"); it now matches per geom pair.
- **Effect:** One-foot hip roll +2 % (51.3 Nm), walking RMS 0.76 of the enclosed rating, thermal requirement
  ≤ 0.58 K/W (was 0.73): design B now meets it with 0.02 K/W margin. Phase 1/2 reports rerun.
- **Files:** `software/ai/sim/mujoco/{yuhouc_mjcf,yuhouc2_mjcf,assembly_yuhouc,thermal_yuhouc,clearance_yuhou,reach_yuhou}.py`,
  `yuhouc.xml`, `yuhouc2.xml`, `docs/engineering/yuhou_revc_phase{1,2}.md`, `.github/workflows/mechanical.yaml`

## 2026-12-07 — YuHou webcam viewer: full screen, joint-angle panel, body frames
- **Chose:** One 1600x1000 canvas (camera over a 27-joint angle panel, robot at 800x1000 beside it) shown full
  screen on the built-in display; body frames (x red, y green, z blue) on torso, head, upper arm, forearm, hand,
  with the shell see-through while they show; keys a / j / f toggle frames, joint arrows, full screen.
- **Why:** The retarget output was invisible as numbers; a bar per joint across its MJCF range shows at a glance
  which joint is clamped (red, within 5 % of a limit), i.e. where the robot cannot follow.
- **Dropped:** `mjFRAME_BODY` for all 58 bodies (unreadable clutter); rendering 480x600 and scaling up (only ~2 ms
  faster, visibly blurrier).
- **Camera torso frame:** pr.torso_frame (the retarget's own) drawn orthographically at the shoulder centre;
  dropped a perspective projection (no camera intrinsics, and the orthographic error at one point is small).
- **Files:** `software/ai/sim/mujoco/yuhou_webcam.py`

## 2026-12-07 — Human-in-the-loop rules for AI agents
- **Chose:** Agents plan first, work on one small branch per task, never commit or push; the owner stages with
  `git add -p` and writes the core (kinematics, control loops, TF) themselves.
- **Why:** Every line in the repo is one the owner can explain, and every commit is the owner's own.
- **Dropped:** Agents auto-committing to `main` (the earlier rule) — fast, but it produced diffs no one reviewed.
- **Files:** `AGENTS.md`, `CLAUDE.md`, `.claude/settings.json`

## 2026-12-07 — YuHou self-collision guard between the retarget and the robot
- **Chose:** `collision_guard_yuhou.Guard`: each target pose is checked for new shell contact (> 2 mm, as in
  `clearance_yuhou.py`); if it collides, each limb group (left arm, right arm, legs, waist/neck) moves from the last
  clear pose toward its target by bisection, so a blocked arm stops at the contact and the rest still follows.
  Written by Claude under the full-body retarget delegation; the webcam runs it by default (`--no-guard` turns it off).
- **Why:** Joint limits cannot keep the shells apart: over 753 arm boundary poses (shoulder roll down to its limit,
  yaw ±90°, elbow 0 to −145°) 360 (Rev.C) / 364 (Rev.C2) collide, e.g. an arm let down below the 12° rest presses
  6-8 mm into the pelvis, a folded forearm at yaw −90° enters the torso. Guarded: 0 collide, 0 clear poses changed;
  also over 2000 whole-body random poses (every joint uniform in its limits: 1692 / 2356 collide unguarded, 0 guarded).
- **Dropped:** Narrowing the joint limits (would forbid hugs and arms-in-front poses that are clear; the collision
  depends on several joints together); null-space IK avoidance (needs distance gradients, more code, later if the
  guard's stop-at-contact feels sticky). Cost: 0.36 ms per clear pose, up to ~20 ms when bisecting (webcam 32 fps).
- **Files:** `software/ai/sim/mujoco/{collision_guard_yuhou,yuhou_webcam}.py`,
  `software/ros2/src/humanoid_control/test/test_yuhou_self_collision.py`, `.github/workflows/mechanical.yaml`

## 2026-12-08 — Reproducible environment: uv lockfile + Docker image
- **Chose:** `pyproject.toml` + `uv.lock` (Python 3.12, 120 packages, groups dev/cad/rl/vision/hw) and a `Makefile`
  (`make setup`, `make test`, `make demo`); a `Dockerfile` on `ros:jazzy-ros-base` that runs `uv sync --locked`,
  `colcon build`, then `colcon test` + `make test`. CI checks `uv lock --check`.
- **Why:** A clone reproduces the exact environment in one command (verified: fresh `.venv` 98 passed; container
  colcon 6/6 + 98 passed). Before, `setup_*.sh` installed unpinned latest versions.
- **Dropped:** conda env file (no lockfile across platforms, slower); pip `requirements.txt` with hashes (one file
  per platform). Linux takes torch from the CPU index (CUDA wheel made the image 28 GB, now 12 GB); MediaPipe is
  skipped on Linux ARM (no wheel; webcam is Mac-only).
- **Files:** `pyproject.toml`, `uv.lock`, `Makefile`, `Dockerfile`, `.dockerignore`, `.gitignore`,
  `.github/workflows/lint.yaml`

## 2026-12-08 — Non-ideal servos, latency, sensor noise and per-link randomization in the YuHou RL env
- **Chose:** `sim_realism.py`, on by default when `domain_rand` is: torque-speed window (stall at rest to zero at
  the URDF no-load speed), Coulomb 6 % of stall + viscous friction, 1° backlash/deadband play on the target, 10-30 ms
  command latency (queue on sim time), gyro noise + bias + random walk, gravity noise, pot noise + 12-bit + offset with
  velocity from pot differences; per episode mass/inertia ±20 % per link, CoM ±3 mm, kp ±20 %, friction and damping
  ×0.5-1.5, backlash ×0.5-1.5. Existing DR (floor friction, payload, torque sag, pushes, slopes) unchanged.
- **Why:** A policy trained on ideal joints and clean sensors overfits the twin; these are the gaps a hobby servo
  and the MPU6050 open on the robot. All MEASURE values get replaced by the P0 bench system identification.
- **Dropped:** a learned actuator net (needs bench data first); backlash as a two-body gear contact (stiff, slow).
  Cost: 1640 → 1050 policy steps/s. Written by Claude as simulation (not a controller); owner reviews.
- **Files:** `software/ros2/src/humanoid_control/scripts/{sim_realism,yuhou_rl_env}.py`,
  `software/ros2/src/humanoid_control/test/test_sim_realism.py`

## 2026-12-08 — Sim-to-sim: the YuHou gait in MuJoCo and Drake
- **Chose:** `software/ai/sim/sim2sim_yuhou.py` drives the same CAD URDF with the same controller (yuhou_gait through
  the bridge's servo law: kp, kv, stall clip, armature) in MuJoCo and in Drake (MultibodyPlant, SAP, hydroelastic:
  compliant 5 MPa soles on a rigid floor). Result: both walk; 5 mm / 365 mm apart, heading 2.6°, leg RMSE 0.1°,
  base RMSE 3.4 mm. Drake with friction 0.4-0.6 and mass ×0.85-1.25 still walks (≤ 6 mm from MuJoCo).
- **Why:** An engine-independent result is evidence the twin is not tuned to one solver's quirks; the same harness
  takes a trained policy (ONNX) in place of the gait: `--policy`, same 47-dim observation and ActionMap as
  yuhou_rl_env (checked: a policy falls at 2.7 s through the harness and at ~150 steps = 3 s in its own env).
- **Dropped:** PyBullet (its sdist no longer builds against the current macOS SDK); Isaac Lab / Gazebo (no NVIDIA GPU
  on the Mac; Gazebo needs the ROS stack). Drake point contact: one box corner per foot (left 4.6 N / right 24.7 N
  standing), the robot spun and fell at 8.5 s; a compliant floor half space is refused and silently falls back to
  point contact, so the floor is rigid hydroelastic.
- **Files:** `software/ai/sim/sim2sim_yuhou.py`, `pyproject.toml` (group sim2sim), `uv.lock`, `Makefile`,
  `.github/workflows/mechanical.yaml`

## 2026-12-08 — Quantitative benchmark of the YuHou baseline controller
- **Chose:** `software/ai/sim/benchmark_yuhou.py` → `docs/engineering/benchmark/yuhou_baseline.{json,png}`: joint
  tracking RMSE over the walk (legs ≤ 0.57°, hip roll and knee worst), cost of transport 1.27 (positive servo work /
  m g d over 365 mm), largest 50 ms push survived standing per direction (0.36 N s fore/aft, 0.52-0.55 N s sideways
  and diagonal). Baseline = yuhou_gait through the position servos; a trained policy gets the same metrics.
- **Why:** "Walks better" needs numbers; these are the ones a policy has to beat. Control jitter stays a board
  number (`m0-accept`), so the benchmark says "pending" instead of reporting host timing.
- **Dropped:** the old `rl_benchmark.md` composite scores (twin retired, weights arbitrary); host loop jitter.
- **Files:** `software/ai/sim/benchmark_yuhou.py`, `docs/engineering/benchmark/`, `Makefile`

## 2026-12-11 — RL-ready YuHou twin: sensors, home keyframe, locomotion variant
- **Chose:** `yuhouc2_mjcf.py` now adds a pelvis IMU (framequat, gyro, accelerometer, velocimeter on the `imu` site),
  a touch sensor under each sole (a thin box site over the foot collision box) and a `home` keyframe (hip -0.25,
  knee 0.50, ankle -0.25 rad, pelvis lowered to put the soles at z = 0, actuator targets = their lengths in that pose).
  `yuhouc2_loco_mjcf.py` derives `yuhouc2_loco.xml` (MjSpec: finger joints, actuators and couplings removed).
- **Why:** A policy may only observe what the robot can measure; resets need a pose a step can start from (a
  straight knee sits on its limit); the hands are not used for walking and cost speed (22.8k -> 38.4k steps/s on one
  core). Checked: standing soles read 536.5 N = m g; home stands through a 200 N x 0.1 s push; loco loads in MJX.
- **Dropped:** sensors in yuhou_mjcf.py (would change the frozen Rev.A/B/Phase 1 files); the existing point
  `{l,r}_sole` site as the touch volume (misses the four corner contacts); a motor torque-speed limit in the MJCF
  (belongs in the RL environment, owner-written, where it can be randomised).
- **Files:** `software/ai/sim/mujoco/{yuhouc2_mjcf,yuhouc2_loco_mjcf}.py`, `yuhouc2.xml`, `yuhouc2_loco.xml`,
  `software/ai/sim/mujoco/README.md`, `Makefile`, `.github/workflows/mechanical.yaml`

## 2026-12-11 — Agents may write core code, in small increments, with an in-depth owner review
- **Chose:** AGENTS.md §1.2 item 6 now lets the agent write kinematics, control loops and TF code, one behaviour per
  diff (aim < ~100 changed lines of core logic), each review package stating the math, the limits enforced, the
  fail-safe behaviour and a sim run or test; the owner reviews core diffs line by line.
- **Why:** The owner wants the control work to move faster while still understanding every line of it.
- **Dropped:** owner-only core code (too slow for the YuHou roadmap); large controller drops (cannot be reviewed).
- **Files:** `AGENTS.md`, `CLAUDE.md`

## 2026-12-11 — Sole touch pads 10 mm larger than the foot; lessons in docs/learn
- **Chose:** the `{l,r}_foot_touch` sites are now 0.15 x 0.065 x 0.012 m half-size (the foot box sole + 10 mm).
  New `docs/learn/`: five short lessons (Vietnamese) built from the YuHou work, each with an SVG figure and a
  script under `docs/learn/code/`; `md_html.py` renders them to HTML too and now embeds SVG as `image/svg+xml`.
- **Why:** With pads exactly the size of the sole the corner contacts sat on the site edge: standing at `home`
  (0.02 deg tilt) the pads read 268 N for 536.5 N of weight. Now both models read m g at `qpos0` and at `home`.
  The lessons keep the reasoning next to the code, so the owner relearns the fundamentals from his own robot.
- **Dropped:** a pad exactly the sole size (edge contacts drop out); SVG inline in the Markdown (GitHub strips it,
  so the figures are files referenced as images, still embedded by md_html.py).
- **Files:** `software/ai/sim/mujoco/{yuhouc2_mjcf.py,yuhouc2.xml,yuhouc2_loco.xml}`, `docs/learn/`,
  `docs/engineering/md_html.py`, `README.md`

## 2026-12-13 — Braking out of a turn stays on the turn plan
- **Chose:** `ActionMap.gait_command()`: once the reference gait is turning, it stays on `gait.turn()` while |wz| ramps
  down to the 0.2 W_REF stop, instead of dropping to `walk_continuous()` below 0.5 W_REF.
- **Why:** That switch jumped the leg targets ~15 deg in one control tick; the twin fell in 6 of 20 turn-stops with
  every foot length (96/120/140 mm). With the hold: 0 of 120, peak pitch 1 deg instead of 3.5.
- **Dropped:** a longer foot (the falls do not depend on it); a slower stick ramp (still crosses the switch).
- **Files:** `software/ros2/src/humanoid_control/scripts/yuhou_policy_io.py`, its test

## 2026-12-13 — Foot-length benchmark in the twin
- **Chose:** `software/ai/sim/foot_benchmark_yuhou.py`: 96/120/140 mm soles, ankle axes fixed, two groups (A: contact
  box only; B: + printed sole mass, 0.41 g/mm per foot), static stand, 100 ms push sweep on base_link (+x/-x),
  walk-stop and turn-stop through Teleop's ramp, 20 seeded trials per condition, the same seeds for every foot.
- **Why:** Choose the sole from measured fall limits, not from the static tip angle alone.
- **Dropped:** a push on the torso top (the existing benchmark pushes base_link: same point, comparable); a 90 deg
  turn (the reference gait plans 60 deg at most).
- **Files:** `software/ai/sim/foot_benchmark_yuhou.py`

## 2026-12-13 — YuHou sole 120 mm, inner toe and heel corners chamfered 15 mm
- **Chose:** `leg.SOLE` length 96 -> 120 mm, ankle axes unchanged (2 x 12 mm front and back); 45 deg 15 mm chamfer on
  the inner (-y) toe and heel corners of the foot plate and the TPU sole; the two inner sole screws move to 18 mm from
  the toe/heel and 6 mm from the inner edge. FSRs follow the length (x = ±44). Twin 1737 g (+17), CoM 257 mm.
- **Why:** In the foot benchmark 120 mm takes 4.9/5.1 N forward/back pushes instead of 3.8/4.1 (+27%) and 140 mm
  touches the other foot in a turn. Without the chamfer `check.py` two_legs finds the feet overlapping (106 mm3) with
  one hip yawed 30 deg toe-out; 10 mm still touches (2 mm3), 15 mm clears.
- **Dropped:** 140 mm (foot contact in turns); narrowing the check to 20 deg yaw (no margin over the gait's 15);
  a shorter sole (gives back the push margin). The twin's contact box stays a full 120 mm box (corners: 2 x 112 mm2).
- **Files:** `hardware/mechanical/leg.py`, `docs/mechanical/`, regenerated URDF, meshes, MJCF, servo loads, docs

## 2026-12-13 — Parallel twins for RL on the M4: MuJoCo CPU by default, Genesis Metal optional
- **Chose:** `software/ai/sim/parallel_sim_yuhou.py` (`make parallel-sim`) → `docs/engineering/benchmark/
  parallel_sim.json`. On the owner's MacBook (M4, 10 CPU / 10 GPU cores, 16 GB) MuJoCo 4.1 `rollout` on 10 threads,
  called every 5 ms control step, gives 310-360k env-steps/s at 64-1024 envs; Genesis 1.5.1 on Metal peaks at 239k at
  4096 envs (GPU 93%), 6k at 16. RL data collection uses MuJoCo; Genesis stays an optional backend.
- **Why:** Genesis reproduces the twin (1 env vs MuJoCo over 7 s: joint RMSE 0.05 deg, base within 2.3 mm, no fall),
  but this 10-core GPU is slower than the CPU and needs 4096 envs to get close. Genesis finds 4.4 contacts per step
  where MuJoCo finds 6.3 (box-plane contact points); same motion, fewer points.
- **Dropped:** MJX (jax-metal 0.1.1 fails on jax 0.10, MJX rejects the METAL device: CPU only); MuJoCo Warp (CUDA
  only); Genesis as a locked dependency (runs with `uv run --with genesis-world`, uv.lock unchanged).
- **Files:** `software/ai/sim/parallel_sim_yuhou.py`, `docs/engineering/benchmark/parallel_sim.json`, `Makefile`,
  `software/ai/README.md`

## 2026-12-14 — YuHou elbow: U forearm with an idler, centred under the upper arm
- **Chose:** the elbow gets the MR63ZZ idler on the outer side with the leg gap (`J.LEG_GAP` 4.6, the one-piece U
  comes off the spline once the idler screw is out); the forearm is a U (horn plate inside, idler plate outside)
  bridged 30 mm below the axis, its bar and mitten centred under the upper arm; the bridge's front top edge is
  chamfered 40 deg between the plates. The skin's elbow and forearm pieces move to y 86 (the upper arm's centre).
  Twin 1748 g (+12).
- **Why:** The single-sided forearm hung 21 mm inside the upper arm and the skin showed the kink. A bridge right under
  the servo (~21 mm) hits the upper arm bar from ~30 deg of flex; at 30 mm with the chamfer the whole -130..0 range
  clears (1.3 mm at -130, checked every 5 deg; `robot.py` 0 collisions, all screws reachable, servo slides out).
  Inner face unchanged (y 64.5): hip clearance unchanged. Each elbow is 11 mm wider outside (y 102.2 -> 113.1).
- **Dropped:** a bent single-sided bar (still a cantilever, hits the case in flex); moving the upper arm in (defeats
  the A-pose hip clearance); a flipped servo (offset moves outside); the default 0.8 mm gap (U cannot leave the spline).
- **Gait:** with the new arm mass the gait's CoM loop (`yuhou_gait.whole_body`, warm-started) converges more slowly
  and stopping at a 1 um step left the legs up to 7e-5 rad apart depending on the call history
  (`test_braking_out_of_a_turn_stays_on_the_turn_plan` failed). It now stops at 0.01 um, 60 iterations at most
  (31 used): 1.5e-7 rad. The demo walk and the drive check are unchanged (363 mm, +61.6 deg; +59 mm, not fallen).
- **Files:** `hardware/mechanical/body.py`, `skin.py`, `gen_manual.py`, `yuhou_gait.py`, regenerated URDF, elbow
  meshes, MJCF, servo loads, docs

## 2026-12-14 — RL training on the CAD twin: process workers, cached reference gait, bounded lateral penalty
- **Chose:** `SubprocVectorYuHouEnv` (environments in worker processes), an LRU cache on the reference gait
  (`yuhou_policy_io._reference`, keyed on the 50 Hz time and the gait mode), a running observation normalizer that
  the ONNX export carries (the node still feeds raw obs), checkpoints every 20 iterations in `software/ai/runs/<tag>/`
  with a CSV log (episode length, fall rate), and a lateral-velocity penalty bounded to [-0.5, 0].
- **Why:** The thread pool ran 16 envs at ~250 steps/s, slower than one env: the Python gait FK/IK (~90 % of a step)
  holds the GIL. Cache + processes: ~8.5k steps/s on the M4. The unbounded `-(v_y / 9 mm/s)²` cost ~-200 a step in a
  fall against a -5 termination, so dying early paid; the velocity command (~0.009 in obs) was invisible unscaled.
- **Dropped:** Rescaling the command inside `obs64` (changes the robot node's contract); Genesis/MJX batching (the gait
  and sensors are Python, not the physics); keeping the Gemini MCP (removed, not needed).
- **Files:** `humanoid_control/scripts/{train_yuhou_ppo,yuhou_rl_env,yuhou_policy_io}.py`, `.gitignore`,
  `.mcp.json`, `.claude/settings.json`, `CLAUDE.md`, `AGENTS.md`, `software/ai/README.md`

## 2026-12-14 — Several robots in one MuJoCo scene for RL (`--robots-per-env`)
- **Chose:** `YuHouScene`: n robots (`r<k>_` names, `MjSpec.attach_body`, 1 m grid) in one model and MjData;
  each is a `YuHouEnv` with its own qpos/qvel slice, episode, reset and per-robot randomization (masses, CoM,
  servo gains, torque sag through `sim_realism.Realism(bodies=...)`). Floor friction and slope are the scene's,
  redrawn every episode length. Every robot in every scene and worker feeds one PPO batch. Default stays 1.
- **Why:** The owner asked for many robots per environment. A robot alone in a scene runs bit for bit like
  `YuHouEnv` (test). Measured on the M4: physics per robot is flat (~60–70k robot-steps/s for 1–16 robots a
  scene) and training throughput is ~7 % lower at 8 a scene (3.1k vs 3.3k steps/s): the per-robot Python (gait,
  sensors, reward), not the physics, is the cost.
- **Dropped:** Per-robot slope (gravity is global to a model); floor friction per robot (contact friction is the
  max of both geoms).
- **Files:** `humanoid_control/scripts/{yuhou_rl_env,yuhou_mujoco,sim_realism,train_yuhou_ppo}.py`,
  `humanoid_control/test/test_yuhou_rl.py`, `software/ai/README.md`

## 2026-12-14 — RL forward-progress reward capped at the command
- **Chose:** `r_vel_forward` clips progress (v / command) at 1.0 instead of 1.5.
- **Why:** The stage-1 policy (flat floor, 4.5M steps) walked 1.65 V_REF on a 1.05 V_REF command: the bonus for
  running past the command outweighed the tracking term it lost.
- **Dropped:** Dropping the progress term (it helps the policy start walking from the reference's 0.65 V_REF).
- **Files:** `humanoid_control/scripts/yuhou_rl_env.py`

## 2026-12-14 — Domain-randomization curriculum for RL (`--dr-curriculum`)
- **Chose:** One level in [0, 1] scales every domain randomization toward nominal (floor friction, slope, drop and
  tilt, payload, torque sag, terrain, obstacles, pushes, battery, backward commands, and `sim_realism`'s mass, CoM,
  gains, friction, backlash, latency). The trainer raises it by 0.1 when fewer than 20 % of the episodes in the
  last 20 iterations ended in a fall; the level is logged and kept in the checkpoint. Level 1 is the old behaviour.
- **Why:** At full randomization the reference gait falls in 10/10 episodes (0/10 at level 0.3, 5/10 at 0.6), and
  the policy resumed from the flat-floor stage still fell in ~85 % of its episodes after 400 iterations.
- **Dropped:** Enabling the randomizations one at a time (more flags, same effect); a fixed schedule by iteration
  (ignores whether the policy keeps up).
- **Files:** `humanoid_control/scripts/{yuhou_rl_env,sim_realism,train_yuhou_ppo}.py`, `software/ai/README.md`

## 2026-12-14 — PPO bootstraps the value of episodes cut by the time limit
- **Chose:** The worker processes return the last observation of each robot truncated at `max_episode_steps`; the
  trainer adds γ·V(that observation) to its last reward, so GAE treats a time-out as "would have gone on".
- **Why:** Truncation counted as a fall: the critic learned that step ~500 is worth nothing, which biases the
  advantage of every late-episode step toward cautious, end-of-episode behaviour.
- **Dropped:** Episodes long enough that the cut does not matter (500 steps at γ = 0.99 is only ~5 horizons).
- **Files:** `humanoid_control/scripts/{yuhou_rl_env,train_yuhou_ppo}.py`, `humanoid_control/test/test_yuhou_rl.py`

## 2026-12-14 — Omnidirectional RL commands: stride from vx everywhere, right turn = mirrored left turn
- **Chose:** The residual reference always takes its stride from the commanded vx (0 walks in place, negative walks
  back), and a negative turn command plays the left turn mirrored left <-> right (`yuhou_policy_io.mirror`).
  Commands off the straight track: 40 % walk forward/back, 20 % walk while turning, 20 % turn in place either way,
  10 % sidestep, 10 % stand. The straight-track yaw lock applies only under 0.1 W_REF.
- **Why:** Off the straight track the reference walked a full forward stride for every command, backward and stop
  included, and could only turn left. With zero action it now walks back 163 mm, turns -33° as it turns +31°, and
  stays up for 500 steps in every command class; the mirror matches the walk's own half-cycle within 0.002 rad.
- **Dropped:** A planned right turn in `yuhou_gait` (more plan code; the mirror is exact for a symmetric robot);
  references for sidestep and walk-while-turning (the policy learns them as residuals).
- **Files:** `humanoid_control/scripts/{yuhou_policy_io,yuhou_rl_env}.py`, `humanoid_control/test/test_yuhou_policy_io.py`

## 2026-12-14 — Reference gait tabulated once for training workers
- **Chose:** `yuhou_rl_env.reference_table` tabulates the residual reference for every command mode (both turns,
  71 strides) over an episode (36.5k entries, 3.8 MB, ~20 s in parallel) into `software/ai/runs/cache/`, keyed on
  the gait, policy-I/O and URDF contents; worker processes preload it. The in-process cache is a bounded dict.
- **Why:** Each worker spent ~90 s of CPU warming the cache on the gait's FK/IK after every (re)start, and its
  misses stalled the lockstep rollout. Table and lazy values agree within 1e-6 rad (the gait's warm start).
- **Dropped:** Leaving it lazy (every restart pays again); offloading training to the GPU (measured: the 100k-param
  MLP updates in 143 ms on the CPU and 211 ms on MPS, inference 27 vs 268 ms; ~90 % of an iteration is simulation).
- **Files:** `humanoid_control/scripts/{yuhou_policy_io,yuhou_rl_env}.py`

## 2026-12-14 — RL velocity tracking on the step-averaged velocity, kernels one reference speed wide
- **Chose:** vx, vy and yaw-rate tracking (and forward progress) score an exponential average of the base-frame
  velocity with time constant T_STEP, through kernels `exp(-(err / V_REF)²)` / `exp(-(err / W_REF)²)`
  (were `/ 0.25` on the instantaneous velocity).
- **Why:** On the quasi-static gait the instantaneous yaw rate swings with std 3.2 W_REF around a mean of 0.9, so the
  old reward scored a correct left turn 0.21 against 0.13 for a wrong-way command; now 0.82 against 0.18. After 200
  omnidirectional iterations the policy still turned left on a right-turn command and fell walking backward.
- **Dropped:** A wider kernel on the instantaneous velocity (still noise-dominated).
- **Files:** `humanoid_control/scripts/yuhou_rl_env.py`

## 2026-12-14 — RL training on CPU and GPU together: async PPO learner on MPS (`--gpu-learner`)
- **Chose:** `--gpu-learner`: the MuJoCo workers and policy inference stay on the CPU, and the PPO update runs on MPS
  in a thread while the CPU collects the next rollout. The rollout uses the weights one update old, so the update is
  decoupled PPO (Hilton et al. 2021): it clips around the weights at the start of the update and weights each sample
  by its ratio to the behaviour policy, truncated at 1.
- **Why:** Under the 14-worker load the CPU update took ~300 ms of a ~1.3 s iteration, and the workers idled through
  it. A/B (64 envs, 7 workers, from the s3_omni checkpoint, machine shared with s3_omni): 2650–2700 → 2990–3030 SPS
  (+12 %), GPU 35 → 40–56 %, same reward and fall rate. Plain PPO on the stale batch doubled the clip fraction
  (0.17 → 0.42); decoupled PPO brings it to 0.10–0.12.
- **Dropped:** Simulating on the GPU (Genesis Metal is slower than MuJoCo CPU on the M4, see the 2026-12-13 bench,
  and the env logic is per-robot Python); policy inference on MPS (268 vs 27 ms per rollout).
- **Files:** `humanoid_control/scripts/train_yuhou_ppo.py`, `test/test_yuhou_rl.py`
- **Default:** on whenever MPS is available (`--no-gpu-learner` for the old lockstep MPS loop, `--cpu` for all-CPU), so
  every training run uses both the CPU and the GPU unless asked otherwise.

## 2026-12-16 — YuHou sole widened outboard to 80.4 mm
- **Chose:** `leg.SOLE_OUT` = 24 mm: the foot plate and TPU sole reach 24 mm further outboard (+y), 56.4 -> 80.4 mm
  wide; inner edge, chamfers, FSRs and ankle axes unchanged; the two outer sole screws follow the edge (y = +51.2).
  Twin 1790 g (+42 g, solid upper bound), CoM 252 mm.
- **Why:** With the reference gait the weakest disturbance is a sideways push in single support toward the stance
  foot's outer edge: 0.11 N s tips it, against 0.35 N s fore/aft. With the wider sole the twin takes 0.33 N s
  sideways; at half the RL push level it falls in 5/40 10 s walks instead of 29/40; drops and terrain 0/40.
- **Dropped:** 92 mm (fore/aft becomes the limit, no fewer falls); widening inward (feet 22 mm apart in swing);
  hip roll or ankle roll DS3225 and a 30 mm lower torso CoM (no gain at the weakest push).
- **Cost:** servo_sizing margin hip roll 1.00 -> 0.96, knee 1.09 -> 1.05 (both already under 1.10 on main).
- **Files:** `hardware/mechanical/leg.py`, `docs/mechanical/`, regenerated URDF, ankle roll meshes, MJCF, servo
  loads, docs

## 2026-12-17 — DR curriculum: stagger the first episodes and wait two episode lengths after a (re)start
- **Chose:** After the workers' reset each robot's first episode ends at a random 1..max_episode_steps limit (the
  time-limit cut is bootstrapped, so learning is unchanged), and the curriculum counts no episode for the first two
  episode lengths after the trainer starts or resumes.
- **Why:** All 128 robots started together, so the fallers ended first and 87 survivors hit the time limit in one
  step; the windows swung from 1.0 to 0.17 and lifted DR 0.8 → 0.9 twenty iterations after a resume, where the fall
  rate had been 0.40 for 2,400 iterations (the same after the resume at 1581: 0.3 → 0.6 in 100 iterations).
  Replaying the log with the warm-up keeps the level.
- **Kept:** the s3_omni run stays at DR 0.9: on the 80 mm sole its fall rate there is 0.29, below the 0.40 it had at
  0.8 on the old sole.
- **Dropped:** a random start of `step_count` (it is also the gait clock, so the reference would start mid-stride).
- **Files:** `humanoid_control/scripts/{train_yuhou_ppo,yuhou_rl_env}.py`, `test/test_yuhou_rl.py`

## 2026-12-18 — The mini is the only YuHou; the webcam viewer moves to it
- **Chose:** The small biped from `hardware/mechanical` is the one YuHou; the 1.74 m YuHou (Rev.B to D6) is dropped
  and its files go in the next change. `yuhou_webcam.py` now poses `yuhou.xml` through `pose_retarget.Retargeter`
  (the retarget `pose_imitation_node` already uses): Pose only, no hands, wrist IK or shell guard, which the mini
  lacks. Takes and `make demo` replay unchanged.
- **Dropped:** Porting `yuhou_retarget` / `yuhou_arm_ik` (6-DoF arms, waist, wrists: joints the mini does not have).
- **Files:** `software/ai/sim/mujoco/yuhou_webcam.py`, `humanoid_perception/test/test_landmark_log.py`, READMEs

## 2026-12-19 — RL actor and critic: MLP 512-256-128
- **Chose:** `--arch mlp` builds 512-256-128 ELU layers by default (`--mlp-hidden`), 202k actor parameters
  (54k at 256-128); the balance layer stays an MLP until it walks.
- **Why:** The s3_omni policy (256-128) still falls in ~42 % of its episodes at full domain randomization; a wider net
  is the usual size for this layer and adds ~36 ms (~2 %) to a 128-robot rollout on the CPU.
- **Dropped:** A sensor-token transformer actor (tag `shelf/rl-token-transformer`): ~10x the MLP's rollout inference
  for a layer whose failures come from the model, gains and reward, not the network size.
- **Files:** `humanoid_control/scripts/train_yuhou_ppo.py`; resume older runs with `--mlp-hidden 256,128`

## 2026-12-19 — Privileged (asymmetric) critic for the MLP
- **Chose:** `--privileged-critic`: the env appends 10 sim-only values to the observation (base velocity in the body
  frame, base height, floor friction, payload, push force, DR level); the critic reads them, the actor and the
  exported ONNX read the 64 sensor values only. Off by default; MLP only.
- **Why:** Under randomization the critic must guess friction, payload and pushes from noisy sensors; knowing them
  lowers the value error and the advantage noise. The robot never needs them: only the actor ships.
- **Dropped:** A separate privileged channel through the workers (new pipe field, buffers for reset and final_obs):
  ~3x the lines for the same result.
- **Files:** `humanoid_control/scripts/yuhou_rl_env.py`, `train_yuhou_ppo.py`, `test/test_yuhou_rl.py`

## 2026-12-19 — Runs are compared by a fixed evaluation, not by their training reward
- **Chose:** `humanoid_control/scripts/eval_yuhou_policy.py`: same seed, DR 1.0, pushes and commands for every
  policy, 64 full 10 s episodes with the actor mean; it reports fall rate, RMS velocity tracking error (V_REF, W_REF)
  and foot slip. Baseline s3_omni: falls 0.73 (training log said 0.42), tracking (0.84, 0.64, 1.39), slip 29 mm/s.
- **Why:** The reward terms are about to change (R3), so rewards of two runs no longer compare; the training fall
  rate counts episodes cut short by the staggered time limit and reads low.
- **Dropped:** `eval_yuhou_benchmark.py` (765 lines, ten stress scenarios, scores no tracking or slip) as the yardstick.
- **Files:** `eval_yuhou_policy.py`, `test/test_yuhou_policy_io.py`, `software/ai/README.md`

## 2026-12-19 — Reward: posture by joint and regime, foot slip; no joint-limit term
- **Chose:** two style terms (`yuhou_rl_config.py`): `posture` +1.0 × exp(-mean((q - reference command) / std)^2)
  over the 20 joints, std per joint and per regime (stand 0.05 rad everywhere; walk 0.04 ankle roll to 0.12
  shoulder pitch; run 1.5x walk), regime from the command; `foot_slip` -0.05 × horizontal speed of the loaded feet
  in V_REF (gait alone: -0.013 a step; random actions: -0.30).
- **Why:** The posture kernel (mjlab's variable_posture) keeps the residual small where the gait is sure (ankle roll,
  standing) and free where it is not; the reference is the gait's command because servo sag is <= 0.012 rad.
- **Dropped:** a soft joint-limit penalty (90 % of the range): the reference gait straightens the knee to 0.001 rad
  of its stop and the resting shoulder roll sits on its stop, so it would punish the gait itself.
- **Files:** `yuhou_rl_config.py`, `yuhou_rl_reward.py`, `yuhou_policy_io.py` (ActionMap.ref), `yuhou_rl_env.py`

## 2026-12-20 — Randomization R4 and sensor models F1
- **Chose:** a push every 5-6 s (`push_interval_s`) instead of a 0.06 chance per control step, which pushed about
  3 times a second; no terrain jitter (it moved the base up and down, not the floor); the critic sees both sole
  heights (`PRIV_DIM` 12). `sim_realism` gains FSR402 pads (gain 0.7-1.3 and +-0.3 N offset per pad and episode,
  drift, noise, 0.5 N hysteresis, 0.2 N activation, 20 N saturation, a pad dead for an episode 5 %, a sample
  dropout 1 %), accelerometer z noise and ToF gain, noise and dropouts; they reach the 64-dim observation.
- **Why:** The actor used FSR, accelerometer and ToF exactly as MuJoCo computes them; hobby FSRs are noisy and
  creep. With the old pushes s3_omni fell in 0.73 of the fixed-eval episodes, with the new ones in about 0.12: most
  falls were pushes. Fixed-eval baselines taken before this change do not compare with later ones.
- **Kept:** the encoder offset (`POT_OFFSET` +-1 deg, close to Unitree's +-0.015 rad); the hurdle model, which
  also lifts the base 5 mm (to revisit).
- **Files:** `sim_realism.py`, `yuhou_rl_config.py`, `yuhou_rl_randomize.py`, `yuhou_rl_env.py`,
  `train_yuhou_ppo.py` (`--terrain-roughness` removed), tests

## 2026-12-20 — O1: the actor sees only what the robot knows
- **Chose:** obs 31-34 are the arm targets the policy sent, in training and in `yuhou_rl_node` (it keeps its last
  targets); obs 60-63 are reserved and read 0; the critic's privileged tail gains the modelled bus voltage, load
  current and hip-roll temperatures (`io.power_vec`, `PRIV_DIM` 16). The ONNX input stays 64 wide.
- **Why:** The arm servos have no pot wired (the mux carries 12 leg pots and 4 FSRs; the firmware `State` frame has
  12 `q_meas`), so the arm angle was a channel the robot cannot read. The node built 60-63 from `/joint_states`
  effort, which hobby servos do not report; the twin has no voltage -> torque link, so the actor could learn nothing
  useful from them, only a sim-to-real gap.
- **Dropped:** moving the channels out of the actor (60-dim input): same effect for ~5x the diff, and every
  ONNX and the node layout change; reading the real INA226 / NTC now: models unverified until the P0 bench.
- **Files:** `yuhou_policy_io.py`, `yuhou_rl_env.py`, `yuhou_rl_node.py`, tests, `CLAUDE.md`, `software/ai/README.md`,
  `.claude/agents/rl-control.md`

## 2026-12-20 — R5: command curriculum after the randomization curriculum
- **Chose:** `--cmd-curriculum` (with `--dr-curriculum`): the curriculum level goes on from 1 to 2 by the same
  fall-rate rule; past 1 it scales every sampled speed from `COMMAND["scale_start"]` (0.6) to 1 of its range.
- **Why:** Unitree's velocity task starts at half its top speed and widens it once the robot copes; one ladder
  reuses the existing window, fall-rate threshold, checkpoint field and log column.
- **Dropped:** a second, independent curriculum (own window and log column): more code, and two levels moving at
  once make a stalled run harder to read.
- **Files:** `yuhou_rl_config.py`, `yuhou_rl_env.py`, `train_yuhou_ppo.py`, `test/test_yuhou_rl.py`

## 2026-12-20 — Fixed evaluation: ten criteria
- **Chose:** `eval_yuhou_policy.py` scores ten criteria 0-100 and their mean: falls, vx / vy / wz tracking and foot
  slip with random commands at DR 1.0; survival of a 0.1 s push (6 directions x 4 / 7 / 10 N), ice (mu 0.3), an
  8 deg slope up and down, +0.25 kg on the base, and a dead FSR pad with 30 ms latency, walking at V_REF.
- **Why:** One number to watch for progress (the training campaign's stop rule), ten to see where a policy fails.
- **Found:** ice (even mu 0.08), payload (even +0.6 kg on a 0.46 kg base), torque at 50 %, 30 ms latency with
  double backlash and a command reversal neither fell s3 or s4 nor changed their tracking: the ~20 mm/s
  quasi-static gait is limited by pushes and slopes. The saturated criteria stay as regression guards.
- **Dropped:** survival x tracking for criteria 6-10 (it repeats the nominal tracking error); the old
  `eval_yuhou_benchmark.py` composite (its rough terrain moved the base, its latency criterion timed the Mac).
- **Files:** `eval_yuhou_policy.py`, `test/test_yuhou_policy_io.py`, `software/ai/README.md`

## 2026-12-20 — The evolution trainer and the old benchmark are gone
- **Chose:** delete `auto_train_yuhou_evolution.py`, `autonomous_locomotion_loop.py`, `evolution_tracker.py`,
  `evolution_knowledge_base.py` (+ its JSON), `eval_yuhou_benchmark.py`, `docs/engineering/rl_benchmark.md`, the
  16 generated stagnation reviews, the evolution GIFs and the README leaderboard and telemetry blocks.
- **Why:** They restarted every 80 iterations on a fixed 10M transformer, tuned settings by fixed rules, rewrote
  README.md themselves, and scored the retired twin. A campaign trainer that stops and reports when progress stalls
  replaces them; `eval_yuhou_policy.py` (ten criteria) is the yardstick. Git keeps the history.
- **Files:** the above, `humanoid_control/CMakeLists.txt`, `software/ai/README.md`

## 2026-12-20 — Training campaign: train nonstop, stop and report when it stalls
- **Chose:** `train_campaign.py` runs one PPO run (optional distill stage first) from a worktree at a tag and scores
  `policy_latest.onnx` every 500 iterations with the ten-criterion eval of the same tag. It stops the trainer and
  writes `diagnosis.md` (every generation, first / best / last per criterion, where to look first) when the mean
  has not gained 2 points in 6 generations, a criterion is 10 under its best twice running, the action std falls
  under 0.05, the clip fraction averages over 0.3 for a generation, or the trainer dies.
- **Why:** Long runs that no longer improve waste days; the owner asked for a stop and a look at what is missing
  or wrong, not more training.
- **Dropped:** tuning settings automatically after a stall (the evolution trainer did it by fixed rules and hid
  the cause); the diagnosis is for a person to read.
- **Files:** `train_campaign.py`, `test/test_train_campaign.py`, `humanoid_control/CMakeLists.txt`,
  `software/ai/README.md`

## 2026-12-20 — F2: a command near 0 stands, with no mode switch
- **Chose:** `ActionMap` scales the reference gait toward the standing pose by smoothstep(|cmd| / 0.1) (largest
  component in V_REF / W_REF units), slewed at most 1 per 0.5 s; the gait phase keeps running. While stopping it
  keeps the last stride as the amplitude fades. A `stand_still` reward (-1.0) under cmd ~0 charges the share of feet
  carrying no weight plus 1 - exp(-mean((q - stand) / 0.05)^2).
- **Why:** With cmd 0 the reference walked in place, so the policy had to learn to cancel a stepping gait to stand
  still; a mode switch would jump the joint commands.
- **Found:** switching the stride to the in-place walk at the stop jumped the hip pitch 11 deg in one step (fixed by
  holding the last stride). At full stride (0.056 m) the reference's own swing moves the knee 7-9 deg per 20 ms
  (370-470 deg/s, under the MG92B's ~600 deg/s): that is speed, not a jump, and F2 leaves it alone.
- **Dropped:** a stand mode chosen by a threshold on the command (a discontinuity at the threshold).
- **Files:** `yuhou_policy_io.py`, `yuhou_rl_reward.py`, `yuhou_rl_config.py`, `test/test_yuhou_rl.py`,
  `software/ai/README.md`

## 2026-12-20 — R6 step 1: a servo deadband apart from the gear backlash
- **Chose:** `sim_realism` drives only the error outside DEADBAND / 2 (0.5 deg wide, ~5 us of pulse, MEASURE,
  randomized x0.5-1.5 per episode): the actuator target is q + deadzone(target - q). The 1 deg play on the target
  stays, now for the gear backlash alone.
- **Why:** A hobby servo stops driving inside its deadband, so a loaded joint sags to the band's edge and a command
  step smaller than the band does nothing; the play operator did not model either.
- **Found:** with the torque-speed window a knee servo reaches 0.9 of its no-load speed, but an arm servo only 0.43:
  the shared kv 0.03 + damping 0.02 N.m.s/rad brake its 0.177 N.m. To revisit (kv scaled with stall) before the
  arms matter; not changed here.
- **Next:** R6 step 2, A/B of the action scale 0.08 vs 0.057 rad (stall / kp, the same for every joint since kp
  scales with stall), two campaigns from one tag on this model.
- **Files:** `sim_realism.py`, `test/test_sim_realism.py`

## 2026-12-20 — Servo kv and joint damping scale with the stall torque
- **Chose:** `yuhou_mujoco` sets kv = 0.0153 and joint damping = 0.0102 N.m.s/rad per N.m of stall (KV_PER_NM,
  DAMP_PER_NM), overriding the URDF's flat damping 0.02. The 1.961 N.m leg servos keep kv 0.03 / damping 0.02.
- **Why:** kv 0.03 + damping 0.02 on every joint held the 0.177 N.m arm servos to 0.43 of their no-load speed (the
  knee reaches 0.89); a servo's friction and back-EMF braking scale with its size. Now the elbow reaches 0.86.
- **Dropped:** changing `gen_urdf.py` (the URDF damping feeds the CAD pipeline and Pinocchio; the servo model lives
  in the MuJoCo builder, like kp).
- **Files:** `yuhou_mujoco.py`, `test/test_sim_realism.py`, `sim/mujoco/yuhou.xml` (regenerated; the committed copy
  was already stale against this MuJoCo's writer)

## 2026-12-23 — 140 mm feet and an MG92B hip yaw
- **Chose:** sole 120 → 140 mm (inner toe/heel chamfer 15 → 22 mm so the feet clear at 30° toe-out; FSRs follow
  the ends, ±44 → ±54 mm) and the hip yaw MG90S → MG92B (0.216 → 0.343 N.m, same micro pocket).
- **Why:** standing in the sim it now holds a 12° downhill (was 10°) and a 9 N push (was 8 N); the hip yaw, the only
  servo the policy saturates, drops from p99.9 0.78–1.00 to 0.47–0.70 of stall. Mass 1790 → 1811 g, BOM +259k VND.
- **Dropped:** lowering the battery (−3 mm CoM, +0.2°); DS3218/MG996R hip yaw (+85–95 g and a new pocket).
- **Open:** knee and hip-pitch still peak at stall at touchdown; old policies (s9–s12) are on the previous twin.
- **Files:** `leg.py`, `hardware.py`, `gen_docs.py`, `gen_manual.py`, BOM, regenerated URDF/MJCF/meshes/drawings.

## 2026-12-23 — HPS-4518SG on knee and hip roll; sole 15 mm wider outboard
- **Chose:** the Hiwonder HPS-4518SG (35 kg.cm at 5 V, 45 at 7.4 V; 39.2 assumed at 6 V) on the knees and hip
  rolls, same case and pocket as the DS3218; `leg.SOLE_OUT` 24 → 39 mm (sole 80.4 → 95.4 mm, outboard only).
- **Why:** a sweep of 15+ shape changes found none that lifts the knee and hip-roll margins (1.00 / 0.94, 0.94 / 0.88
  with the Light Armour) to 1.10; hip-roll torque is about mass × HIP_Y. The servo gives 1.57 / 1.68 with the
  armour. The wider sole was the best shape change per effort: side push +29 %, mid-step push +30–47 %.
- **Dropped:** narrower hips (feet clash in turns), ankle servos on a linkage, a lighter torso.
- **Open:** stall current 4.7 A per servo (two per leg ≈ 9.4 A) is over the 6 A leg trip and near the 8 A UBEC; the
  power path is being resized. All HPS values are UNMEASURED. BOM +1.39M VND.
- **Files:** `hardware.py`, `leg.py`, BOM, firmware `calibration.json`, `yuhou_policy_io.py` (STALL_A), tests.

## 2026-12-23 — Leg power path for the HPS-4518SG
- **Chose:** leg trip 6 → 7.5 A (200 ms); branch shunts R010 → R005 (16.4 A range); a new all-servo trip of 13 A
  for 200 ms on the battery lead; Amass MR30 plugs on the four HPS-4518SG (JR contacts ≈ 3 A vs 4.7 A stall).
  The 8 A UBEC, 7.5 A leg fuse, 20 AWG leg wire and the battery side stay.
- **Why:** with the RL loads × 1.4 a leg reaches a 6.09 A 200 ms max; 7.5 A clears it 1.23× and still trips two
  stalled HPS in ~215 ms. Derating rule for legs and battery is now 1.2 × (RL load × 1.4), not 2 × twin peak × 1.5
  (the demo gait reads ~60 % of what the policy draws); arms, neck and logic keep the 2× rule.
- **Dropped:** a 10 A leg fuse (breaks selectivity against the 15 A battery fuse).
- **Open:** UBEC continuous margin vs the trip is 1.07×; upgrade to a 15 A regulator if P0 measures > 5.5 A for
  200 ms. RL current figures predate the HPS. Firmware `config.h` values pending (firmware agent).
- **Files:** `hardware/electrical/tray/power_calc.py`/`.md`, `modules.csv`, tray and electrical READMEs.

## 2026-12-24 — Hip yaw: 6705ZZ bearing in the thrust ring
- **Chose:** a 6705ZZ (25×32×4) in the existing `thrust_ring`, inner race on a new Ø25 hub on the `yaw_bracket`;
  ring screws move to y ±18.8, `hip_mount`/ring skirts widen |y| 18 → 22 mm. No axis moves. +18.1 g, BOM +64k VND.
- **Why:** in the twin the hip-yaw joint carries p99 0.86–0.92 N·m bending (2.6× the MG92B stall torque), 11 N pull
  and 4.9 N side load; before, the PLA ring took only compression and the rest went through the servo spline. The
  bearing takes all of it; the servo sees yaw torque only (est. real peak 1.5–1.66 → ~1.0 of stall).
- **Found:** the gates' "peak 1.00 (l_hip_yaw)" names the first of tied joints; knees and ankle pitch saturate most.
- **Dropped:** a 2:1 gear stage (moves the servo 17 mm, changes tables and action scale); a DS3218-class hip yaw
  (+46 g per leg). The rare yaw peak (landing on one toe while spinning at 1.5× speed) is left to the gait.
- **Open:** race shoulders Ø27.0/Ø29.9 and 7 g are assumed (MEASURE); the sim still models a frictionless hinge.
- **Files:** `leg.py`, `hardware.py`, `audit.py`, generators, URDF/MJCF, docs, BOM.

## 2026-12-24 — Foot ribs and a 3 mm ankle-roll slab
- **Chose:** four 3.2 mm gussets on the outer faces of the ankle-roll uprights (20 mm high, falling to 1.5 mm at
  the sole edge, 2 mm fillets, the outboard pair splayed 35° to the toe and heel corners); the roll-servo pocket's
  top wall 2 → 3 mm (`ROLL_SLAB`). +9.5 g (robot 1869 g). `fea.py` shin stall now from the real knee servo.
- **Why:** FEA (CalculiX tet10, 3 × weight on the toe strip with ±0.3 × weight sideways; DS3218 ankle stall at
  toe or heel) had the foot at SF 0.22–0.39 and 8.7 mm deflection, failing at the upright roots. Now foot SF
  0.66–1.19, 3.1 mm; ankle block 0.38–0.72 → 0.51–0.93.
- **Open:** SF ≥ 2 is not reached (9 variants tried); that needs a thicker plate, a carbon/aluminium insert or
  cross ribs. The toe case loads the ankle 1.76× past the DS3218 stall, so it is conservative.
- **Files:** `leg.py`, `fea.py`, URDF/MJCF, docs, foot and ankle-block drawings.

## 2026-12-24 — Inner sole edge +4 mm, gait-based two-leg check, two-box foot collision
- **Chose:** `SOLE_IN` 4 mm (sole 95.4 → 99.4 mm, chamfer 22 → 26 mm on the same line, inner screws follow);
  `check.py` two_legs uses `TWO_LEG_YAW` from the gaits plus margin (one leg −12°/+18°, both legs ±9°); the
  twin's foot collides as two boxes spanning the chamfered sole instead of one bounding box. Robot 1875 g.
- **Why:** the dynamic gait left ~10 mm of inner ZMP margin; now ~14 mm. Gaits keep ≥ 5.6 mm foot-to-foot (turning).
- **Cost:** dyngait validate 1/63 → 2/63 falls (both full DR, seed 1); top open-loop forward speed 0.267 → 0.239
  m/s; toe- or heel-only single support 7.2 → 9.8 %. Not yet split between the wider sole and the new boxes.
- **Dropped:** the old two-leg yaw set (−15/+30° one leg, ±12° both), which no gait uses and which the wider feet
  hit; a convex-mesh foot (3-point floor contact); chamfer boxes (toe/heel-only share 15 %).
- **Open:** `software/ai/sim/foot_benchmark_yuhou.py` lengthens the first foot box, now only the outer one.
- **Files:** `leg.py`, `check.py`, `gen_urdf.py`, URDF/MJCF, docs, foot and sole drawings.

## 2026-12-25 — Styling refine P1–P6: rounded boxes, decks and pockets, navy print colour
- **Chose:** refine the existing parts only (owner: "tinh chỉnh, không đẻ ra cái mới"): leg boxes rounded (`ARM_R` 4 mm),
  deck corners `DECK_R` 5 mm, arm parts rounded, servo pocket rims rounded `POCKET_R` = wall with the bed edges
  chamfered `POCKET_CH` 1.17 mm, print colour navy in renders and manual. Robot 1875 → 1871 g.
- **Why:** softer, consistent silhouette without new parts; 1.17 mm keeps the full 2.0 mm wall across the bed corner
  (the 2 mm chamfer of the brief left 1.41 mm).
- **Dropped:** Light Armour shells (rejected by the owner, 2026-12-24); P7 left for later.
- **Checks:** `check.py` all OK (39/39 screws reachable, legs clear), pytest 127 passed.
- **Files:** `joint.py`, `leg.py`, `body.py`, `audit.py`, `gen_urdf.py`, `gen_manual.py`, `gen_docs.py`, `render.py`,
  `blender_render.py`, `drawings_parts.py`, URDF/MJCF, docs, drawings, manual steps.

## 2026-12-26 — Gate 1 stand sole lift measured outside pushes
- **Chose:** the stand check (no sole above `LIFT_MM` 5 mm) skips each push and the `PUSH_CLEAR_S` 1.0 s after it
  (owner: "chỉ tính lúc không bị đẩy thôi"). The 5 mm limit is unchanged.
- **Why:** s22 gen 0 lifted 6.1-6.6 mm only 0.1-0.5 s after a 6-7 N gate push (rocking onto a foot edge); with pushes
  off the largest lift was 0.13 mm, and the reference stand (action 0) lifts 6.65 mm under the same pushes.
- **Dropped:** keeping pushes in the window (it scored push recovery, which push and fall already score).
- **Files:** `eval_gates.py`.

## 2026-12-27 — Hip yaw servo MG92B → DS3218
- **Chose:** the DS3218 in the existing standard pocket for both hip yaw joints (owner: "chọn DS3218 đi", "ok, commit
  DS3218 đi"); stall 0.343 → 1.961 N.m at 6 V, yaw bearing 6705ZZ → 6706ZZ, leg-to-pelvis screws moved.
- **Why:** s22 and s23 hit 1.00 stall on l_hip_yaw in stance (the body yaws on the planted foot, the gait needs about
  1 N.m); the torque_limits reward in s23 did not remove the peak (mean 0.145 → 0.133), so it is a hardware limit.
- **Cost:** +122 g (1925 → 2047 g), +14 mm (570 → 584 mm), BOM +397k VND (11.37M). No new collision; the pose-17
  defect adds a 79 mm³ foot-to-pelvis contact.
- **Dropped:** FT9015M (1.18 N.m, compact, +3.15M VND); keeping the MG92B with only a reward penalty.
- **Files:** `hardware/mechanical/` (hardware.py, leg, joint, servo_fit, shell, body), generated drawings and docs,
  `yuhou_policy_io.py` STALL_A, `power_calc.md`.

## 2026-12-30 — MPU6050 ranges ±8 g and ±1000 °/s
- **Chose:** the firmware sets both ranges (raw 4096 / g and 32.8 / (deg/s)) and sets the IMU up again after a failed
  start or read; `GravityFilter` clips at the same ranges (owner: "ok đổi thang đo đi").
- **Why:** headroom in impacts and falls: at ±2 g only 1 g is left above gravity, and a clipped gyro loses tilt.
- **Measured:** no gain in normal walking in sim (tilt error RMS 1.91 vs 1.90 deg forward, 1.78 vs 1.77 walk and turn,
  6 episodes each, no fall); the fall case is not measured. Not built for ARM locally, not run on hardware.
- **Open:** a power dip too short to fail a read leaves the IMU asleep at the default ranges, undetected.
- **Files:** `board_stm32.cpp`, `controller.h`, firmware README, `yuhou_attitude.py`, `eval_attitude.py`.

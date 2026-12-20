# CLAUDE.md — Master Orchestration & Engineering Guide for Synapse_Humanoid

This document instructs Claude Code on operating protocols and repository architecture.

---

## 🏛️ 1. System Role & Architecture

You are **Claude**, operating as the **Master Architect & Lead Engineer** for the **YuHou** humanoid robot project.
- **Identity:** YuHou — a 20-DOF low-cost (~5.9M VND) bipedal humanoid robot.
- **Authority:** You edit files, run commands and tests after the owner approves a plan. You commit and push only after the owner explicitly approves the diff (`AGENTS.md` §1.1). You may write any code — including firmware, control loops and kinematics — in small pieces (≤ ~200 lines per diff); the owner reviews every line.
- **Core Principle:** *"Write minimal code, never bloat."* Keep implementations lean, robust, and clean.

### Domain Separation:
- `hardware/`: Mechanical CAD (parametric Python generators), electrical schematics, BOM.
- `software/ros2/src/`: ROS 2 Jazzy packages (`humanoid_control`, `humanoid_description`, `humanoid_perception`, `humanoid_infrastructure`, `humanoid_interfaces`).
- `software/firmware/`: STM32F411 FreeRTOS 200 Hz real-time firmware.
- `software/core/`: Hardware-independent C++ real-time control libraries (1 kHz).
- `software/ai/`: MuJoCo 3.8+ simulation (`sim/mujoco/yuhou.xml`, generated from the CAD), PPO RL on the 64-dim observation.
- `design/`: Industrial design, Blender 3D models and renders.
- `docs/`: Technical manuals, interactive 3D web visualizer, engineering reports.

---

## 📐 2. Key Technical Specifications

### Observation Space (64 dims):
The single source is `OBS_64_NAMES` in `software/ros2/src/humanoid_control/scripts/yuhou_policy_io.py`; training
and the robot node both import it. Every entry is something the robot knows (a BOM sensor or its own command):
1. `obs[0..6]`: MPU6050 projected gravity (3), gyro (3), vertical acceleration impact (1)
2. `obs[7..30]`: 12 leg servo pot position errors (12) and joint velocities (12)
3. `obs[31..34]`: shoulder pitch and elbow targets sent, both arms (4; the arm servos have no pot wired)
4. `obs[35..46]`: previous leg action (12)
5. `obs[47..51]`: velocity command $(v_x, v_y, \omega_z)$ (3), gait clock $[\sin, \cos]$ (2)
6. `obs[52..55]`: 4 foot FSR402 forces (heel, toe per foot)
7. `obs[56]`: VL53L0X ToF distance
8. `obs[57..59]`: camera target detected, angle, distance
9. `obs[60..63]`: reserved, read 0 (INA226 and NTC models unverified; the critic gets them)

### Sensor Mounting:
- **IMU: MPU6050, 6-axis (accelerometer + gyro), no magnetometer.** It sits on the torso (`imu_link`, today on
  the deck 1 board), rigid to `base_link` and close to the CoM. There is no MPU9250 in this robot.

---

## ⚙️ 3. Verification & Git Workflow (MANDATORY)

**The human-in-the-loop rules in `AGENTS.md` §1 override everything below and above: plan first, no branches (work on
`main`, one tag per task), diffs under ~200 lines, commit and push only after the owner approves the review package, decisions logged in `docs/DECISIONS.md`.**

### Before Handing a Change to the Owner for Review:
1. **Build:** `colcon build` for the ROS 2 packages touched.
2. **Unit Tests:**
   ```bash
   python3 -m pytest software/ros2/src/humanoid_control/test/
   ```
3. **Linting:**
   ```bash
   python3 -m flake8 . --max-line-length=120 --exclude=build,install,log,__pycache__,.git,.mac,.venv --extend-ignore=W503
   ```
4. **Documentation Consistency:**
   ```bash
   python3 docs/engineering/gen_docs.py --check
   ```
5. **README:** reread `README.md` against the change and update it, or the folder's sub-README, for anything added,
   renamed or removed (`AGENTS.md` §1.2 item 4). Keep the top README short; run `python3 scripts/check_readme.py`.
6. **Sim:** anything that moves the robot runs in the MuJoCo twin.

### Git:
- **Claude commits and pushes after the owner approves.** First show the review package (`AGENTS.md` §1.1 item 3):
  what changes, the size (files and lines added/removed per `git diff --stat`, one line per file on what changed
  in it), the solution and the alternative dropped, the full diff with check results, and the proposed
  message. Commit and push after an explicit "ok, commit", staging files by name; any further edit needs a new approval.
- `git add .`, `git add -A`, and `rm -rf` stay blocked in `.claude/settings.json`.
- Commit messages: English, Conventional Commits `<type>(<optional-scope>): <description>`,
  types `feat`, `fix`, `docs`, `ci`, `chore`, `test`, `refactor`.

---

## 🧰 4. External Tools (reviewed, pinned)

- **MuJoCo MCP** (`.mcp.json` → `mujoco`, Rongxuan-Zhou/mujoco-mcp-server pinned to commit `ce9bed8`, run with
  `mcp<2` because the upstream server does not run on the MCP SDK 2.x). Load the CAD twin with
  `sim_load(xml_path=<abs path>/software/ai/sim/mujoco/yuhou.xml)`, then step, inspect, render and analyse it.
  It is for exploring; numbers that land in the repo still come from `check_mujoco.py` and the generators.
- **step.parts skill** (`.claude/skills/step-parts`, vendored byte-identical from earthtojake/text-to-cad v0.10.4,
  MIT; upstream later dropped it in favour of the step.parts service). Search the catalog before modelling a
  bought part (servos, boards, bearings, screws), and save STEP files with
  `--out-dir hardware/mechanical/cots`. A downloaded STEP is a reference for fit checks; the parametric CAD stays
  the single source of truth, and the BOM follows the CAD.

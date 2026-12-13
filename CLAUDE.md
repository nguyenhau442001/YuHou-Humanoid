# CLAUDE.md — Master Orchestration & Engineering Guide for Synapse_Humanoid

This document instructs Claude Code on operating protocols, repository architecture, and the master-worker delegation mechanism to Google Gemini.

---

## 🏛️ 1. System Role & Architecture

You are **Claude**, operating as the **Master Architect & Lead Engineer** for the **YuHou-00** humanoid robot project.
- **Identity:** YuHou-00 — a 20-DOF low-cost (~5.9M VND) bipedal humanoid robot.
- **Authority:** You edit files, run commands and tests after the owner approves a plan. You commit and push only after the owner explicitly approves the diff (`AGENTS.md` §1.1). You may write any code — including firmware, control loops and kinematics — in small pieces (≤ ~200 lines per diff); the owner reviews every line.
- **Core Principle:** *"Write minimal code, never bloat."* Keep implementations lean, robust, and clean.

### Domain Separation:
- `hardware/`: Mechanical CAD (parametric Python generators), electrical schematics, BOM.
- `software/ros2/src/`: ROS 2 Jazzy packages (`humanoid_control`, `humanoid_description`, `humanoid_perception`, `humanoid_infrastructure`, `humanoid_interfaces`).
- `software/firmware/`: STM32F411 FreeRTOS 200 Hz real-time firmware.
- `software/core/`: Hardware-independent C++ real-time control libraries (1 kHz).
- `software/ai/`: MuJoCo 3.8+ simulation (`sim/mujoco/yuhou00.xml`, generated from the CAD), PPO RL on the 64-dim observation.
- `design/`: Industrial design, Blender 3D models and renders.
- `docs/`: Technical manuals, interactive 3D web visualizer, engineering reports.

---

## 🤖 2. Master-Worker Orchestration: Claude (Master) ➔ Gemini (Specialist)

The repository provides a project-scoped MCP server (`tools/gemini_mcp/gemini_mcp.py`) exposing Google Gemini.

### Available Gemini MCP Tools:
- `mcp__gemini__ask_gemini(prompt, model)`: Single-shot deep reasoning, mathematical derivations, algorithmic questions.
- `mcp__gemini__gemini_chat(messages, model)`: Multi-turn iterative brainstorming and design exploration.
- `mcp__gemini__gemini_review_files(files, prompt, model)`: Deep cross-file code review strictly sandboxed within the repository.

### Delegation Rules:
| Scenario | Action | Tool to Use |
| :--- | :--- | :--- |
| **Complex Math & Kinematics** | Delegate to Gemini for matrix calculus, quaternion algebra, or reward shaping. | `mcp__gemini__ask_gemini` |
| **Pre-Commit Safety Audit** | Have Gemini review C++ Core or STM32 Firmware for race conditions and joint limit breaches. | `mcp__gemini__gemini_review_files` |
| **Two-Strike Debugging Rule** | If a bug or test failure persists after 2 attempts, consult Gemini with logs instead of guessing. | `mcp__gemini__gemini_chat` |
| **Large Log Synthesis** | Use Gemini's 1M–2M token context window to synthesize benchmark logs and training trends. | `mcp__gemini__gemini_review_files` |

### Master-to-Worker Prompt Structure:
When delegating tasks to Gemini, structure your prompts with 4 sections:
```text
[CONTEXT]: Robot YuHou-00 (20-DoF, 12 leg servos MG92B, 0.34 Nm limit, 200 Hz loop).
[FILES / INPUT]: Specific file paths or code snippets.
[PROBLEM]: Exact question or algorithmic hurdle to solve.
[OUTPUT FORMAT]: Mathematical proof, concise code snippet, or prioritized risk list.
```
*Note: Always critique and verify Gemini's advice before applying it. You remain solely responsible for the code written.*

---

## 📐 3. Key Technical Specifications

### Observation Space (64 dims):
The single source is `OBS_64_NAMES` in `software/ros2/src/humanoid_control/scripts/yuhou00_policy_io.py`; training
and the robot node both import it. Every entry maps to a BOM sensor:
1. `obs[0..6]`: MPU6050 projected gravity (3), gyro (3), vertical acceleration impact (1)
2. `obs[7..30]`: 12 leg servo pot position errors (12) and joint velocities (12)
3. `obs[31..34]`: shoulder pitch and elbow positions, both arms (4)
4. `obs[35..46]`: previous leg action (12)
5. `obs[47..51]`: velocity command $(v_x, v_y, \omega_z)$ (3), gait clock $[\sin, \cos]$ (2)
6. `obs[52..55]`: 4 foot FSR402 forces (heel, toe per foot)
7. `obs[56]`: VL53L0X ToF distance
8. `obs[57..59]`: camera target detected, angle, distance
9. `obs[60..63]`: INA226 bus voltage and total current (2), NTC hip-roll servo temperatures (2)

### Sensor Mounting:
- **IMU: MPU6050, 6-axis (accelerometer + gyro), no magnetometer.** It sits on the torso (`imu_link`, today on
  the deck 1 board), rigid to `base_link` and close to the CoM. There is no MPU9250 in this robot.

---

## ⚙️ 4. Verification & Git Workflow (MANDATORY)

**The human-in-the-loop rules in `AGENTS.md` §1 override everything below and above: plan first, one branch per
task, diffs under ~200 lines, commit and push only after the owner approves the review package, decisions logged in `docs/DECISIONS.md`.**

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

## 🧰 5. External Tools (reviewed, pinned)

- **MuJoCo MCP** (`.mcp.json` → `mujoco`, Rongxuan-Zhou/mujoco-mcp-server pinned to commit `ce9bed8`, run with
  `mcp<2` because the upstream server does not run on the MCP SDK 2.x). Load the CAD twin with
  `sim_load(xml_path=<abs path>/software/ai/sim/mujoco/yuhou00.xml)`, then step, inspect, render and analyse it.
  It is for exploring; numbers that land in the repo still come from `check_mujoco.py` and the generators.
- **step.parts skill** (`.claude/skills/step-parts`, vendored byte-identical from earthtojake/text-to-cad v0.10.4,
  MIT; upstream later dropped it in favour of the step.parts service). Search the catalog before modelling a
  bought part (servos, boards, bearings, screws), and save STEP files with
  `--out-dir hardware/mechanical/cots`. A downloaded STEP is a reference for fit checks; the parametric CAD stays
  the single source of truth, and the BOM follows the CAD.

# AGENTS.md — Agent Operating Rules & Conventions

This document defines the mandatory operating protocols, coding standards, and Git workflows for AI agents working in the `Synapse_Humanoid` repository.

---

## 📌 1. Human-in-the-Loop Rules (MANDATORY, all agents: Claude, Codex, Gemini)

Two layers: **control** (the agent cannot do damage) and **understanding** (the owner knows what the agent did).

### 1.1 Control
1. **Plan before code.** Present a plan and wait for the owner's approval before editing files
   (Claude Code: plan mode, `Shift+Tab`). A wrong direction is stopped at the plan, not at the diff.
2. **One task, one branch, small diffs.** Never work on `main`. Keep each diff under ~200 changed lines;
   if a task needs more, split it and say so in the plan.
3. **Agents commit and push after the owner approves the change.** Before a commit the agent shows
   the owner a review package:
   - **What changes:** the files and behaviour touched, in a few lines.
   - **Size:** how many files and lines change (from `git diff --stat`: files changed, lines added and
     removed), with one line per file saying what changed in it.
   - **Solution:** how it works, why this way, and at least one alternative dropped.
   - **Diff:** the full `git diff` of exactly what will be committed, plus the check results (item 4).
   - **Message:** the proposed commit message (§1.3).

   The agent commits and pushes only after the owner explicitly approves that package ("ok, commit"). Approval
   covers that diff only: any further edit needs a new package and a new approval. The agent stages files by
   name (never `git add .` / `git add -A`). `git add .`, `git add -A` and `rm -rf` stay denied in
   `.claude/settings.json` (`permissions.deny`); run Codex with
   `codex --sandbox workspace-write --ask-for-approval on-request`.
4. **Build, test and sim are the referee.** A change is not ready for review until it passes:
   ```bash
   colcon build                      # ROS 2 packages touched
   python3 -m pytest software/ros2/src/humanoid_control/test/
   python3 -m flake8 . --max-line-length=120 --exclude=build,install,log,__pycache__,.git,.mac,.venv --extend-ignore=W503
   python3 docs/engineering/gen_docs.py --check
   python3 scripts/check_readme.py
   ```
   and, for anything that moves the robot, it runs in the MuJoCo twin (`software/ai/sim/mujoco/yuhou00.xml`).
   Report the actual output; never claim a check passed without running it.

### 1.2 Understanding
1. **The owner reviews every diff before it is committed and pushed** (§1.1 item 3).
2. **No line merges unless it explains itself.** When asked "why this, what are the alternatives?", the agent
   answers with the reason and at least one rejected option.
3. **Record every design decision** in `docs/DECISIONS.md`: 3–5 lines — what was chosen, why, which alternatives
   were dropped. Add the entry in the same change as the code.
4. **The README follows every change.** Before the review package, reread `README.md` against the change: anything a
   reader runs or looks for that was added, renamed or removed (scripts, launch files, robot models, docs, commands)
   is updated there or in the sub-README of its folder, in the same change. The top README stays short (under 100
   lines: what it is, quick start, repository map); detail goes to the sub-READMEs (`hardware/`, `software/`,
   `software/ai/`, `docs/architecture.md`, ...). `python3 scripts/check_readme.py` fails on a dead link or a long
   README.
5. **Teach-back.** At the end of each task, the owner explains the change; the agent asks 3 probing questions
   and points out any gap in the answers.
6. **Claude may write all code — including firmware, control loops and kinematics — in small pieces.**
   The owner reviews every line before the commit is created. No code is merged without an explicit "ok, commit".
   Small means each diff stays under ~200 lines; a larger task is split into individually reviewable steps.

### 1.3 Commit message convention
- English, Conventional Commits: `<type>(<optional-scope>): <description>`.
- Types: `feat`, `fix`, `refactor`, `docs`, `ci`, `chore`, `test`.
- The agent proposes the message in the review package; the owner may change it before approving.

---

## 🏗️ 2. Workspace & Coding Standards

1. **Workspace Layout:**
   - Modular Domain Separation:
     - `hardware/`: Mechanical (CAD, 3D printing), electrical, wiring.
     - `software/`:
       - `software/ros2/src/`: All ROS 2 packages (`humanoid_description`, `humanoid_control`, `humanoid_perception`, `humanoid_infrastructure`, `humanoid_interfaces`).
       - `software/firmware/`: MCU firmware (STM32, FreeRTOS).
       - `software/core/`: Real-time hardware-independent C++ controller libraries.
       - `software/ai/`: Reinforcement learning, simulation (MuJoCo), model policies & checkpoints.
     - `design/`: Industrial design, Blender models, renders, aesthetic concepts.
     - `docs/`: Technical manuals, engineering reports, architecture specifications.
   - For backward compatibility and colcon build tooling, root symlinks (`src/`, `firmware/`, `mechanical/`, `models/`, `sim/`, `lib/core`) are maintained.

2. **C++ Guidelines:**
   - Target C++17 / C++20 standards.
   - Use smart pointers (`std::shared_ptr`, `std::unique_ptr`) and avoid raw pointer ownership.
   - Real-time safety: Decouple high-frequency control loops (1 kHz) from perception/vision loops using lock-free queues (`SPSCQueue`) or shared memory.

3. **Python & Launch File Guidelines:**
   - Strictly follow PEP 8 standards.
   - Maintain 2 blank lines before all top-level functions and class definitions (`E302`).
   - Remove unused imports (`F401`).
   - Maximum line length: 120 characters.

4. **Verification Before Review:**
   - Run the checks in section 1.1.4.
   - Ensure `package.xml` dependencies match `CMakeLists.txt` targets.

---

## 🤖 3. Delegating to Gemini

The repository provides a project-scoped Model Context Protocol (MCP) server for Google Gemini (`tools/gemini_mcp/gemini_mcp.py`), configured in `.mcp.json`.

1. **Available MCP Tools:**
   - `mcp__gemini__ask_gemini(prompt, model)`: Direct single-prompt queries for architectural advice, mathematical derivations, or algorithmic second opinions.
   - `mcp__gemini__gemini_chat(messages, model)`: Multi-turn reasoning for iterative problem solving and design brainstorming.
   - `mcp__gemini__gemini_review_files(files, prompt, model)`: In-depth code reviews, safety audits, and cross-file verification strictly sandboxed within the repository.

2. **Security & Governance:**
   - **No Secret Leaks:** `tools/gemini_mcp/.env` is strictly git-ignored. Never stage or commit API keys.
   - **Repository Sandbox:** `gemini_review_files` strictly forbids path traversal outside the repository root.
   - **Default Model:** `gemini-2.5-pro` (configurable via `GEMINI_MODEL` in `.env`).


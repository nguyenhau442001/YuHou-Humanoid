# YuHou Humanoid

[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-blue)](https://docs.ros.org/en/jazzy/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.8%2B-orange)](https://mujoco.org)
![License](https://img.shields.io/badge/License-Apache_2.0-lightgrey)

Low-cost bipedal humanoids designed in code (parametric CAD → URDF → MuJoCo), built from parts sold in
Ho Chi Minh City. *Cute outside, capable inside. Made in Vietnam 🇻🇳.*

| <img src="docs/images/yuhou00.png" width="200" alt="YuHou-00 in MuJoCo"> | <img src="docs/images/dynamic_walk.gif" width="240" alt="YuHou-00 walking"> | <img src="docs/images/yuhou01/revb_views.png" width="300" alt="YuHou-01 views"> |
| :---: | :---: | :---: |
| YuHou-00, the CAD twin | YuHou-00 walking in MuJoCo | YuHou-01, the 1.74 m twin |

## Two robots

| Robot | What it is | Status | Start here |
| --- | --- | --- | --- |
| **YuHou-00** (main) | 570 mm servo humanoid, the robot that gets built: printable CAD, STM32 firmware, ROS 2, RL. Growing to 23 DoF with YuHou-01's waist yaw, 4-DoF arms and look | CAD and sim done; hybrid upgrade in progress | [architecture](docs/architecture.md) |
| **YuHou-01** (archived) | 1.74 m human-scale twin; YuHou-00 is its 1/3 scale. Kept as the reference design and for the [lessons](docs/learn/README.md) | Frozen at Rev.C2 | [Rev.C proposal](docs/engineering/yuhou01_revc_proposal.md) |

YuHou-00 at a glance (generated from the CAD by `docs/engineering/gen_docs.py`):

<!-- gen:readme_spec -->
| Height | Mass | DoF | Compute | Sensors | BOM |
| --- | --- | --- | --- | --- | --- |
| 570 mm | 1748 g | 20 (legs 2×6, arms 2×3, neck 2) | Radxa Zero 3W (Cortex-A55 + NPU) · STM32F411 (Cortex-M4) | IMU, camera, ToF, 2 mics, 4 foot FSRs | ≈ 9.49M VND |
<!-- /gen:readme_spec -->

## Quick start

```bash
make setup                 # .venv from uv.lock
make test                  # pytest, flake8, docs and sim checks (no ROS needed)
make demo                  # YuHou-01 replays the recorded "wave" take -> demo_wave.mp4
python3 software/ai/sim/mujoco/yuhou_webcam.py                        # YuHou-01 copies you from the webcam
python3 software/ros2/src/humanoid_control/scripts/yuhou00_visualizer.py   # YuHou-00 3D sim (K = kick, I = ice)
```

ROS 2, RViz2 and the macOS / Ubuntu setup: [Getting started](docs/getting_started.md).

## Repository map

| Path | What is inside |
| --- | --- |
| [`hardware/`](hardware/README.md) | Parametric CAD (`mechanical/`), electrical boards and wiring (`electrical/`), BOM |
| [`software/firmware/`](software/firmware/stm32f411/README.md) | STM32F411 FreeRTOS firmware, 200 Hz control loop and safety supervisor |
| [`software/core/`](software/core/) | Hardware-independent real-time C++ (trajectories, safety, protocol) |
| [`software/ros2/src/`](software/README.md) | ROS 2 Jazzy packages: control, description, perception, interfaces |
| [`software/ai/`](software/ai/README.md) | RL policies, observation space, benchmarks; MuJoCo twins in [`sim/mujoco/`](software/ai/sim/mujoco/README.md), dynamics in [`sim/pinocchio/`](software/ai/sim/pinocchio/README.md) |
| [`design/`](design/README.md) | Industrial design, Blender models, shell concepts |
| [`docs/`](docs/) | [Architecture](docs/architecture.md), [roadmap](docs/roadmap.md), [decisions](docs/DECISIONS.md), engineering reports |
| [`docs/learn/`](docs/learn/README.md) | Học lại từ gốc: short lessons (Vietnamese) on YuHou-01, each a script to run, the result and why |

## Contributing

Agents and people follow [`AGENTS.md`](AGENTS.md): plan first, one branch per task, small diffs, every decision in
[`docs/DECISIONS.md`](docs/DECISIONS.md). Every change that adds, renames or removes something a reader runs or
looks for also updates this README or the sub-README of its folder; `scripts/check_readme.py` keeps the links honest.

## License

Apache 2.0.

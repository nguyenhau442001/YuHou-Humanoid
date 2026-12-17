# Roadmap


<a id="1-platform-engineering-milestones"></a>
### 1. Platform Engineering Milestones

- [x] 20-DoF kinematic model, TF tree, and URDF/Xacro generators
- [x] MuJoCo native bridge + ROS 2 Jazzy integration on macOS
- [x] Blender Design C shell: visual meshes, mass budget (684 g), 3D print fit check
- [x] Apple Silicon M4 training acceleration (148k SPS MuJoCo, 769k SPS Metal MPS)
- [x] Goal-Conditioned PPO Locomotion & SOTA Hybrid Transformer policy
- [x] Real-time 50 Hz ONNX inference node & 3D Interactive Simulation
- [ ] P0 actuator bench: MG92B hip-roll thermal test & analog mux telemetry
- [ ] ZMP / LIPM footstep trajectory planner & closed-form leg IK
- [ ] micro-ROS UART communication between Radxa Zero 3W and STM32F411

<a id="2-personal-action-plan-4-month-embodied-ai-curriculum-todo-list"></a>
### 2. Personal Action Plan: 4-Month Embodied AI Curriculum (Todo-List)

A structured technical roadmap from spatial kinematics to hardware-in-the-loop Embodied AI deployment:

| Phase | Core Domain | Key Checklists & Hands-On Deliverables | Code Reference |
| :---: | :--- | :--- | :--- |
| **Month 1** | **Level 1 & 2: 3D Spatial Geometry & ROS 2** | • Master $3 \times 3$ Rotation Matrices, Shepperd Quaternions & SE(3) Homogeneous Transforms.<br/>• Derive closed-form leg IK geometrically ($\beta = \arccos\frac{d}{2L_1}$), verify singularity bounds.<br/>• Inspect URDF/Xacro, link coordinate trees (`REP-103`/`REP-120`) and RViz2 TF broadcasting. | [`yuhou_playback.py`](../software/ros2/src/humanoid_control/scripts/yuhou_playback.py)<br/>[`yuhou_gait.py`](../software/ros2/src/humanoid_control/scripts/yuhou_gait.py)<br/>[`yuhou_cad.urdf`](../software/ros2/src/humanoid_description/urdf/yuhou_cad.urdf) |
| **Month 2** | **Level 4: Bipedal Dynamics & MuJoCo Physics** | • Analyze Linear Inverted Pendulum Model ($T_c = \sqrt{z_c/g} = 121\text{ ms}$) and Pratt Capture Point.<br/>• Study Zero Moment Point (ZMP) stability criterion during single-support stance.<br/>• Run MuJoCo 1 kHz simulation (`yuhou.xml`), experiment with contact solvers, friction, and crash scenarios. | [`mass_budget.md`](engineering/mass_budget.md)<br/>[`check_mujoco.py`](../software/ai/sim/mujoco/check_mujoco.py)<br/>[`yuhou.xml`](../software/ai/sim/mujoco/yuhou.xml) |
| **Month 3** | **Level 5: Deep RL (PPO) & Sim-to-Real Transfer** | • Master Markov Decision Processes, Advantage Estimation (GAE), and PPO clipped objective.<br/>• Analyze 47-dim observation construction, reward shaping, and action rate filtering in `yuhou_rl_env.py`.<br/>• Train custom policy on Apple Silicon MPS; export and benchmark ONNX Runtime (< 500 μs latency). | [`train_yuhou_ppo.py`](../software/ros2/src/humanoid_control/scripts/train_yuhou_ppo.py)<br/>[`yuhou_rl_env.py`](../software/ros2/src/humanoid_control/scripts/yuhou_rl_env.py)<br/>[`model_registry.py`](../software/ros2/src/humanoid_control/scripts/model_registry.py) |
| **Month 4** | **Level 3: Real-Time Embedded Systems (M0/M1)** | • Study heterogeneous 2-domain architecture: Radxa Linux (planning) vs STM32 FreeRTOS (action).<br/>• Verify 200 Hz control loop, zero-allocation lock-free SPSC rings, and 1 ms IWDG safety supervisor.<br/>• Run automated `m0-accept` test suite over UART 921600 baud, confirm zero missed deadlines. | [`hardware_architecture.md`](engineering/hardware_architecture.md)<br/>[`m0_report.md`](engineering/m0_report.md)<br/>[`firmware/stm32f411`](../software/firmware/stm32f411) |

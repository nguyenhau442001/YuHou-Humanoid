# YuHou system architecture

The 570 mm, 20-DoF build: compute and real-time domains, power, dataflow, firmware pipeline and coordinate frames. Moved from the top-level README.

Core principle: **The application domain plans, the real-time domain acts.**

<a id="1-high-level-layered-architecture"></a>
### 🌐 1. High-Level Layered Architecture

The platform architecture is structured into **5 decoupled vertical tiers**, strictly separating high-level AI cognition and robotic middleware from hard real-time execution and physical mechatronics:

<p align="center">
  <img src="images/platform_architecture_5layers.svg" alt="Synapse Platform Architecture" width="100%"/>
</p>

| Layer | Tier Name | Core Responsibilities & Technologies | Execution Domain |
| :--- | :--- | :--- | :---: |
| **Layer 5** | **Applications & Cognition** | Goal-Conditioned RL Policy (Titan / ResNet), Behavior & Gait FSM, Vision & 3D Perception | Application (50 Hz) |
| **Layer 4** | **Robotics Framework** | ROS 2 Jazzy Core, `robot_state_publisher`, TF2 Dynamic Transforms, Telemetry & RViz2 | Host Middleware |
| **Layer 3** | **Native Core & Digital Twin** | MuJoCo 3.8+ Physics Engine, ONNX Runtime C++, Lock-Free SPSC Queues, Shared Memory IPC | Native Compute (1 kHz) |
| **Layer 2** | **Hardware Abstraction Layer (HAL)** | STM32F411 Firmware, FreeRTOS Deterministic Scheduler, S-Curve Trajectories, Safety Interlocks | Real-Time MCU (200 Hz) |
| **Layer 1** | **Hardware & Mechatronics** | 20-DoF Joint Actuators (DS3218/DS3225 legs, MG90S/SG90), MPU6050 IMU, 4× Foot FSRs, 2S LiPo & Dual Power Grid | Physical Foundation |

> Detailed hardware interconnects, firmware state machines, and real-time control pipelines for each layer are described in the sections below.

---

<a id="2-hardware-interconnect--power-grid"></a>
### ⚡ 2. Hardware Interconnect & Power Grid

Subsystems are visually color-coded: Host Compute (Blue), Real-Time MCU (Amber), PWM Actuator Drivers (Coral), and Telemetry Sensors (Purple).

```mermaid
flowchart TB
  subgraph APPHW["🖥️ Compute Domain · Radxa Zero 3W · RK3566"]
    RADXA["<b>Linux · ROS 2 Jazzy</b><br/>vision, planning, RL inference"]
    CAMH["📷 RGB-D Camera"] --> RADXA
    TOF["📡 ToF Distance Sensor"] --> RADXA
    MIC["🎤 Microphones × 2"] --> RADXA
    RADXA --> OLED["📺 OLED Face Display"]
  end

  RADXA <-->|"USART1 · PA9 / PA10 · 921600 8N1 · 3.3 V"| STM

  subgraph RTHW["⚙️ Real-Time Domain · STM32F411CEU6 Black Pill"]
    STM["<b>FreeRTOS Firmware</b><br/>200 Hz Control · Telemetry · Safety"]
  end

  STM -->|"I²C1 0x40 · OE PB0"| PCA1["🎛️ PCA9685 #1"]
  STM -->|"I²C1 0x41 · OE PB1"| PCA2["🎛️ PCA9685 #2"]
  PCA1 -->|"PWM 50 Hz"| LEGS["🦾 <b>12 Leg Servos</b><br/>DS3218 × 8 · DS3225 × 2 · MG90S × 2"]
  PCA2 -->|"PWM 50 Hz"| ARMS["🦾 <b>8 Arm + Neck Servos</b><br/>MG90S × 2 · SG90 × 6"]
  STM ---|"I²C2 0x44 / 0x45"| INA["⚡ INA226 × 2<br/>leg branch V / I sensing"]
  STM ---|"I²C2 0x68"| IMU["🧭 MPU6050 IMU<br/>pelvis top plate"]
  STM ---|"ADC PA0 · PB12–PB15"| MUX["🔀 CD74HC4067 Mux"]
  MUX --- POTS["📏 12 Leg Pot Wipers"]
  MUX --- FSR["👟 4 Foot FSRs"]
  STM ---|"ADC PA1 / PA2"| NTC["🌡️ NTC × 2<br/>hip-roll temperature"]
  LEGS -.- POTS

  %% Hardware Styling Palette
  style APPHW fill:#0c2d48,stroke:#2e8bc0,stroke-width:2px,color:#d1e8e2
  style RADXA fill:#145da0,stroke:#2e8bc0,stroke-width:1.5px,color:#ffffff
  style CAMH fill:#145da0,stroke:#2e8bc0,stroke-width:1px,color:#ffffff
  style TOF fill:#145da0,stroke:#2e8bc0,stroke-width:1px,color:#ffffff
  style MIC fill:#145da0,stroke:#2e8bc0,stroke-width:1px,color:#ffffff
  style OLED fill:#145da0,stroke:#2e8bc0,stroke-width:1px,color:#ffffff

  style RTHW fill:#4a2810,stroke:#e06d53,stroke-width:2px,color:#fdebd0
  style STM fill:#873e23,stroke:#e06d53,stroke-width:1.5px,color:#ffffff

  style PCA1 fill:#782939,stroke:#c94c4c,stroke-width:1.5px,color:#ffffff
  style PCA2 fill:#782939,stroke:#c94c4c,stroke-width:1.5px,color:#ffffff
  style LEGS fill:#4a1525,stroke:#9e2a2b,stroke-width:1.5px,color:#ffffff
  style ARMS fill:#4a1525,stroke:#9e2a2b,stroke-width:1.5px,color:#ffffff

  style INA fill:#3b0764,stroke:#a855f7,stroke-width:1px,color:#ffffff
  style IMU fill:#3b0764,stroke:#a855f7,stroke-width:1px,color:#ffffff
  style MUX fill:#3b0764,stroke:#a855f7,stroke-width:1px,color:#ffffff
  style POTS fill:#2e1065,stroke:#a855f7,stroke-width:1px,color:#ffffff
  style FSR fill:#2e1065,stroke:#a855f7,stroke-width:1px,color:#ffffff
  style NTC fill:#2e1065,stroke:#a855f7,stroke-width:1px,color:#ffffff
```

#### 🔋 Regulated Power Distribution Tree

```mermaid
flowchart LR
  BAT["🔋 <b>2S LiPo Battery</b><br/>7.4 V · 1100 mAh 30C"] --> FUSE["⚡ Fuse 10A + Reverse Protect"]
  FUSE --> UBEC["🔥 <b>6 V 8 A UBEC</b><br/>High-Current Actuator Rail"]
  FUSE --> BUCK["⚡ <b>5 V 3 A Buck</b><br/>Compute Rail"]
  FUSE --> LDO["⚡ <b>3.3 V LDO</b><br/>Clean Logic Rail"]
  UBEC -->|"6V Servo Power"| SERVOS["🦾 <b>20 Servos Rail</b><br/>12 Legs + 8 Arms"]
  UBEC -.->|"Current Sense"| INA2["📊 INA226 Telemetry"]
  BUCK -->|"5V USB-C"| RADXA2["🖥️ Radxa Zero 3W"]
  LDO -->|"3.3V VCC"| LOGIC["🧠 STM32 & Sensor Array"]

  %% Power Tree Styling
  style BAT fill:#422006,stroke:#eab308,stroke-width:2px,color:#fef08a
  style FUSE fill:#422006,stroke:#eab308,stroke-width:1.5px,color:#ffffff
  style UBEC fill:#431407,stroke:#f97316,stroke-width:2px,color:#ffedd5
  style SERVOS fill:#7c2d12,stroke:#ea580c,stroke-width:1.5px,color:#ffffff
  style INA2 fill:#3b0764,stroke:#a855f7,stroke-width:1px,color:#ffffff
  style BUCK fill:#082f49,stroke:#0ea5e9,stroke-width:2px,color:#e0f2fe
  style RADXA2 fill:#0369a1,stroke:#38bdf8,stroke-width:1.5px,color:#ffffff
  style LDO fill:#022c22,stroke:#10b981,stroke-width:2px,color:#d1fae5
  style LOGIC fill:#047857,stroke:#34d399,stroke-width:1.5px,color:#ffffff
```
*Schematics and complete BOM details in [docs/engineering/hardware_architecture.md](engineering/hardware_architecture.md).*

---

<a id="3-dataflow--firmware-pipeline-deep-dive"></a>
### 🔍 3. Dataflow & Firmware Pipeline (Deep-Dive)

<details>
<summary><b>▶️ Click here to inspect the wire-level ROS 2 topic graph and FreeRTOS firmware pipeline</b></summary>

<br/>

#### A. Application Software & ROS 2 Graph

```mermaid
flowchart TB
  subgraph APP["Application Domain · ROS 2 Jazzy (Mac / Ubuntu VM / Radxa Zero 3W)"]
    direction TB
    GAIT["<b>yuhou_gait.py</b><br/>demo gait: walk 8 steps, turn 60°, wave"]
    RL_NODE["<b>rl_locomotion_node</b><br/>ONNX Policy inference @ 50 Hz"]
    PLAY["<b>yuhou_playback.py</b><br/>kinematic playback, no physics"]
    RSP["<b>robot_state_publisher</b><br/>yuhou_cad.urdf"]
    RVIZ["<b>RViz2</b><br/>rviz/yuhou.rviz · fixed frame odom"]
    subgraph PERC["humanoid_perception"]
      CAM["camera_subscriber_node<br/>RGB-D sync"]
      ONNX["onnx_inference_node<br/>ONNX Runtime"]
    end
    INFRA["<b>humanoid_infrastructure</b><br/>SPSC queue · thread pool · shared-memory IPC"]
    HWI["<b>ros2_control hardware interface</b><br/>planned, M1"]
  end

  subgraph SIM["Physics Backends · Interchangeable Topics"]
    MJ["<b>MuJoCo 3.8+</b><br/>yuhou_mujoco_bridge.py · 1 ms steps"]
  end

  subgraph MCU["Real-Time Domain · STM32F411 · FreeRTOS"]
    FW["<b>firmware/stm32f411</b><br/>supervisor · control 200 Hz · comm · diagnostics"]
    CORE["<b>lib/core</b><br/>modes · safety · trajectory · link framing"]
  end

  GAIT -->|"/joint_trajectory_controller/joint_trajectory"| MJ
  GAIT -.->|"same trajectories"| HWI
  RL_NODE -.->|"/joint_trajectory_controller/joint_trajectory"| MJ
  MJ -->|"/joint_states · /odom · /imu · /clock"| RSP
  PLAY -->|"/joint_states · odom → base_link"| RSP
  RSP -->|"/tf"| RVIZ
  CAM -->|"frames"| INFRA
  ONNX -.->|"/humanoid/perception/detections_3d"| GAIT
  HWI <-.->|"UART 921600 · COBS + CRC-16<br/>Traj ↓ · State 100 Hz ↑ · Diag 1 Hz ↑<br/>micro-ROS from M1"| FW
  FW --- CORE
```

#### B. FreeRTOS Firmware Pipeline (200 Hz Deterministic Loop)

```mermaid
flowchart LR
  RX["USART1 RX DMA"] --> COMM
  COMM["<b>comm</b> · prio 3 · 1 ms<br/>frame decode / encode"] -->|"SPSC ring: Traj, Enable, ClearFault"| CTRL
  CTRL["<b>control</b> · prio 4 · 5 ms (200 Hz)<br/>sense → Controller → PWM"] -->|"seqlock snapshot: State"| COMM
  COMM --> TX["USART1 TX DMA"]
  CTRL -->|"cycle start / end (atomics)"| SUP
  SUP["<b>supervisor</b> · prio 5 · 1 ms<br/>deadline check"] --> OE["OE pins PB0 / PB1<br/>servo outputs on / off"]
  SUP --> IWDG["IWDG ≈ 50 ms<br/>MCU reset on a hang"]
  DIAG["<b>diagnostics</b> · prio 1 · 1 s<br/>timing, CPU, stacks, faults"] -->|"Diag"| COMM
```
*Details in [firmware/stm32f411/README.md](../software/firmware/stm32f411/README.md).*

</details>

## 📐 Kinematics & Coordinate Frames

<p align="center">
  <img src="../design/sketch_shell_a/images/frames.png" width="450" alt="TF frames">
</p>

Conforms to REP-103 (x forward, y left, z up) and REP-120. `base_link` sits at the middle of the two hip points (137 mm above the floor with straight legs), `imu_link` on the MPU6050 on deck 1. The picture above shows the retired 303 mm model; the frame names are the same.

One robot description, generated from the printable CAD (`hardware/mechanical/gen_urdf.py`):

| Model Target | Source File |
| :--- | :--- |
| ROS 2, RViz2, MoveIt, firmware joint table | [`src/humanoid_description/urdf/yuhou_cad.urdf`](../software/ros2/src/humanoid_description/urdf/yuhou_cad.urdf) |
| MuJoCo Engine | [`sim/mujoco/yuhou.xml`](../software/ai/sim/mujoco/yuhou.xml), built from the same URDF by `sim/mujoco/yuhou_mjcf.py` |

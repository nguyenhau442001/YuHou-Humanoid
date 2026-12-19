# software/ai: RL locomotion and simulation

Policies, observation and action spaces, benchmarks and training loops for YuHou. The MuJoCo twins live in [`sim/mujoco/`](sim/mujoco/README.md); Pinocchio (CoM, Jacobians, inverse dynamics on the
same URDF) in [`sim/pinocchio/`](sim/pinocchio/README.md).

**Parallel twins for RL.** `make parallel-sim` ([`sim/parallel_sim_yuhou.py`](sim/parallel_sim_yuhou.py)) runs N
copies of the YuHou twin standing and walking and reports env-steps/s, RTF, CPU/GPU load and memory, MuJoCo on CPU
threads against Genesis on the GPU (Metal on a Mac), plus Genesis's deviation from MuJoCo. On an M4 MacBook MuJoCo
wins (~350k vs 239k env-steps/s): [`parallel_sim.json`](../../docs/engineering/benchmark/parallel_sim.json),
decision in [`docs/DECISIONS.md`](../../docs/DECISIONS.md).


> **Status 2026-11-19: no trained policy.** Every policy below was trained on the retired 303 mm / 536 g twin and
> has been removed from `models/` (they stay in git history). The RL environment (`yuhou_rl_env.py`) now runs on the
> robot generated from the CAD (1083 g, 407 mm); its residual reference, `yuhou_gait.walk_continuous`, walks on it with
> zero action. Retrain before using `yuhou_rl_node.py`. The figures in this section describe the old twin.
>
> The pipeline is six files, one per block (all in `ros2/src/humanoid_control/scripts/`):
> 1 robot model `yuhou_rl_model.py`, 2 simulator `yuhou_rl_env.py` (env, scenes, worker processes),
> 3 observation/action `yuhou_policy_io.py`, 4 reward `yuhou_rl_reward.py`, 5 randomization `yuhou_rl_randomize.py`,
> 6 PPO `train_yuhou_ppo.py`. The numbers of blocks 4 and 5 (reward weights in a task and a style group,
> randomization ranges) live in `yuhou_rl_config.py`.
>
> Training and the node share one definition of what the policy sees and does (`yuhou_policy_io.py`; a test
> checks they match step for step). The INA226 and NTC inputs come from servo torque, FSR and ToF from MuJoCo
> contacts and rays, and commands are in units of the reference gait's speed (about 9 mm/s). To retrain:
>
> Training runs the envs in worker processes (`--workers`, default 8) and writes `runs/<tag>/ckpt_latest.pt`,
> `policy_latest.onnx` (observation normalizer included) and `train_log.csv` every `--save-interval` iterations;
> `--resume-checkpoint runs/<tag>/ckpt_latest.pt` continues a run, optimizer and normalizer included.
> `--robots-per-env K` spawns K robots on a 1 m grid in each MuJoCo scene; all of them feed the same PPO batch (on
> the M4 it is not faster: the per-robot Python, not the physics, is the cost).
> `--domain-rand --dr-curriculum --dr-start 0.2` ramps every randomization from nominal to full as the fall rate
> drops below 20 % (`dr_level` column in `train_log.csv`).
> Runs are compared with `eval_yuhou_policy.py runs/<a>/policy_latest.onnx runs/<b>/policy_latest.onnx`, not by
> their training reward: fixed seed, DR 1.0 and commands, 64 full episodes; fall rate, velocity tracking error
> (in V_REF / W_REF) and foot slip (mm/s). Baseline s3_omni: falls 0.73, tracking (0.84, 0.64, 1.39), slip 29 mm/s.
> By default (`--gpu-learner`, off with `--cpu`) the CPU and the GPU work together: the workers simulate the next
> rollout on the CPU while the PPO update runs on MPS (decoupled PPO for the one-update-old batch; ~12 % more
> steps/s on the M4).
>
> ```bash
> python3 src/humanoid_control/scripts/train_yuhou_ppo.py --arch mlp --perception --residual --straight-line \
>     --gpu-learner --num-envs 64 --workers 9 --constant-lr --iterations 1000000 --version-tag s1_flat_straight
> ros2 launch humanoid_description yuhou_mujoco.launch.py      # then: ros2 run humanoid_control yuhou_rl_node.py
> ```

End-to-End Goal-Conditioned RL Policy trained with hardware-accelerated MuJoCo and Apple Silicon Metal GPU (PyTorch MPS).

```mermaid
flowchart LR
  subgraph CPU["Multi-Threaded CPU (Apple M4 / Host)"]
    W1["MuJoCo Worker 1"]
    W2["MuJoCo Worker 2"]
    W8["MuJoCo Worker 8"]
  end

  subgraph GPU["Apple Silicon GPU (Metal / MPS)"]
    TENSORS["Zero-Copy Rollout Buffers<br/>(Unified Memory 16 GB)"]
    PPO["PPO Actor-Critic<br/>DeepRes / Transformer"]
    OPT["Metal Accelerated Update<br/>769k samples/s"]
  end

  subgraph DEPLOY["Deployment & Runtime"]
    ONNX_MODEL["yuhou_policy.onnx<br/>(< 1.0 ms inference)"]
    ROS_CTRL["ROS 2 Locomotion Node<br/>50 Hz JointTrajectory"]
  end

  CPU -->|148k steps/s| TENSORS
  TENSORS --> PPO
  PPO --> OPT
  OPT -->|Iterate| CPU
  OPT -.->|Export| ONNX_MODEL
  ONNX_MODEL --> ROS_CTRL
```

<!-- evolution:telemetry:start -->
### ⏱️ Autonomous Evolution Counter & Stagnation Self-Review
| Evolutionary Metric | Live Counter Value | Status / Description |
| :--- | :---: | :--- |
| **Cumulative Training Wall-Time** | **`22h 12m 59s`** | Total physical learning time across all generations |
| **Total Evolutionary Generations**| **`251 Generations`** | Number of candidate policies trained & evaluated |
| **Physics Experience Transitions**| **`47,185,920 steps`** | Total MuJoCo simulation steps gathered on Apple Metal |
| **Active World Champion Policy**  | **`v13.5_bidirectional_sprint_champion_rev96`** | **HLI-20: 65.3 / 100** · **19/20 Passed** |
| **10-Gen Stagnation Sentinel**    | **ACTIVE** | Auto-triggers 5 Pain Points &rarr; 25 Solutions &rarr; 5 Fixes |
| **Latest Stagnation Audit**       | [`docs/engineering/evolution_reviews/stagnation_review_gen_248.md`](../../docs/engineering/evolution_reviews/stagnation_review_gen_248.md) (5 Pain Points Analyzed & Solved) | Comprehensive diagnostic report on file |
<!-- evolution:telemetry:end -->

<a id="foundation-model-evaluation-matrix-multi-dimensional-benchmarking"></a>
### 🏆 Foundation Model Evaluation Matrix (Multi-Dimensional Benchmarking)

Mirroring frontier AI evaluation protocols (e.g. Anthropic Claude 3.5 Sonnet / OpenAI GPT-4o model cards), YuHou policies are benchmarked across a multi-dimensional matrix spanning **Environmental Disturbance Robustness (10 Criteria)**, **Biomechanical Human-Likeness (HLI-20 Suite)**, and **Edge Computational Latency**:

| Model Version / Architecture | Overall Score | HLI-20 Index | 20 Motions Passed | Roll Sway (RMS) | Violent Kick (0.08 Ns) | Ice Shock (μ=0.15) | Velocity Reversal | Slope (±10°) | 50% Payload (+280g) | Torque Sag (60%) | P99 Latency (M4) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **`v12.0_adaptive_pitch_sprint`** *(Deep ResNet)* | **95.0** | **59.4 / 100** | **18 / 20** (90%) | **2.5°** | 67% | 100% | 100% | 100% | 100% | 100% | **196 μs** | 2.14M |
| 🥈 **`v9.0_titan_transformer`** *(Multi-Stream TF)* | **96.2** | 53.7 / 100 | 8 / 20 (40%) | 3.8° | 75% | 100% | 100% | 100% | 100% | 100% | 647 μs | 6.67M |
| 🥉 **`v8.1_apex_titan`** *(Titan Deep ResNet)* | **95.6** | 51.4 / 100 | 7 / 20 (35%) | 4.1° | 71% | 100% | 100% | 100% | 100% | 100% | 616 μs | 7.15M |
| ⚡ **`v1.0_light_50iter`** *(Compact MLP Baseline)* | **97.5** | 56.8 / 100 | 13 / 20 (65%) | 3.6° | **83%** | 100% | 100% | 100% | 100% | 100% | **6 μs** | **46k** |
| 📐 **`Baseline Kinematic`** *(Analytical LIPM IK)* | 95.2 | 59.6 / 100 | 18 / 20 (90%) | 11.5° | 79% | 100% | 100% | 100% | 100% | 100% | 0.3 μs | N/A |

> **Active Model Symlink:** `models/yuhou_policy.onnx` points to **`v12.0_adaptive_pitch_sprint`** — achieving the lowest torso roll sway ($2.5^\circ$), agile forward sprint ($0.5\text{ m/s}$), and full slope compensation.

```bash
# Model Registry CLI:
python3 src/humanoid_control/scripts/model_registry.py activate v12.0_adaptive_pitch_sprint # Activate #1 Champion
python3 src/humanoid_control/scripts/model_registry.py activate v9.0_titan_transformer       # Activate #1 Transformer
python3 src/humanoid_control/scripts/model_registry.py activate v8.1_apex_titan              # Activate ResNet Champion
python3 src/humanoid_control/scripts/model_registry.py list                                  # List all registered policies

# Run 10-Criteria Violent Disturbance Benchmark across all models:
python3 src/humanoid_control/scripts/eval_yuhou_benchmark.py --compare baseline \
  src/humanoid_control/models/yuhou_policy_v1.0_light_50iter.onnx \
  src/humanoid_control/models/yuhou_policy_v8.1_apex_titan.onnx \
  src/humanoid_control/models/yuhou_policy_v9.0_titan_transformer.onnx \
  src/humanoid_control/models/yuhou_policy_v12.0_adaptive_pitch_sprint.onnx
```
*Full 10-criteria suite, 20-motion breakdown & throughput specs in [docs/engineering/rl_benchmark.md](../../docs/engineering/rl_benchmark.md).*

<a id="20-motion-canonical-benchmark--biomechanical-hli-20"></a>
### 🧬 20-Motion Canonical Benchmark & Biomechanical HLI-20

To evaluate true embodied humanoid agility, the robot is benchmarked across **20 canonical motions** measuring **20 biomechanical human-likeness parameters** (HLI-20 composite index):

| Motion Group | Tested Capabilities (20 Canonical Scenarios) |
| :--- | :--- |
| **Locomotion** | Straight Nominal Walk (0.2 m/s), High-Speed Sprint (0.5 m/s), Backward Walk (-0.2 m/s), Standing Vertical Jump |
| **Agility & Turning** | Side-Strafe Left & Right ($\pm 0.15$ m/s), Turn in Place Left & Right ($\pm 0.6$ rad/s), Emergency Brake (0.45 $\to$ 0 m/s) |
| **Terrain & Slopes** | Uphill Climb ($+10^\circ$), Downhill Descent ($-10^\circ$), Hurdle Obstacle Clearance |
| **Posture & Flexibility**| Crouch Walk ($H_0 = 80$ mm), Deep Squat & Stand (65 $\to$ 112 mm), Forward Bow ($30^\circ$), Lateral Lean ($\pm 15^\circ$), Single-Leg Balance |
| **Recovery & Safety** | Getup from Prone (face-down), Getup from Supine (face-up), Omnidirectional 10N Push Impulse Recovery |

```bash
# Run full 20-Motion Benchmark Suite & display 20-parameter HLI report:
python3 src/humanoid_control/scripts/humanoid_benchmark_20motions.py

# Launch nonstop self-improving training loop with warm-start checkpoint resuming:
python3 src/humanoid_control/scripts/autonomous_locomotion_loop.py --nonstop --target-hli 85.0
```

<a id="quasi-static-vs-dynamic-locomotion-anti-sway-benchmark"></a>
### ⚖️ Quasi-Static vs. Dynamic Locomotion (Anti-Sway Benchmark)

To solve the bipedal sway problem inherent in narrow support polygons ($45 \times 32\text{ mm}$ feet), the policy was trained with an upright tilt penalty $R_{\text{upright}} = -0.50 \cdot (\theta_{\text{roll}})^2 - 0.05 \cdot (\omega_{\text{roll}})^2$:

<div align="center">
  <img src="../../docs/images/gait_sway_comparison.gif" alt="Quasi-Static Gait vs Dynamic RL Locomotion Comparison" width="700">
</div>

| Gait Strategy | Max Roll Tilt ($\theta_{\text{roll, max}}$) | RMS Roll Sway | Dynamic Behavior | Physical Mechanism |
| :--- | :---: | :---: | :--- | :--- |
| **Quasi-Static Baseline** (`yuhou_gait.py`) | $\pm 11.46^\circ$ ($\pm 0.20\text{ rad}$) | $11.46^\circ$ | High lateral torso sway | Forces CoM shift directly over stance foot to avoid tipping |
| **Dynamic Policy** (`v9.1_upright_anti_sway`) | **$5.75^\circ$** | **$2.67^\circ$** | **Upright, steady walk (76.7% sway reduction)** | Momentum transfer & Capture Point foot placement to catch falling CoM |

<a id="mathematical-formulation-peak-64-in--32-out-whole-body-neural-policy"></a>
### 🔢 Mathematical Formulation: Peak 64-In / 32-Out Whole-Body Neural Policy

The policy network is deployed via **ONNX Runtime** at 50 Hz on the Radxa Zero 3W (or host macOS/Linux), executing an end-to-end mapping from a **64-dimensional sensory observation vector ($2^6 = 64$)** to a **32-dimensional whole-body action and adaptive control vector ($2^5 = 32$)**:

$$\mathbf{y}_t = \pi_{\boldsymbol{\theta}}(\mathbf{x}_t) \in [-1.0, 1.0]^{32}$$

```mermaid
flowchart LR
  subgraph IN["📥 Sensory Input Vector (X ∈ ℝ⁶⁴ · 256 Bytes · 2⁶)"]
    direction TB
    I1["<b>MPU6050 Balance:</b> Gravity (3) + Gyro (3)"]
    I2["<b>MPU6050 Impact:</b> Heel-Strike az Shock (1)"]
    I3["<b>12 Leg Joint Errors:</b> Δq (12)"]
    I4["<b>12 Leg Joint Velocities:</b> dq (12)"]
    I5["<b>4 Arm Joint Positions:</b> Swing Balance (4)"]
    I6["<b>Action History:</b> a_{t-1} Memory (12)"]
    I7["<b>ROS 2 Nav2:</b> /cmd_vel [vx, vy, wz] (3)"]
    I8["<b>Gait Clock:</b> [sin(φ), cos(φ)] (2)"]
    I9["<b>Foot Contacts:</b> 4× FSR402 + LMV358 (4)"]
    I10["<b>Laser Distance:</b> VL53L0X ToF (1)"]
    I11["<b>Camera Tracking:</b> Target + Angle + Dist (3)"]
    I12["<b>Power Telemetry:</b> INA226 Voltage & Current (2)"]
    I13["<b>Thermal Guard:</b> 2× NTC 10k Hip Servos (2)"]
  end

  subgraph MLP["🧠 Neural Policy Architecture (59,392 Parameters · ~232 KB)"]
    direction TB
    W1["<b>Dense Layer 1: W₁ [256 × 64]</b><br/>H₁ = ELU(W₁·X + b₁) · Proprioceptive Fusion"]
    W2["<b>Dense Layer 2: W₂ [128 × 256]</b><br/>H₂ = ELU(W₂·H₁ + b₂) · Balance Coordination"]
    W3["<b>Dense Layer 3: W₃ [64 × 128]</b><br/>H₃ = ELU(W₃·H₂ + b₃) · Joint Synergy"]
    W4["<b>Output Layer: W_out [32 × 64]</b><br/>Y = Tanh(W_out·H₃ + b_out)"]
    W1 --> W2 --> W3 --> W4
  end

  subgraph OUT["📤 Action & Adaptive Output (Y ∈ ℝ³² · 128 Bytes · 2⁵)"]
    direction TB
    subgraph WB["🦾 20-DoF Whole-Body Actuation [0..19]"]
      O1["<b>12 Leg Joints:</b> Hip/Knee/Ankle (12)"]
      O2["<b>6 Arm Joints:</b> Pitch/Roll/Elbow (6)"]
      O3["<b>2 Neck Joints:</b> Yaw/Pitch Gaze (2)"]
    end
    subgraph AC["⚙️ 12 Adaptive Controls [20..31]"]
      A1["<b>4× Anti-Backlash:</b> Pre-tension offsets (4)"]
      A2["<b>2× Vibration Filter:</b> α_legs, α_arms (2)"]
      A3["<b>4× Gait Modifiers:</b> Cadence, Lift, Height, Lean (4)"]
      A4["<b>2× Safety & Gimbal:</b> Torque cap, Camera gain (2)"]
    end
  end

  IN ==> W1
  W4 ==> OUT

  %% Vibrant High-Contrast Visual Palette
  style IN fill:#042f2e,stroke:#14b8a6,stroke-width:2.5px,color:#ccfbf1
  style I1 fill:#0e7490,stroke:#38bdf8,stroke-width:1.5px,color:#ffffff
  style I2 fill:#b45309,stroke:#f59e0b,stroke-width:1.5px,color:#ffffff
  style I3 fill:#1e40af,stroke:#60a5fa,stroke-width:1.5px,color:#ffffff
  style I4 fill:#1e3a8a,stroke:#3b82f6,stroke-width:1.5px,color:#ffffff
  style I5 fill:#581c87,stroke:#c084fc,stroke-width:1.5px,color:#ffffff
  style I6 fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#ffffff
  style I7 fill:#065f46,stroke:#10b981,stroke-width:1.5px,color:#ffffff
  style I8 fill:#115e59,stroke:#14b8a6,stroke-width:1.5px,color:#ffffff
  style I9 fill:#881337,stroke:#f43f5e,stroke-width:1.5px,color:#ffffff
  style I10 fill:#7c2d12,stroke:#f97316,stroke-width:1.5px,color:#ffffff
  style I11 fill:#0369a1,stroke:#0ea5e9,stroke-width:1.5px,color:#ffffff
  style I12 fill:#713f12,stroke:#eab308,stroke-width:1.5px,color:#ffffff
  style I13 fill:#7f1d1d,stroke:#ef4444,stroke-width:1.5px,color:#ffffff

  style MLP fill:#2e1065,stroke:#a855f7,stroke-width:3px,color:#faf5ff
  style W1 fill:#4c1d95,stroke:#c084fc,stroke-width:2px,color:#ffffff
  style W2 fill:#312e81,stroke:#818cf8,stroke-width:2px,color:#ffffff
  style W3 fill:#1e3a8a,stroke:#60a5fa,stroke-width:2px,color:#ffffff
  style W4 fill:#064e3b,stroke:#34d399,stroke-width:2.5px,color:#ffffff

  style OUT fill:#022c22,stroke:#10b981,stroke-width:2.5px,color:#f0fdf4
  style WB fill:#064e3b,stroke:#059669,stroke-width:2px,color:#ecfdf5
  style O1 fill:#047857,stroke:#6ee7b7,stroke-width:1.5px,color:#ffffff
  style O2 fill:#6b21a8,stroke:#d8b4fe,stroke-width:1.5px,color:#ffffff
  style O3 fill:#1d4ed8,stroke:#93c5fd,stroke-width:1.5px,color:#ffffff

  style AC fill:#451a03,stroke:#d97706,stroke-width:2px,color:#fffbeb
  style A1 fill:#92400e,stroke:#fcd34d,stroke-width:1.5px,color:#ffffff
  style A2 fill:#0f766e,stroke:#5eead4,stroke-width:1.5px,color:#ffffff
  style A3 fill:#9f1239,stroke:#fda4af,stroke-width:1.5px,color:#ffffff
  style A4 fill:#3730a3,stroke:#a5b4fc,stroke-width:1.5px,color:#ffffff
```

#### 1. Layer Weight Matrices ($64 \to 256 \to 128 \to 64 \to 32$)

All layers are powers of two, aligning with CPU L1/L2 cache lines (64 bytes) and GPU warp execution (32 threads):

| Layer | Dimensions | Weight Matrix Size | Bias | Activation | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Layer 1** | $64 \to 256$ | $\mathbf{W}_1 \in \mathbb{R}^{256 \times 64}$ (16,384) | $\mathbf{b}_1 \in \mathbb{R}^{256}$ | ELU | Multi-modal proprioceptive & sensor fusion |
| **Layer 2** | $256 \to 128$ | $\mathbf{W}_2 \in \mathbb{R}^{128 \times 256}$ (32,768) | $\mathbf{b}_2 \in \mathbb{R}^{128}$ | ELU | Whole-body dynamic balance & momentum transfer |
| **Layer 3** | $128 \to 64$ | $\mathbf{W}_3 \in \mathbb{R}^{64 \times 128}$ (8,192) | $\mathbf{b}_3 \in \mathbb{R}^{64}$ | ELU | Inter-joint synergy & coordination vector |
| **Output Layer** | $64 \to 32$ | $\mathbf{W}_{\text{out}} \in \mathbb{R}^{32 \times 64}$ (2,048) | $\mathbf{b}_{\text{out}} \in \mathbb{R}^{32}$ | Tanh | 20-DoF joint targets + 12 software adaptive parameters |

$$\mathbf{Y} = \operatorname{Tanh}\Big( \mathbf{W}_{\text{out}} \cdot \operatorname{ELU}\big( \mathbf{W}_3 \cdot \operatorname{ELU}( \mathbf{W}_2 \cdot \operatorname{ELU}( \mathbf{W}_1 \cdot \mathbf{X} + \mathbf{b}_1 ) + \mathbf{b}_2 ) + \mathbf{b}_3 \big) + \mathbf{b}_{\text{out}} \Big)$$

#### 2. Sensory Observation Decomposition ($\mathbf{X} \in \mathbb{R}^{64}$)

| Index | Signal Name | Qty | Hardware Sensor | Functional Purpose |
| :---: | :--- | :---: | :--- | :--- |
| `0..5` | `imu_gravity_[x,y,z]`, `imu_gyro_[r,p,y]` | 6 | MPU6050 (Head Crown) | Base gravity projection & angular rates |
| `6` | `imu_accel_z_impact` | 1 | MPU6050 ($a_z$ LPF 25 Hz) | Zero-latency heel-strike impact detection |
| `7..18` | `l/r_joint_pos_err_[0..5]` | 12 | Joint Potentiometers | 12 Leg position tracking errors ($\mathbf{q} - \mathbf{q}_{\text{nom}}$) |
| `19..30` | `l/r_joint_vel_[0..5]` | 12 | Numerical Differentiation | 12 Leg joint angular velocities |
| `31..34` | `l/r_arm_pos_[pitch,elbow]` | 4 | Arm Servos Encoders | Arm posture sensing for counter-yaw momentum |
| `35..46` | `prev_action_[0..11]` | 12 | Controller RAM Buffer | Previous leg action history (chatter suppression) |
| `47..49` | `cmd_vel_[vx,vy,wz]` | 3 | ROS 2 Nav2 (`/cmd_vel`) | High-level velocity locomotion target |
| `50..51` | `gait_phase_[sin,cos]` | 2 | Internal Phase Oscillator | Normalized cyclic gait clock ($[\sin\phi, \cos\phi]$) |
| `52..55` | `fsr_[l_heel,l_toe,r_heel,r_toe]` | 4 | FSR402 + LMV358 Op-Amp | Sigmoidal 4-point sole contact force |
| `56` | `tof_distance_obstacle` | 1 | VL53L0X ToF Laser | Ahead obstacle clearance (kinematic tilt compensated) |
| `57..59` | `cam_[detected,angle_x,distance]` | 3 | Radxa Zero 3W NPU Camera | Visual target tracking & waypoint bearing |
| `60..61` | `battery_voltage`, `total_current` | 2 | INA226 $I^2C$ Power Telemetry | Internal resistance ($R_{\text{int}} = 0.08\,\Omega$) sag compensation |
| `62..63` | `temp_[l,r]_hip_servo` | 2 | NTC 10 kΩ Thermistors | Hip-roll aluminum case thermal overload guard |

#### 3. Action Vector & 12 Software Adaptive Controls ($\mathbf{Y} \in \mathbb{R}^{32}$)

| Index | Target / Parameter Name | Qty | Execution Mechanism | Hardware Role |
| :---: | :--- | :---: | :--- | :--- |
| `0..11` | `leg_joints_[0..11]` | 12 | Position Offset ($\pm 0.15\text{ rad}$) | 12 Leg servo trajectories (Hip/Knee/Ankle) |
| `12..17` | `arm_joints_[0..5]` | 6 | Position Offset ($\pm 0.22\text{ rad}$) | 6 Arm servos (Pitch vung, Roll dang, Elbow co) |
| `18..19` | `neck_joints_[0..1]` | 2 | Position Offset + Gimbal | 2 Neck servos (Yaw orientation + Pitch stabilization) |
| `20..23` | `backlash_comp_[l/r_hip,l/r_ank]` | 4 | Pre-Tension Bias ($\pm 0.015\text{ rad}$) | Eliminates gear play during gait direction reversal |
| `24..25` | `filter_alpha_[legs,arms]` | 2 | Dynamic Low-Pass Filter $\alpha$ | Virtual software shock absorber suppressing resonance |
| `26` | `gait_cadence_scale` | 1 | Phase Step Modulator | Dynamically tunes walking tempo to floor traction |
| `27` | `step_clearance_lift` | 1 | Swing Trajectory Modifier | Raises foot clearance (up to $+3.5\text{ cm}$) over hurdles |
| `28` | `pelvis_height_offset` | 1 | CoM Height Modulation | Crouches pelvis during sprint to lower center of mass |
| `29` | `torso_lean_pitch` | 1 | Body Lean Bias | Adjusts forward lean for slope climbing/braking |
| `30` | `max_torque_compliance` | 1 | Motor Force Envelope | Compliant torque relaxation against joint stalls |
| `31` | `camera_gimbal_gain` | 1 | Dynamic Pitch Compensator | Stabilizes horizon for the forehead camera |

$$\mathbf{q}_{\text{target}} = \mathbf{q}_{\text{nominal}} + (\mathbf{Y}_{0..19} \odot \Delta \mathbf{q}_{\text{scale}}) + \mathbf{\Delta}_{\text{backlash}}$$

$$\text{PWM}_i (\mu\text{s}) = 1500 + \left( \mathbf{q}_{\text{target}, i} \times \frac{180}{\pi} \right) \cdot \frac{1000}{180}$$

---

<a id="kinematic-singularity-mitigation"></a>
### ⚠️ Kinematic Singularity Mitigation

Kinematic singularities occur when the leg Jacobian matrix $\mathbf{J}(\mathbf{q}) \in \mathbb{R}^{3 \times 3}$ loses rank ($\det(\mathbf{J}) \to 0$), demanding infinite joint velocity ($\dot{\mathbf{q}} = \mathbf{J}^{-1} \dot{\mathbf{x}} \to \infty$) for finite foot Cartesian velocity. YuHou implements a **4-tier defense architecture** against singularities:

```mermaid
flowchart TD
  S["<b>Kinematic Singularity Risks</b><br/>• Knee Lock-Out: θ_knee → 0° (Det(J) → 0)<br/>• Ankle Gimbal Lock<br/>• Out-of-Reach Workspace"]
  
  S --> D1["<b>1. Geometric Pre-Bent Offset (Nominal Crouch)</b><br/>H₀ = 87 mm < L₁ + L₂ = 90 mm<br/>Guarantees θ_knee ≥ 15° at all nominal phases"]
  S --> D2["<b>2. Closed-Form Sagittal IK Clamping</b><br/>d = min(√(x² + z²), L₁ + L₂ - 1e-6)<br/>Clamps domain before arccos() evaluation"]
  S --> D3["<b>3. Damped Least Squares (DLS / Levenberg-Marquardt)</b><br/>J† = Jᵀ (J Jᵀ + λ² I)⁻¹<br/>Trades minor position tracking error for bounded joint velocity"]
  S --> D4["<b>4. RL Soft Joint-Limit Penalty Barrier</b><br/>R_limit = -w · Σ max(0, |q_i| - q_safe)²<br/>Actor naturally stays inside high-manipulability zones"]
```

1. **Nominal Crouch Geometry ($H_0 < L_1 + L_2$):**
   Nominal hip-to-ankle height is clamped at $H_0 = 87\text{ mm}$ while total leg length is $L_1 + L_2 = 45 + 45 = 90\text{ mm}$. The knee is mechanically prevented from locking straight ($\theta_{\text{knee}} = 0$), preserving continuous non-zero Jacobian determinant $\det(\mathbf{J}) > 0$.
2. **Analytical IK Clamping (`yuhou_gait.py`):**
   ```python
   d = min(math.hypot(x, z), L1 + L2 - 1e-6)
   beta = math.acos(d / (2 * L1))  # Clamped argument strictly in [0, 1), preventing NaN
   ```
3. **Damped Inverse Jacobian (DLS):**
   In numerical inverse kinematics tasks, regularized pseudo-inversion ensures bounded torque and velocity near workspace boundaries:
   $$\mathbf{J}^\dagger = \mathbf{J}^T (\mathbf{J} \mathbf{J}^T + \lambda^2 \mathbf{I})^{-1}, \qquad \lambda^2 = \begin{cases} 0 & \text{if } \sigma_{\min} > \epsilon \\ \lambda_0^2 \left(1 - \frac{\sigma_{\min}}{\epsilon}\right)^2 & \text{otherwise} \end{cases}$$
4. **Reinforcement Learning Workspace Penalty:**
   The PPO reward function enforces a quadratic barrier penalty against joint limit proximity, conditioning the neural policy to exploit regions of maximum kinematic manipulability $w(\mathbf{q}) = \sqrt{\det(\mathbf{J}\mathbf{J}^T)}$.

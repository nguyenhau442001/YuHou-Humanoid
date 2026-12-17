# YuHou Humanoid: software

- **[`firmware/`](firmware/stm32f411/README.md)**: STM32F411 FreeRTOS firmware: 200 Hz control loop, safety
  supervisor, servo PWM, sensor ADC (pots, NTC, FSR), UART/USB link.
- **[`core/`](core/)**: hardware-independent real-time C++ (`lib/core`): trajectories, supervisor, ring buffers,
  seqlocks, protocol. Host-tested with `make -C software/core test`.
- **`ros2/src/`**: ROS 2 Jazzy workspace.
  - `humanoid_control`: YuHou-00 gait, MuJoCo bridge, RL env and inference node, playback, visualizer.
  - `humanoid_description`: CAD URDF, meshes, RViz and launch files.
  - `humanoid_perception`: webcam imitation (pose retarget for the arms and head).
  - `humanoid_infrastructure`, `humanoid_interfaces`: diagnostics, msg/srv/action definitions.
  - `humanoid_moveit_config`: MoveIt setup for the arms.
- **[`ai/`](ai/README.md)**: RL policies and benchmarks; the MuJoCo twin of YuHou-00 in
  [`ai/sim/mujoco/`](ai/sim/mujoco/README.md).

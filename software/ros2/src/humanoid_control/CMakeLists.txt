cmake_minimum_required(VERSION 3.8)
project(humanoid_control)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(humanoid_interfaces REQUIRED)
find_package(humanoid_infrastructure REQUIRED)

include_directories(include)

add_executable(joint_trajectory_bridge_node src/joint_trajectory_bridge_node.cpp)
ament_target_dependencies(joint_trajectory_bridge_node
  rclcpp
  trajectory_msgs
  sensor_msgs
  geometry_msgs
  humanoid_interfaces
  humanoid_infrastructure
)

install(TARGETS joint_trajectory_bridge_node
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/yuhou00_gait.py
  scripts/yuhou00_playback.py
  scripts/yuhou00_mujoco_bridge.py
  scripts/yuhou00_rl_node.py
  scripts/yuhou00_teleop.py
  scripts/train_yuhou00_ppo.py
  scripts/benchmark_yuhou00_sim.py
  scripts/model_registry.py
  scripts/eval_yuhou00_benchmark.py
  scripts/yuhou00_visualizer.py
  scripts/auto_train_yuhou00_evolution.py
  DESTINATION lib/${PROJECT_NAME}
)
# imported by yuhou00_mujoco_bridge.py and yuhou00_rl_node.py from the same folder
install(FILES
  scripts/yuhou00_mujoco.py
  scripts/yuhou00_rl_env.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY config launch models
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_yuhou00_playback test/test_yuhou00_playback.py TIMEOUT 120)
  ament_add_pytest_test(test_yuhou00_mujoco test/test_yuhou00_mujoco.py TIMEOUT 300)
  ament_add_pytest_test(test_yuhou00_rl test/test_yuhou00_rl.py TIMEOUT 120)
  ament_add_pytest_test(test_yuhou00_teleop test/test_yuhou00_teleop.py TIMEOUT 60)
endif()

ament_export_include_directories(include)
ament_package()

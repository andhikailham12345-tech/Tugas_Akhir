cmake_minimum_required(VERSION 3.8)
project(mpc_dynamic_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Find dependencies ─────────────────────────────────────────────────────────
find_package(ament_cmake      REQUIRED)
find_package(rclcpp           REQUIRED)
find_package(std_msgs         REQUIRED)
find_package(geometry_msgs    REQUIRED)
find_package(nav_msgs         REQUIRED)
find_package(sensor_msgs      REQUIRED)
find_package(vision_msgs      REQUIRED)
find_package(ackermann_msgs   REQUIRED)
find_package(carla_msgs       REQUIRED)

set(DEPS
  rclcpp
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  vision_msgs
  ackermann_msgs
  carla_msgs
)

# ── Install Python scripts ────────────────────────────────────────────────────
install(PROGRAMS
  scripts/mpc_optimizer.py
  scripts/throttle_pi.py
  scripts/steer_pi.py
  scripts/vehicle_commander.py
  scripts/vehicle_dynamics.py
  scripts/path_planner.py
  scripts/energy_monitor.py
  scripts/simple_path_follower.py
  DESTINATION lib/${PROJECT_NAME}
)

# ── Install config & launch ───────────────────────────────────────────────────
install(DIRECTORY
  launch/
  DESTINATION share/${PROJECT_NAME}/launch
)
install(DIRECTORY
  config/
  DESTINATION share/${PROJECT_NAME}/config
)
install(DIRECTORY
  data/
  DESTINATION share/${PROJECT_NAME}/data
)

ament_package()

cmake_minimum_required(VERSION 3.8)
project(tahiti_b1_motion)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

# Python package containing motion_player.py.
ament_python_install_package(${PROJECT_NAME})

# Entry-point script (thin wrapper that calls motion_player:main).
install(PROGRAMS
  scripts/motion_player
  DESTINATION lib/${PROJECT_NAME}
)

# Launch files and RViz config.
install(DIRECTORY
  launch
  rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()

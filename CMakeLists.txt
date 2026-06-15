cmake_minimum_required(VERSION 3.8)
project(uwb)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)

# 寻找 Eigen3 矩阵库
find_package(Eigen3 REQUIRED)

# 添加可执行文件
add_executable(uwb_kf_node src/uwb_kf_node.cpp)

# 链接 Eigen3 头文件
target_include_directories(uwb_kf_node PUBLIC
  $<BUILD_INTERFACE:${EIGEN3_INCLUDE_DIRS}>
)

# 链接 ROS 2 依赖
ament_target_dependencies(uwb_kf_node rclcpp geometry_msgs)

install(TARGETS
  uwb_kf_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()

cmake_minimum_required(VERSION 3.15)
project(BVHAssignment CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(bvh_assignment src/main.cpp src/geometry.h src/bvh.h "src/kd-tree.h" "src/grid.h" "src/octree.h")

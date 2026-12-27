cmake_minimum_required(VERSION 3.18)
project(swim LANGUAGES CXX)

include(cmake/swim.cmake)
add_executable(main-model main-model.cpp)
target_link_libraries(main-model PRIVATE swim::solver)
set_target_properties(main-model PROPERTIES SUFFIX ".out")

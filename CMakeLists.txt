cmake_minimum_required(VERSION 3.18)
project(vertex LANGUAGES CXX)

include(cmake/vertex.cmake)
add_executable(main-model main-model.cpp)
target_link_libraries(main-model PRIVATE vertex::solver)
set_target_properties(main-model PROPERTIES SUFFIX ".out")

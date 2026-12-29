cmake_minimum_required(VERSION 3.18)
project(swim_symmetry LANGUAGES CXX)

# Keep "cmake -S symmetry" and the existing archive name working for C++ users.
if(NOT TARGET crystal_symmetry::core)
  include(../vendor/crystal-symmetry/cmake/use.cmake)
  set_target_properties(crystal_symmetry_core PROPERTIES
    OUTPUT_NAME swim_symmetry ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()
add_custom_target(swim_symmetry ALL DEPENDS crystal_symmetry::core)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(CTest)
endif()
if(BUILD_TESTING)
  get_target_property(crystal_source crystal_symmetry::core SOURCE_DIR)
  add_executable(test_symmetry "${crystal_source}/tests/symmetry.cpp")
  target_link_libraries(test_symmetry PRIVATE swim::symmetry)
  add_test(NAME symmetry COMMAND test_symmetry)
endif()

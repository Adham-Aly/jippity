cmake_minimum_required(VERSION 3.18)
project(jippity_one CXX)

# libtorch 2.16 requires C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Lets clangd (editor diagnostics) find the include paths, via build/compile_commands.json.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_PREFIX_PATH "${CMAKE_SOURCE_DIR}/third_party/libtorch")
find_package(Torch REQUIRED)

add_executable(jippity main.cpp)
target_link_libraries(jippity "${TORCH_LIBRARIES}")

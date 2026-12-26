cmake_minimum_required(VERSION 3.24)
project(bruh_sim_bindings LANGUAGES CXX)

include(FetchContent)
find_package(Python REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
  OUTPUT_VARIABLE xla_include
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)

option(SIM_ENABLE_CUDA "Build Sim with CUDA support" OFF)
if(SIM_ENABLE_CUDA)
  enable_language(CUDA)
endif()

FetchContent_Declare(sim
  GIT_REPOSITORY https://github.com/SlyDucc/sim.git
  GIT_TAG "${SIM_REVISION}"
  GIT_SUBMODULES ""
)
FetchContent_MakeAvailable(sim)

add_library(enn_physics SHARED bindings/sim/ffi.cpp bindings/sim/environment.cpp)
target_include_directories(enn_physics SYSTEM PRIVATE "${xla_include}")
target_link_libraries(enn_physics PRIVATE sim::sim)
target_compile_options(enn_physics PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
set_target_properties(enn_physics PROPERTIES CXX_EXTENSIONS OFF)
if(SIM_ENABLE_CUDA)
  target_sources(enn_physics PRIVATE bindings/sim/downhill.cu)
  target_compile_options(enn_physics PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  target_compile_definitions(enn_physics PRIVATE SIM_CUDA)
  target_include_directories(enn_physics SYSTEM PRIVATE "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
  target_link_libraries(enn_physics PRIVATE sim::cuda)
  set_target_properties(enn_physics PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Static)
endif()
install(TARGETS enn_physics LIBRARY DESTINATION sim)

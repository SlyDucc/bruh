cmake_minimum_required(VERSION 3.24)
project(bruh_sim_bindings LANGUAGES CXX)

include(FetchContent)
find_package(Python REQUIRED COMPONENTS Interpreter)
if(NOT DEFINED SIM_REVISION)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c [=[
import tomllib
with open("pyproject.toml", "rb") as project:
    print(tomllib.load(project)["tool"]["scikit-build"]["cmake"]["define"]["SIM_REVISION"])
]=]
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE SIM_REVISION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
  )
endif()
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

add_library(bruh_senses STATIC bindings/sim/observe.cpp)
target_include_directories(bruh_senses PUBLIC bindings/sim)
target_link_libraries(bruh_senses PUBLIC sim::sim)
target_compile_options(bruh_senses PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
set_target_properties(bruh_senses PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(bruh_senses PRIVATE OpenMP::OpenMP_CXX)
endif()

add_library(enn_physics SHARED bindings/sim/ffi.cpp bindings/sim/environment.cpp)
# A local FetchContent override can differ from the requested pin or have no Git metadata.
execute_process(COMMAND git rev-parse --show-prefix WORKING_DIRECTORY "${sim_SOURCE_DIR}"
  OUTPUT_VARIABLE sim_prefix OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE sim_git ERROR_QUIET)
if(sim_git EQUAL 0 AND sim_prefix STREQUAL "")
  execute_process(COMMAND git describe --always --abbrev=40 --dirty --exclude "*"
    WORKING_DIRECTORY "${sim_SOURCE_DIR}" OUTPUT_VARIABLE sim_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(sim_commit MATCHES "^[0-9a-f]+(-dirty)?$")
    set_source_files_properties(bindings/sim/ffi.cpp PROPERTIES COMPILE_DEFINITIONS "SIM_SOURCE_ID=\"${sim_commit}\"")
  endif()
endif()
target_include_directories(enn_physics SYSTEM PRIVATE "${xla_include}")
target_link_libraries(enn_physics PRIVATE sim::sim bruh_senses)
target_compile_options(enn_physics PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
set_target_properties(enn_physics PROPERTIES CXX_EXTENSIONS OFF)
if(SIM_ENABLE_CUDA)
  target_sources(enn_physics PRIVATE bindings/sim/downhill.cu bindings/sim/observe.cu)
  set_source_files_properties(bindings/sim/observe.cu PROPERTIES COMPILE_OPTIONS --fmad=false)
  target_compile_options(enn_physics PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  target_compile_definitions(enn_physics PRIVATE SIM_CUDA)
  target_include_directories(enn_physics SYSTEM PRIVATE "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
  target_link_libraries(enn_physics PRIVATE sim::cuda)
  set_target_properties(enn_physics PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Static)
endif()
install(TARGETS enn_physics LIBRARY DESTINATION sim)

if(NOT SKBUILD)
  include(CTest)
  if(BUILD_TESTING)
    add_executable(senses_test tests/cpp/senses_test.cpp)
    target_link_libraries(senses_test PRIVATE bruh_senses)
    target_compile_options(senses_test PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    set_target_properties(senses_test PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME senses_test COMMAND senses_test)
    if(SIM_VERIFY_CONTRACTS)
      find_path(Z3_INCLUDE_DIR z3++.h REQUIRED)
      find_library(Z3_LIBRARY z3 REQUIRED)
      add_executable(senses_proofs tests/cpp/senses_proofs.cpp)
      target_include_directories(senses_proofs SYSTEM PRIVATE "${Z3_INCLUDE_DIR}")
      target_link_libraries(senses_proofs PRIVATE bruh_senses "${Z3_LIBRARY}")
      target_compile_options(senses_proofs PRIVATE -Wall -Wextra -Wpedantic)
      set_target_properties(senses_proofs PROPERTIES CXX_EXTENSIONS OFF)
      add_test(NAME senses_proofs COMMAND senses_proofs)
    endif()
  endif()
endif()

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

add_library(bruh_senses STATIC bindings/observe.cpp)
target_include_directories(bruh_senses PUBLIC bindings)
target_link_libraries(bruh_senses PUBLIC sim::sim)
target_compile_options(bruh_senses PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
set_target_properties(bruh_senses PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(bruh_senses PRIVATE OpenMP::OpenMP_CXX)
endif()

# Sim exposes name-to-ID lookups. The inverse list labels the viewer palette and saved maps.
file(READ "${sim_SOURCE_DIR}/src/catalog/catalog.inc" catalog_source)
string(REGEX MATCH "constexpr std::string_view kNames[^;]*;" material_names "${catalog_source}")
if(NOT material_names)
  message(FATAL_ERROR "Cannot find the linked Sim material names")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/material_names.h" "${material_names}\n")

add_library(_bruh SHARED bindings/random.cpp bindings/catalog.cpp bindings/environment.cpp bindings/feedback.cpp)
target_include_directories(_bruh PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
# A local FetchContent override can differ from the requested pin or have no Git metadata.
execute_process(COMMAND git rev-parse --show-prefix WORKING_DIRECTORY "${sim_SOURCE_DIR}"
  OUTPUT_VARIABLE sim_prefix OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE sim_git ERROR_QUIET)
if(sim_git EQUAL 0 AND sim_prefix STREQUAL "")
  execute_process(COMMAND git describe --always --abbrev=40 --dirty --exclude "*"
    WORKING_DIRECTORY "${sim_SOURCE_DIR}" OUTPUT_VARIABLE sim_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(sim_commit MATCHES "^[0-9a-f]+(-dirty)?$")
    target_compile_definitions(_bruh PRIVATE "SIM_SOURCE_ID=\"${sim_commit}\"")
  endif()
endif()
set_target_properties(_bruh PROPERTIES PREFIX "")
target_link_libraries(_bruh PRIVATE sim::sim bruh_senses)
target_compile_options(_bruh PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>)
set_target_properties(_bruh PROPERTIES CXX_EXTENSIONS OFF)
if(SIM_ENABLE_CUDA)
  target_sources(_bruh PRIVATE bindings/observe.cu bindings/feedback.cu)
  set_source_files_properties(bindings/observe.cu bindings/feedback.cu bindings/random.cpp
    PROPERTIES LANGUAGE CUDA COMPILE_OPTIONS --fmad=false)
  target_compile_options(_bruh PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  target_compile_definitions(_bruh PRIVATE SIM_CUDA)
  target_include_directories(_bruh SYSTEM PRIVATE "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
  target_link_libraries(_bruh PRIVATE sim::cuda)
  set_target_properties(_bruh PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Static)
endif()
install(TARGETS _bruh LIBRARY DESTINATION evolutionary_neural_networks)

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

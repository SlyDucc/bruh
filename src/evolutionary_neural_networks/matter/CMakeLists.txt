# Build the optional physics kernels against the active JAX installation.
cmake_minimum_required(VERSION 3.24)
project(enn_physics LANGUAGES CXX CUDA)
find_package(Python REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
    OUTPUT_VARIABLE jax_include
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

add_library(enn_physics SHARED
    chemistry/fire.cu
    chemistry/react.cu
    physics/charge.cu
    physics/heat.cu
    physics/move/downhill.cu
    physics/move/move.cu
    physics/support.cu
)
target_include_directories(enn_physics SYSTEM PRIVATE "${jax_include}")
set_target_properties(enn_physics PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Static
)

# Build the optional movement kernels against the active JAX installation.
cmake_minimum_required(VERSION 3.24)
project(enn_move LANGUAGES CXX CUDA)
find_package(Python REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
    OUTPUT_VARIABLE jax_include
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

add_library(enn_move SHARED downhill.cu move.cu)
target_include_directories(enn_move SYSTEM PRIVATE "${jax_include}")
set_target_properties(enn_move PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Static
)

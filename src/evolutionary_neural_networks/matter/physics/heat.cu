// Diffuse heat through the six faces of each cell with a table of thermal shares per material pair.

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

struct Grid {
  const uint8_t* material;
  const uint16_t* temp;
  const float* shares;
  unsigned materials;
  unsigned nx;
  unsigned ny;
  unsigned nz;

  __device__ float degrees(size_t index) const { return __uint_as_float(static_cast<unsigned>(temp[index]) << 16u); }

  __device__ unsigned id(size_t index) const { return min(static_cast<unsigned>(material[index]), materials - 1); }
};

__global__ void heat_kernel(Grid g, size_t count, float* out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned yz = g.ny * g.nz;
  const unsigned volume = g.nx * yz;
  const size_t world = i / volume;
  const unsigned cell = i % volume;
  const unsigned x = cell / yz;
  const unsigned y = (cell / g.nz) % g.ny;
  const unsigned z = cell % g.nz;
  const float* shares = g.shares + (world * g.materials + g.id(i)) * g.materials;
  const float temp = g.degrees(i);

  // Match FACE_NEIGHBOR_SLICES, including the replicated edge at each face.
  const size_t neighbors[] = {x + 1 < g.nx ? i + yz : i, x ? i - yz : i,           y + 1 < g.ny ? i + g.nz : i,
                              y ? i - g.nz : i,          z + 1 < g.nz ? i + 1 : i, z ? i - 1 : i};
  float delta = 0.0f;
#pragma unroll
  for (const size_t j : neighbors) {
    // Keep the product rounding before the sum for JAX replay (test_heat_batched_replay).
    delta = __fadd_rn(delta, __fmul_rn(shares[g.id(j)], g.degrees(j) - temp));
  }
  out[i] = temp + delta;
}

using Material = ffi::Buffer<ffi::U8>;
using Temperature = ffi::Buffer<ffi::BF16>;
using Floats = ffi::Buffer<ffi::F32>;

ffi::Error heat(cudaStream_t stream, Material material, Temperature temp, Floats shares,
                ffi::ResultBuffer<ffi::F32> out) {
  const auto shape = material.dimensions();
  const auto table = shares.dimensions();
  if (shape.size() < 3 || shape != temp.dimensions() || shape != out->dimensions() ||
      table.size() + 1 != shape.size() || shape.first(shape.size() - 3) != table.first(table.size() - 2)) {
    return ffi::Error::InvalidArgument("enn_heat expects matching [..., X, Y, Z] grids and [..., N, N] tables");
  }
  const auto dims = shape.last(3);
  const auto n = table.last(2)[0];
  if (n <= 0 || n > 256 || n != table.last(2)[1]) {
    return ffi::Error::InvalidArgument("enn_heat expects square share tables indexed by uint8 materials");
  }
  size_t volume = 1;
  for (auto dim : dims) {
    if (dim <= 0 || dim > std::numeric_limits<unsigned>::max() / volume) {
      return ffi::Error::InvalidArgument("enn_heat expects positive axes and uint32 cell indices");
    }
    volume *= dim;
  }
  const size_t count = material.element_count();
  if (count == 0) return ffi::Error::Success();
  constexpr unsigned kThreads = 256;
  const size_t blocks = 1 + (count - 1) / kThreads;
  if (blocks > std::numeric_limits<int>::max()) return ffi::Error::InvalidArgument("Too many blocks for enn_heat");
  const Grid grid{material.typed_data(),
                  temp.typed_data(),
                  shares.typed_data(),
                  static_cast<unsigned>(n),
                  static_cast<unsigned>(dims[0]),
                  static_cast<unsigned>(dims[1]),
                  static_cast<unsigned>(dims[2])};
  heat_kernel<<<blocks, kThreads, 0, stream>>>(grid, count, out->typed_data());
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(enn_heat, heat,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Material>()
                                  .Arg<Temperature>()
                                  .Arg<Floats>()
                                  .Ret<Floats>(),
                              {ffi::Traits::kCmdBufferCompatible});

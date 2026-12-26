// Compute the two downhill partner bits for liquid movement on each horizontal plane.

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "movement/movement.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using sim::movement::kBlocked;
using sim::movement::PlaneTiles;

__global__ void __launch_bounds__(1024) downhill_kernel(const uint8_t* weights, const int32_t* phases, int nx, int ny,
                                                        int nz, uint8_t* masks, int reach, PlaneTiles tiles) {
  const int world = blockIdx.x / ny;
  const int y = blockIdx.x % ny;
  const int x = tiles.x(blockIdx.y);
  const int z = tiles.z(blockIdx.z);
  const bool valid = x >= 0 && x < nx && z >= 0 && z < nz;
  const size_t index = valid ? ((static_cast<size_t>(world) * nx + x) * ny + y) * nz + z : 0;
  const int weight = valid ? weights[index] : kBlocked;
  const int barrier = valid && y > 0 ? weights[index - nz] : kBlocked;
  const auto mask = sim::movement::downhill_mask(weight, barrier, x, z, phases[world], reach);
  if (valid && tiles.owns()) masks[index] = mask;
}

ffi::Error downhill(cudaStream_t stream, ffi::Buffer<ffi::U8> weights, ffi::Buffer<ffi::S32> phases, int32_t reach,
                    ffi::ResultBuffer<ffi::U8> masks) {
  auto shape = weights.dimensions();
  if (shape.size() < 3 || shape != masks->dimensions() || shape.first(shape.size() - 3) != phases.dimensions()) {
    return ffi::Error::InvalidArgument("enn_downhill requires matching [..., X, Y, Z] grids and one phase per world");
  }
  const auto grid = shape.last(3);
  const auto nx = grid[0], ny = grid[1], nz = grid[2];
  if (nx <= 0 || ny <= 0 || nz <= 0 || reach < 0) {
    return ffi::Error::InvalidArgument("enn_downhill requires positive dimensions and nonnegative reach");
  }
  if (nx > PlaneTiles::kCapacity / nz) {
    if (reach >= PlaneTiles::kWidth / 2) {
      return ffi::Error::InvalidArgument("enn_downhill requires reach < 16 when X*Z > 1024");
    }
    const int64_t limit = 65535LL * (PlaneTiles::kWidth - 2 * reach);
    if (nx > limit || nz > limit) {
      return ffi::Error::InvalidArgument("enn_downhill requires at most 65535 tiles per axis");
    }
  }
  const size_t worlds = phases.element_count();
  if (worlds == 0) return ffi::Error::Success();
  if (worlds > std::numeric_limits<int>::max() / ny) {
    return ffi::Error::InvalidArgument("Too many horizontal planes for one enn_downhill launch");
  }
  const PlaneTiles tiles(nx, nz, reach);
  const dim3 blocks(worlds * ny, tiles.tiles_x, tiles.tiles_z);
  downhill_kernel<<<blocks, tiles.threads(), tiles.buffer_bytes(), stream>>>(
      weights.typed_data(), phases.typed_data(), nx, ny, nz, masks->typed_data(), reach, tiles);
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(enn_downhill, downhill,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::U8>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Attr<int32_t>("reach")
                                  .Ret<ffi::Buffer<ffi::U8>>(),
                              {ffi::Traits::kCmdBufferCompatible});

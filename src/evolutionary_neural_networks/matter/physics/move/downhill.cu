// Compute the two downhill partner bits for liquid movement on each horizontal plane.

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kBlocked = 255;
constexpr int kMaxPlane = 1024;

__global__ void downhill_kernel(const uint8_t* weights, const int32_t* phases, unsigned size_y, uint8_t* masks,
                                unsigned reach) {
  const unsigned size_z = blockDim.x;
  const unsigned size_x = blockDim.y;
  const unsigned z = threadIdx.x;
  const unsigned x = threadIdx.y;
  const unsigned world = blockIdx.x / size_y;
  const unsigned y = blockIdx.x % size_y;
  const unsigned cell = x * size_z + z;
  const size_t index = ((static_cast<size_t>(world) * size_x + x) * size_y + y) * size_z + z;
  const int weight = weights[index];
  const unsigned phase = phases[world];
  const bool lower_x = (x & 1u) == (phase & 1u);
  const bool lower_z = (z & 1u) == ((phase >> 2u) & 1u);
  int barrier = y == 0 ? kBlocked : weights[index - size_z];
  unsigned mask = 0;

  // Alternate planes so a fast warp can publish the next distance while others still read this one.
  extern __shared__ int entries[];
  for (unsigned distance = 0; distance < reach; ++distance) {
    int* entry = entries + static_cast<size_t>(distance & 1u) * size_x * size_z;
    entry[cell] = max(weight, barrier);
    __syncthreads();

    const int right = x + 1 < size_x ? entry[cell + size_z] : kBlocked;
    const int left = x > 0 ? entry[cell - size_z] : kBlocked;
    const int front = z + 1 < size_z ? entry[cell + 1] : kBlocked;
    const int back = z > 0 ? entry[cell - 1] : kBlocked;
    // A shorter path (including a direct fall) rules out both new partners.
    if (barrier >= weight) {
      mask |= (lower_x ? right : left) < weight ? 1u : 0u;
      mask |= (lower_z ? front : back) < weight ? 2u : 0u;
    }
    barrier = min(barrier, min(min(right, left), min(front, back)));
  }
  masks[index] = static_cast<uint8_t>(mask);
}

ffi::Error downhill(cudaStream_t stream, ffi::Buffer<ffi::U8> weights, ffi::Buffer<ffi::S32> phases, int32_t reach,
                    ffi::ResultBuffer<ffi::U8> masks) {
  auto shape = weights.dimensions();
  if (shape.size() < 3 || shape != masks->dimensions() || shape.first(shape.size() - 3) != phases.dimensions()) {
    return ffi::Error::InvalidArgument("enn_downhill requires matching [..., X, Y, Z] grids and one phase per world");
  }
  const auto grid = shape.last(3);
  const int64_t size_x = grid[0];
  const int64_t size_y = grid[1];
  const int64_t size_z = grid[2];
  if (size_x <= 0 || size_y <= 0 || size_z <= 0 || size_x > kMaxPlane / size_z || reach < 0) {
    return ffi::Error::InvalidArgument("enn_downhill requires positive dimensions, X*Z <= 1024 and nonnegative reach");
  }
  const size_t worlds = phases.element_count();
  if (worlds == 0) return ffi::Error::Success();
  if (worlds > std::numeric_limits<int>::max() / size_y) {
    return ffi::Error::InvalidArgument("Too many horizontal planes for one enn_downhill launch");
  }

  const dim3 threads(size_z, size_x);
  const size_t shared_bytes = 2 * size_x * size_z * sizeof(int);
  downhill_kernel<<<worlds * size_y, threads, shared_bytes, stream>>>(
      weights.typed_data(), phases.typed_data(), static_cast<unsigned>(size_y), masks->typed_data(),
      static_cast<unsigned>(reach));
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

// Compute break and drop masks for columns of up to 32 cells in the material world.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr unsigned kTile = 32;
constexpr unsigned kHalo = 3;
constexpr unsigned kInterior = kTile - 2 * kHalo;

struct Column {
  uint32_t solid, powder, breaks, falls;
  uint32_t span0, span1, span2, lighter_below;
};

__device__ Column pack_column(const uint8_t* flags, unsigned ny, unsigned nz) {
  Column c{};
  for (unsigned y = 0; y < ny; ++y) {
    const unsigned f = flags[static_cast<size_t>(y) * nz];
    const uint32_t bit = 1u << y;
    // Each flag in support.py::_support_flags becomes a vertical bitset.
    if (f & 1u) c.solid |= bit;
    if (f & 2u) c.powder |= bit;
    if (f & 4u) c.breaks |= bit;
    if (f & 8u) c.falls |= bit;
    if (f & 16u) c.span0 |= bit;
    if (f & 32u) c.span1 |= bit;
    if (f & 64u) c.span2 |= bit;
    if (f & 128u) c.lighter_below |= bit;
  }
  return c;
}

__device__ uint32_t flood(uint32_t seed, uint32_t solid) {
  // Each doubling covers twice as much of a contiguous run (test_support_proofs.py).
#pragma unroll
  for (unsigned shift = 1; shift < 32; shift *= 2) {
    seed |= (seed << shift) & solid;
    solid &= solid << shift;
  }
  return seed;
}

__device__ uint32_t supported(const Column& c, bool wall) {
  const unsigned i = threadIdx.y * blockDim.x + threadIdx.x;
  __shared__ uint32_t sources[2][kTile * kTile];
  uint32_t reached = flood(c.powder | (c.solid & (wall ? ~0u : 1u)), c.solid);
  uint32_t held = reached & c.span0;
#pragma unroll
  for (unsigned step = 0; step < kHalo; ++step) {
    auto* src = sources[step & 1u];
    // Only solids can support a neighbor sideways or a cell hanging below.
    src[i] = reached & c.solid;
    __syncthreads();
    uint32_t offer = src[i] >> 1u;
    if (threadIdx.x > 0) offer |= src[i - 1];
    if (threadIdx.x + 1 < blockDim.x) offer |= src[i + 1];
    if (threadIdx.y > 0) offer |= src[i - blockDim.x];
    if (threadIdx.y + 1 < blockDim.y) offer |= src[i + blockDim.x];
    reached = flood(reached | (offer & c.solid), c.solid);
    const uint32_t span = step == 0 ? c.span1 : (step == 1 ? c.span2 : ~(c.span0 | c.span1 | c.span2));
    held |= reached & span;
  }
  return held;
}

__device__ bool owns(unsigned thread, unsigned extent) {
  return extent <= kTile || (thread >= kHalo && thread < kTile - kHalo);
}

struct Masks {
  uint32_t* breaks;
  uint32_t* drops;
};

__global__ void support_kernel(const uint8_t* flags, unsigned nx, unsigned ny, unsigned nz, Masks masks, uint32_t top) {
  // Include support from outside the tile as in test_support_tile_boundary_and_top_bit.
  const unsigned x = blockIdx.y * kInterior + threadIdx.y - (nx > kTile ? kHalo : 0u);
  const unsigned z = blockIdx.z * kInterior + threadIdx.x - (nz > kTile ? kHalo : 0u);
  const bool valid = x < nx && z < nz;
  const size_t row = static_cast<size_t>(blockIdx.x) * nx + x;
  const Column c = valid ? pack_column(flags + row * ny * nz + z, ny, nz) : Column{};
  const bool wall = x == 0 || x + 1 == nx || z == 0 || z + 1 == nz;
  const uint32_t held = supported(c, wall);
  if (!valid || !owns(threadIdx.y, nx) || !owns(threadIdx.x, nz)) return;

  const uint32_t unsupported = c.solid & ~held & ~top;
  const uint32_t broken = unsupported & c.breaks;
  const uint32_t falling = unsupported & c.falls;
  // A possible break product counts as fluid only where the break actually occurred.
  const uint32_t intact = c.solid & ~broken;
  const uint32_t bottoms = falling & ~((intact << 1u) | 3u);
  masks.breaks[row * nz + z] = broken;
  masks.drops[row * nz + z] = flood(bottoms & c.lighter_below, falling);
}

unsigned tiles(unsigned extent) { return extent <= kTile ? 1 : (extent + kInterior - 1) / kInterior; }

using Words = ffi::Buffer<ffi::U32>;

ffi::Error support(cudaStream_t stream, ffi::Buffer<ffi::U8> flags, ffi::ResultBuffer<ffi::U32> breaks,
                   ffi::ResultBuffer<ffi::U32> drops) {
  const auto shape = flags.dimensions();
  const auto columns = breaks->dimensions();
  if (shape.size() < 3 || columns != drops->dimensions() || shape.size() != columns.size() + 1 ||
      shape.first(shape.size() - 2) != columns.first(columns.size() - 1) || shape.back() != columns.back()) {
    return ffi::Error::InvalidArgument("enn_support expects [..., X, Y, Z] flags and two [..., X, Z] masks");
  }
  const auto dims = shape.last(3);
  constexpr int64_t kMaxExtent = 65535LL * kInterior;
  if (dims[0] <= 0 || dims[0] > kMaxExtent || dims[1] <= 0 || dims[1] > 32 || dims[2] <= 0 || dims[2] > kMaxExtent) {
    return ffi::Error::InvalidArgument(
        "enn_support requires positive dimensions, Y <= 32 and at most 65535 tiles per axis");
  }
  const auto nx = static_cast<unsigned>(dims[0]);
  const auto ny = static_cast<unsigned>(dims[1]);
  const auto nz = static_cast<unsigned>(dims[2]);
  const size_t worlds = breaks->element_count() / nx / nz;
  if (worlds == 0) return ffi::Error::Success();
  if (worlds > std::numeric_limits<int>::max()) return ffi::Error::InvalidArgument("Too many worlds for enn_support");
  const dim3 blocks(static_cast<unsigned>(worlds), tiles(nx), tiles(nz));
  const dim3 threads(std::min(nz, kTile), std::min(nx, kTile));
  const Masks masks{breaks->typed_data(), drops->typed_data()};
  const uint32_t top = 1u << (ny - 1u);
  support_kernel<<<blocks, threads, 0, stream>>>(flags.typed_data(), nx, ny, nz, masks, top);
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    enn_support, support,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<ffi::U8>>().Ret<Words>().Ret<Words>(),
    {ffi::Traits::kCmdBufferCompatible});

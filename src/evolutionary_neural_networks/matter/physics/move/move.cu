// Resolve each shifted eight-cell block into a disjoint permutation for the JAX payload exchange.

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

// State codes come from schema/base.py. The replay tests compare all four with the JAX rules.
enum State : int8_t { kSolid, kPowder, kLiquid, kGas };

struct Corner {
  int index;
  int source;
  int8_t state;
  float density;
  uint8_t material;
  uint8_t downhill;
  bool spreads;
};

struct Grid {
  const uint8_t* material;
  const int8_t* state;
  const float* density;
  const float* spread;
  const uint8_t* downhill;
  const uint8_t* mirror;
  const int32_t* phases;
  int nx, ny, nz;
};

__device__ bool available(const Corner& a, const Corner& b) {
  return a.source == a.index && b.source == b.index && a.state != kSolid && b.state != kSolid;
}

__device__ void exchange(Corner& a, Corner& b) {
  a.source = b.index;
  b.source = a.index;
}

__device__ void vertical(Corner* c, bool gases) {
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    if (!(i & 2u)) continue;
    Corner& a = c[i];
    Corner& b = c[i ^ 2u];
    if (available(a, b) && (a.state == kGas && b.state == kGas) == gases &&
        !(a.state == kPowder && b.state == kPowder) && b.density < a.density) {
      exchange(a, b);
    }
  }
}

__device__ void diagonal(Corner* c, State slider, bool ok_x, bool ok_z) {
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    if (!(i & 2u)) continue;
    Corner& a = c[i];
    const Corner& below = c[i ^ 2u];
    if (a.state != slider || (below.state != kSolid && below.density < a.density)) continue;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const unsigned step = j == 0 ? 4 : (j == 1 ? 1 : 5);
      if (((step & 4u) && !ok_x) || ((step & 1u) && !ok_z)) continue;
      Corner& b = c[i ^ 2u ^ step];
      if (available(a, b) && (b.state == kGas || b.state == kLiquid) && b.density < a.density) {
        exchange(a, b);
        // A later source may be supported by this newly occupied target.
        b.density = a.density;
        b.state = a.state;
      }
    }
  }
}

__device__ bool leaves(const Corner& a, const Corner& b, unsigned way, bool gases) {
  if (!a.spreads) return false;
  if (gases) return a.state == kGas && b.state == kGas && a.material != b.material;
  return a.state == kLiquid && b.density < a.density && (a.downhill & way);
}

__device__ void sideways(Corner* c, bool gases, bool ok_x, bool ok_z) {
#pragma unroll
  for (unsigned axis = 0; axis < 2; ++axis) {
    if (axis == 0 ? !ok_x : !ok_z) continue;
    const unsigned step = axis == 0 ? 4 : 1;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      if (i & step) continue;
      Corner& a = c[i];
      Corner& b = c[i ^ step];
      if (available(a, b) && (leaves(a, b, axis + 1, gases) || leaves(b, a, axis + 1, gases))) exchange(a, b);
    }
  }
}

template <typename Draw>
__global__ void move_kernel(Grid g, size_t blocks, const Draw* draws, int32_t* sources) {
  const size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= blocks) return;
  const int volume = g.nx * g.ny * g.nz;
  const int count = volume / 8;
  const size_t world = id / count;
  const size_t base = world * volume;
  const int local = static_cast<int>(id % count);
  const unsigned phase = g.phases[world];
  const int xy = local / (g.nz / 2);
  const int x = 2 * (xy / (g.ny / 2)) + static_cast<int>(phase & 1u);
  const int y = 2 * (xy % (g.ny / 2)) + static_cast<int>((phase >> 1u) & 1u);
  const int z = 2 * (local % (g.nz / 2)) + static_cast<int>((phase >> 2u) & 1u);
  const bool ok_x = x + 1 < g.nx, ok_y = y + 1 < g.ny, ok_z = z + 1 < g.nz;
  const unsigned flip = g.mirror[id] ? 5 : 0;
  Corner c[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    // Wrapped indices recover the original shell cells. Gates above reject every cross-shell exchange.
    const unsigned slot = i ^ flip;
    const int cx = (slot & 4u) ? (ok_x ? x + 1 : 0) : x;
    const int cy = (slot & 2u) ? (ok_y ? y + 1 : 0) : y;
    const int cz = (slot & 1u) ? (ok_z ? z + 1 : 0) : z;
    const int index = (cx * g.ny + cy) * g.nz + cz;
    const size_t pos = base + index;
    c[i] = {index,
            index,
            g.state[pos],
            g.density[pos],
            g.material[pos],
            g.downhill[pos],
            draws[base + static_cast<size_t>(i) * count + local] < g.spread[pos]};
  }
  if (ok_y) {
    vertical(c, false);
    diagonal(c, kLiquid, ok_x, ok_z);
  }
  sideways(c, false, ok_x, ok_z);
  if (ok_y) {
    vertical(c, true);
    diagonal(c, kPowder, ok_x, ok_z);
  }
  sideways(c, true, ok_x, ok_z);
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) sources[base + c[i].index] = c[i].source;
}

using Bytes = ffi::Buffer<ffi::U8>;
using States = ffi::Buffer<ffi::S8>;
using Floats = ffi::Buffer<ffi::F32>;
using Ints = ffi::Buffer<ffi::S32>;

ffi::Error move(cudaStream_t stream, Bytes material, States state, Floats density, Floats spread, Bytes downhill,
                Bytes mirror, ffi::AnyBuffer draws, Ints phases, ffi::ResultBuffer<ffi::S32> sources) {
  const auto shape = material.dimensions();
  if (shape.size() < 3 || shape != sources->dimensions() || shape != state.dimensions() ||
      shape != density.dimensions() || shape != spread.dimensions() || shape != downhill.dimensions() ||
      shape.first(shape.size() - 3) != phases.dimensions()) {
    return ffi::Error::InvalidArgument("enn_move expects matching grids and one phase per world");
  }
  const auto dims = shape.last(3);
  size_t volume = 1;
  for (auto n : dims) {
    if (n <= 0 || n % 2 || n > std::numeric_limits<int>::max() / volume)
      return ffi::Error::InvalidArgument("enn_move expects even axes and int32 cell indices");
    volume *= n;
  }
  const size_t blocks = material.element_count() / 8;
  if (mirror.element_count() != blocks || draws.element_count() != blocks * 8)
    return ffi::Error::InvalidArgument("enn_move expects one mirror bit and eight draws per block");
  if (!blocks) return ffi::Error::Success();
  constexpr int kThreads = 128;
  size_t groups = (blocks + kThreads - 1) / kThreads;
  if (groups > std::numeric_limits<int>::max()) return ffi::Error::InvalidArgument("Too many blocks for enn_move");
  Grid grid{material.typed_data(),     state.typed_data(),       density.typed_data(), spread.typed_data(),
            downhill.typed_data(),     mirror.typed_data(),      phases.typed_data(),  static_cast<int>(dims[0]),
            static_cast<int>(dims[1]), static_cast<int>(dims[2])};
  // JAX changes the draw type in x64 mode. Rounding before the comparison can change a swap.
  if (draws.element_type() == ffi::F32) {
    move_kernel<<<groups, kThreads, 0, stream>>>(grid, blocks, draws.typed_data<float>(), sources->typed_data());
  } else if (draws.element_type() == ffi::F64) {
    move_kernel<<<groups, kThreads, 0, stream>>>(grid, blocks, draws.typed_data<double>(), sources->typed_data());
  } else {
    return ffi::Error::InvalidArgument("enn_move expects float32 or float64 draws");
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(enn_move, move,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Bytes>()
                                  .Arg<States>()
                                  .Arg<Floats>()
                                  .Arg<Floats>()
                                  .Arg<Bytes>()
                                  .Arg<Bytes>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<Ints>()
                                  .Ret<Ints>(),
                              {ffi::Traits::kCmdBufferCompatible});

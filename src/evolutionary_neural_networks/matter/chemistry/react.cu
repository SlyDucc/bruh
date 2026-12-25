// Evaluate ordered reaction slots for the same shifted pairs and draws as chemistry/react.py.

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace {
using Temperatures = ffi::Buffer<ffi::BF16>;
using Bytes = ffi::Buffer<ffi::U8>;
using Signed = ffi::Buffer<ffi::S8>;
using Ints = ffi::Buffer<ffi::S32>;
using Floats = ffi::Buffer<ffi::F32>;

struct Grid {
  const uint8_t* material;
  const uint16_t* temp;
  const int8_t* charge;
  const uint8_t* burn;
  const int32_t* phase;
  unsigned nx, ny, nz;

  __device__ float degrees(size_t i) const { return __uint_as_float(static_cast<unsigned>(temp[i]) << 16u); }
};

struct Rules {
  const int32_t* first;
  const int32_t* second;
  const float* chance;
  const float* low;
  const float* high;
  const int8_t* charged;
  const int8_t* burning;
  unsigned kinds, slots;
};

struct Pair {
  size_t world, a, b;
  bool valid;
};

__device__ unsigned wrap(unsigned i, unsigned size) { return i == size ? 0 : i; }

__device__ Pair paired_cells(Grid g, size_t id) {
  const unsigned volume = g.nx * g.ny * g.nz;
  const size_t world = id / (volume / 2);
  const unsigned local = id % (volume / 2);
  // Keep the two non-pair coordinates in JAX's corner order so each draw stays with its original pair.
  const int phase = g.phase[world];
  const unsigned axis = static_cast<unsigned>((phase % 3 + 3) % 3);
  const unsigned offset = static_cast<unsigned>(phase);
  const unsigned block = local / 4;
  const unsigned xy = block / (g.nz / 2);
  const unsigned high = (local >> 1u) & 1u;
  const unsigned low = local & 1u;
  unsigned x = wrap(2 * (xy / (g.ny / 2)) + (axis == 0 ? 0 : high) + (offset & 1u), g.nx);
  unsigned y = wrap(2 * (xy % (g.ny / 2)) + (axis == 1 ? 0 : (axis == 0 ? high : low)) + ((offset >> 1u) & 1u), g.ny);
  unsigned z = wrap(2 * (block % (g.nz / 2)) + (axis == 2 ? 0 : low) + ((offset >> 2u) & 1u), g.nz);
  const size_t base = world * volume;
  const size_t a = base + static_cast<size_t>((x * g.ny + y) * g.nz + z);
  // A pair across a wrap edge still owns both cells and must copy both original materials.
  if (axis == 0) x = wrap(x + 1, g.nx);
  if (axis == 1) y = wrap(y + 1, g.ny);
  if (axis == 2) z = wrap(z + 1, g.nz);
  const size_t b = base + static_cast<size_t>((x * g.ny + y) * g.nz + z);
  return {world, a, b, b > a};
}

__device__ bool matches(int requirement, bool a, bool b) {
  return requirement == -1 || (requirement == a && requirement == b);
}

__device__ bool eligible(Grid g, Pair p, Rules r, size_t i) {
  const float lo = r.low[i], hi = r.high[i];
  const float a = g.degrees(p.a), b = g.degrees(p.b);
  return lo <= a && a <= hi && lo <= b && b <= hi && matches(r.charged[i], g.charge[p.a] != 0, g.charge[p.b] != 0) &&
         matches(r.burning[i], g.burn[p.a] > 0, g.burn[p.b] > 0);
}

template <typename Draw>
__global__ void react_kernel(Grid grid, Rules rules, const Draw* draws, uint8_t* result, size_t pairs) {
  const size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= pairs) return;
  const Pair p = paired_cells(grid, id);
  uint8_t a = grid.material[p.a], b = grid.material[p.b];
  if (p.valid && a < rules.kinds && b < rules.kinds) {
    const size_t start = ((p.world * rules.kinds + a) * rules.kinds + b) * rules.slots;
    for (unsigned slot = 0; slot < rules.slots; ++slot) {
      const size_t i = start + slot;
      // Most catalog pairs have no reaction. Skip temperature and flag loads for empty slots.
      if (rules.chance[i] > 0 && draws[id * rules.slots + slot] < rules.chance[i] && eligible(grid, p, rules, i)) {
        if (rules.first[i] >= 0) a = static_cast<uint8_t>(rules.first[i]);
        if (rules.second[i] >= 0) b = static_cast<uint8_t>(rules.second[i]);
        break;
      }
    }
  }
  result[p.a] = a;
  result[p.b] = b;
}

ffi::Error react(cudaStream_t stream, Bytes material, Temperatures temp, Signed charge, Bytes burn, Ints phase,
                 ffi::AnyBuffer draws, Ints first, Ints second, Floats chance, Floats low, Floats high, Signed charged,
                 Signed burning, ffi::ResultBuffer<ffi::U8> result) {
  const auto shape = material.dimensions();
  const auto table = chance.dimensions();
  if (shape.size() < 3 || shape != result->dimensions() || shape != temp.dimensions() || shape != charge.dimensions() ||
      shape != burn.dimensions() || shape.first(shape.size() - 3) != phase.dimensions()) {
    return ffi::Error::InvalidArgument("enn_react needs matching grids and one phase per world");
  }
  if (table.size() != shape.size() || table.first(table.size() - 3) != phase.dimensions() ||
      table != first.dimensions() || table != second.dimensions() || table != low.dimensions() ||
      table != high.dimensions() || table != charged.dimensions() || table != burning.dimensions()) {
    return ffi::Error::InvalidArgument("enn_react needs matching per-world reaction tables");
  }
  const auto dims = shape.last(3);
  const auto rules_shape = table.last(3);
  size_t volume = 1;
  for (auto n : dims) {
    if (n <= 0 || n % 2 || n > std::numeric_limits<unsigned>::max() / volume)
      return ffi::Error::InvalidArgument("enn_react needs even axes and 32-bit grid indices");
    volume *= n;
  }
  const size_t pairs = material.element_count() / 2;
  if (rules_shape[0] <= 0 || rules_shape[0] != rules_shape[1] || rules_shape[0] > 256 || rules_shape[2] <= 0 ||
      rules_shape[2] > std::numeric_limits<unsigned>::max() || draws.element_count() != pairs * rules_shape[2]) {
    return ffi::Error::InvalidArgument("enn_react needs square byte-indexed tables and one draw per pair and slot");
  }
  if (!pairs) return ffi::Error::Success();
  Grid grid{material.typed_data(),
            temp.typed_data(),
            charge.typed_data(),
            burn.typed_data(),
            phase.typed_data(),
            static_cast<unsigned>(dims[0]),
            static_cast<unsigned>(dims[1]),
            static_cast<unsigned>(dims[2])};
  Rules rules{first.typed_data(),
              second.typed_data(),
              chance.typed_data(),
              low.typed_data(),
              high.typed_data(),
              charged.typed_data(),
              burning.typed_data(),
              static_cast<unsigned>(rules_shape[0]),
              static_cast<unsigned>(rules_shape[2])};
  constexpr int kThreads = 256;
  const size_t groups = (pairs + kThreads - 1) / kThreads;
  if (groups > std::numeric_limits<int>::max()) return ffi::Error::InvalidArgument("Too many pairs for enn_react");
  if (draws.element_type() == ffi::F32) {
    react_kernel<<<groups, kThreads, 0, stream>>>(grid, rules, draws.typed_data<float>(), result->typed_data(), pairs);
  } else if (draws.element_type() == ffi::F64) {
    react_kernel<<<groups, kThreads, 0, stream>>>(grid, rules, draws.typed_data<double>(), result->typed_data(), pairs);
  } else {
    return ffi::Error::InvalidArgument("enn_react expects float32 or float64 draws");
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(enn_react, react,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Bytes>()
                                  .Arg<Temperatures>()
                                  .Arg<Signed>()
                                  .Arg<Bytes>()
                                  .Arg<Ints>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<Ints>()
                                  .Arg<Ints>()
                                  .Arg<Floats>()
                                  .Arg<Floats>()
                                  .Arg<Floats>()
                                  .Arg<Signed>()
                                  .Arg<Signed>()
                                  .Ret<Bytes>(),
                              {ffi::Traits::kCmdBufferCompatible});

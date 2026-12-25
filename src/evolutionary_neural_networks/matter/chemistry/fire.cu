// Apply fire heating, ignition, burn-down and drying from a single grid snapshot.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace {

struct Grid {
  const uint8_t* material;
  const uint16_t* temp;
  const uint8_t* burn;
  const uint8_t* moisture;
  const bool* passes;
  unsigned volume, plane, row;

  __device__ size_t entry(size_t i, unsigned kinds, size_t table) const {
    return table + min(static_cast<unsigned>(material[i]), kinds - 1);
  }
};

struct Rules {
  const float* heat;
  const bool* active;
  const float* start;
  const int32_t* ticks;
  const uint8_t* product;
  unsigned kinds;
  float cap, auto_ignite;
  int dry_step;
};

struct Output {
  uint8_t* material;
  uint16_t* temp;
  uint8_t* burn;
  uint8_t* moisture;
};

__global__ void fire_kernel(Grid g, Rules r, Output out, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const size_t table = (i / g.volume) * r.kinds;
  const unsigned cell = i % g.volume;
  const unsigned plane_offset = cell % g.plane;
  const unsigned z = cell % g.row;
  const size_t entry = g.entry(i, r.kinds, table);

  // Match FACE_NEIGHBOR_SLICES order. Missing faces contribute neither a fire nor heat.
  const size_t neighbors[] = {cell < g.volume - g.plane ? i + g.plane : count,
                              cell >= g.plane ? i - g.plane : count,
                              plane_offset < g.plane - g.row ? i + g.row : count,
                              plane_offset >= g.row ? i - g.row : count,
                              z + 1 < g.row ? i + 1 : count,
                              z ? i - 1 : count};
  float sum = 0;
  const float initial = __uint_as_float(static_cast<unsigned>(g.temp[i]) << 16u);
  bool lit = initial >= r.auto_ignite;
#pragma unroll
  for (const size_t j : neighbors) {
    if (j != count && g.burn[j]) {
      lit = true;
      sum = __fadd_rn(sum, r.heat[g.entry(j, r.kinds, table)]);
    }
  }

  const int burn = g.burn[i];
  float temp = initial + sum;
  if (burn && r.active[entry]) {
    const float start = r.start[entry];
    temp += r.heat[entry];
    if (!isnan(temp)) temp = fminf(fmaxf(temp, start), fmaxf(start, r.cap));
  }
  const bool burnout = burn == 1;
  const int next = burn ? burn - 1 : (lit && g.passes[i] ? max(0, r.ticks[entry]) : 0);
  const int loss = lit || next > 0 ? r.dry_step : 0;
  out.material[i] = burnout ? r.product[entry] : g.material[i];
  out.temp[i] = __bfloat16_as_ushort(__float2bfloat16_rn(temp));
  out.burn[i] = static_cast<uint8_t>(next);
  out.moisture[i] = burnout ? 0 : static_cast<uint8_t>(max(0, g.moisture[i] - loss));
}

using Temperatures = ffi::Buffer<ffi::BF16>;
using Bytes = ffi::Buffer<ffi::U8>;
using Floats = ffi::Buffer<ffi::F32>;
using Flags = ffi::Buffer<ffi::PRED>;
using Ints = ffi::Buffer<ffi::S32>;

ffi::Error fire(cudaStream_t stream, Bytes material, Temperatures temp, Bytes burn, Bytes moisture, Flags passes,
                Floats heat, Flags active, Floats start, Ints ticks, Bytes product, float cap, float auto_ignite,
                int32_t dry_step, ffi::ResultBuffer<ffi::U8> new_material, ffi::ResultBuffer<ffi::BF16> heated,
                ffi::ResultBuffer<ffi::U8> new_burn, ffi::ResultBuffer<ffi::U8> dried) {
  const auto shape = material.dimensions();
  if (shape.size() < 3 || shape != temp.dimensions() || shape != burn.dimensions() || shape != moisture.dimensions() ||
      shape != passes.dimensions() || shape != new_material->dimensions() || shape != heated->dimensions() ||
      shape != new_burn->dimensions() || shape != dried->dimensions()) {
    return ffi::Error::InvalidArgument("enn_fire expects matching [..., X, Y, Z] inputs and outputs");
  }
  const auto table = heat.dimensions();
  if (table.size() + 2 != shape.size() || table.first(table.size() - 1) != shape.first(shape.size() - 3) ||
      table != active.dimensions() || table != start.dimensions() || table != ticks.dimensions() ||
      table != product.dimensions() || table.back() <= 0 || table.back() > 256) {
    return ffi::Error::InvalidArgument("enn_fire expects matching per-world catalog tables indexed by uint8 materials");
  }
  const auto dims = shape.last(3);
  unsigned volume = 1;
  for (auto n : dims) {
    if (n <= 0 || n > std::numeric_limits<unsigned>::max() / volume)
      return ffi::Error::InvalidArgument("enn_fire expects positive axes and uint32 cell indices");
    volume *= n;
  }
  const size_t count = material.element_count();
  if (!count) return ffi::Error::Success();
  constexpr unsigned threads = 256;
  const size_t blocks = (count - 1) / threads + 1;
  if (blocks > std::numeric_limits<int>::max()) return ffi::Error::InvalidArgument("Too many blocks for enn_fire");
  Grid grid{material.typed_data(),
            temp.typed_data(),
            burn.typed_data(),
            moisture.typed_data(),
            passes.typed_data(),
            volume,
            static_cast<unsigned>(dims[1] * dims[2]),
            static_cast<unsigned>(dims[2])};
  Rules rules{heat.typed_data(),
              active.typed_data(),
              start.typed_data(),
              ticks.typed_data(),
              product.typed_data(),
              static_cast<unsigned>(table.back()),
              cap,
              auto_ignite,
              dry_step};
  Output out{new_material->typed_data(), heated->typed_data(), new_burn->typed_data(), dried->typed_data()};
  fire_kernel<<<blocks, threads, 0, stream>>>(grid, rules, out, count);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(enn_fire, fire,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Bytes>()
                                  .Arg<Temperatures>()
                                  .Arg<Bytes>()
                                  .Arg<Bytes>()
                                  .Arg<Flags>()
                                  .Arg<Floats>()
                                  .Arg<Flags>()
                                  .Arg<Floats>()
                                  .Arg<Ints>()
                                  .Arg<Bytes>()
                                  .Attr<float>("cap")
                                  .Attr<float>("auto_ignite")
                                  .Attr<int32_t>("dry_step")
                                  .Ret<Bytes>()
                                  .Ret<Temperatures>()
                                  .Ret<Bytes>()
                                  .Ret<Bytes>(),
                              {ffi::Traits::kCmdBufferCompatible});

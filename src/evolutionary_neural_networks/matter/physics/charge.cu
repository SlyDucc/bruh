// Diffuse electric charge across conducting faces and transform charged cells using the material catalog.

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

struct Grid {
  const uint8_t* material;
  const int8_t* charge;
  const bool* conducts;
  const int32_t* charged_into;
  const float* coefficients;
  unsigned materials, volume, plane, row, blocks_per_world;
};

__device__ int delta(const Grid& g, size_t neighbor, size_t table, int current) {
  const unsigned code = min(static_cast<unsigned>(g.material[neighbor]), g.materials - 1);
  return g.conducts[table + code] ? g.charge[neighbor] - current : 0;
}

__global__ void diffuse(Grid g, uint8_t* material_out, int8_t* charge_out) {
  const unsigned world = blockIdx.x / g.blocks_per_world;
  const unsigned local = (blockIdx.x % g.blocks_per_world) * blockDim.x + threadIdx.x;
  if (local >= g.volume) return;
  const size_t index = static_cast<size_t>(world) * g.volume + local;
  const size_t table = static_cast<size_t>(world) * g.materials;
  const auto material = g.material[index];
  const size_t entry = table + min(static_cast<unsigned>(material), g.materials - 1);
  int q = static_cast<int>(g.charge[index]);

  if (g.conducts[entry]) {
    // Each missing face would contribute the border cell's charge minus itself.
    const unsigned plane_offset = local % g.plane;
    const unsigned z = local % g.row;
    int sum = 0;
    if (local >= g.plane) sum += delta(g, index - g.plane, table, q);
    if (local < g.volume - g.plane) sum += delta(g, index + g.plane, table, q);
    if (plane_offset >= g.row) sum += delta(g, index - g.row, table, q);
    if (plane_offset < g.plane - g.row) sum += delta(g, index + g.row, table, q);
    if (z > 0) sum += delta(g, index - 1, table, q);
    if (z + 1 < g.row) sum += delta(g, index + 1, table, q);
    // A fused multiply-add changes which side of a half-integer the result lands on (test_charge_batched_replay).
    const float change = __fmul_rn(g.coefficients[world], static_cast<float>(sum));
    q = __float2int_rn(__fadd_rn(static_cast<float>(q), change));
  }

  q = max(-127, min(q, 127));
  const int product = g.charged_into[entry];
  const bool transform = q != 0 && product >= 0;
  material_out[index] = transform ? static_cast<uint8_t>(product) : material;
  charge_out[index] = transform ? 0 : static_cast<int8_t>(q);
}

using Materials = ffi::Buffer<ffi::U8>;
using Charges = ffi::Buffer<ffi::S8>;
using Conducts = ffi::Buffer<ffi::PRED>;
using Products = ffi::Buffer<ffi::S32>;
using Coefficients = ffi::Buffer<ffi::F32>;

ffi::Error charge(cudaStream_t stream, Materials material, Charges charges, Conducts conducts, Products products,
                  Coefficients coefficients, ffi::ResultBuffer<ffi::U8> material_out,
                  ffi::ResultBuffer<ffi::S8> charge_out) {
  const auto shape = material.dimensions();
  if (shape.size() < 3 || shape != charges.dimensions() || shape != material_out->dimensions() ||
      shape != charge_out->dimensions()) {
    return ffi::Error::InvalidArgument("enn_charge expects matching material and charge grids");
  }
  const auto batch = shape.first(shape.size() - 3);
  const auto catalog = conducts.dimensions();
  if (batch != coefficients.dimensions() || catalog.size() != batch.size() + 1 ||
      catalog.first(batch.size()) != batch || catalog != products.dimensions() || catalog.back() <= 0 ||
      catalog.back() > std::numeric_limits<unsigned>::max()) {
    return ffi::Error::InvalidArgument("enn_charge expects a catalog and coefficient per world");
  }
  const auto dims = shape.last(3);
  unsigned volume = 1;
  for (auto n : dims) {
    if (n <= 0 || n > std::numeric_limits<unsigned>::max() / volume)
      return ffi::Error::InvalidArgument("enn_charge expects positive axes and uint32 cell indices");
    volume *= n;
  }
  constexpr unsigned threads = 256;
  const unsigned blocks = (volume - 1) / threads + 1;
  const size_t worlds = coefficients.element_count();
  if (!worlds) return ffi::Error::Success();
  if (worlds > std::numeric_limits<int>::max() / blocks)
    return ffi::Error::InvalidArgument("Too many blocks for enn_charge");
  Grid grid{material.typed_data(),
            charges.typed_data(),
            conducts.typed_data(),
            products.typed_data(),
            coefficients.typed_data(),
            static_cast<unsigned>(catalog.back()),
            volume,
            static_cast<unsigned>(dims[1] * dims[2]),
            static_cast<unsigned>(dims[2]),
            blocks};
  diffuse<<<worlds * blocks, threads, 0, stream>>>(grid, material_out->typed_data(), charge_out->typed_data());
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(enn_charge, charge,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Materials>()
                                  .Arg<Charges>()
                                  .Arg<Conducts>()
                                  .Arg<Products>()
                                  .Arg<Coefficients>()
                                  .Ret<Materials>()
                                  .Ret<Charges>(),
                              {ffi::Traits::kCmdBufferCompatible});

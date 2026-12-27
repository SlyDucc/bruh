// Launch the bruh projection on the caller's CUDA stream.
#include <cuda_runtime.h>

#include <stdexcept>

#include "observe.h"
#include "senses/projection.h"

namespace bruh {
namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffU;
static_assert(senses::kTiles == 3 * 3 * 3 && senses::kTiles < kWarp);

__device__ float sum_three(float value, int stride) {
  const float second = __shfl_down_sync(kFullWarp, value, stride);
  const float third = __shfl_down_sync(kFullWarp, value, 2 * stride);
  return ((0.f + value) + second) + third;
}

__device__ int count_cells(int valid) {
  constexpr unsigned kPoolMask = (1U << senses::kTiles) - 1;
  return __popc(__ballot_sync(kFullWarp, valid) & kPoolMask);
}

// The first 27 lanes vary forward fastest, then up, then right. Lane 27 samples the near cell.
__global__ void observe_pooled_kernel(senses::Projection projection, int total) {
  const unsigned index = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
  if (index >= static_cast<unsigned>(total)) return;
  const int lane = threadIdx.x % kWarp;
  const unsigned body = index / senses::kTiles;
  const size_t row = body;
  const int tile = index % senses::kTiles;
  auto* out = projection.spatial + (row * kSpatialCells + tile) * kSpatialChannels;
  if (!projection.frame.bodies.alive[row]) {
    if (lane < kSpatialChannels) {
      out[lane] = 0.f;
      out[senses::kTiles * kSpatialChannels + lane] = 0.f;
      if (tile == senses::kAimTile) projection.aim[row * kSpatialChannels + lane] = 0.f;
    }
    if (tile == 0) {
      for (unsigned c = lane; c < static_cast<unsigned>(projection.width); c += kWarp) {
        projection.scalar[row * projection.width + c] = 0.f;
      }
    }
    return;
  }
  const auto scene = projection.scene_at(body / projection.env.agents);
  const int agent = body % projection.env.agents;
  const bool near = lane == senses::kTiles;
  senses::Reading cell;
  senses::Counts counts;
  if (lane <= senses::kTiles) {
    const senses::Frame frame(scene.bodies, agent);
    if (frame.eye.inside(scene.env.grid)) {
      const int f = tile / 9, u = tile / 3 % 3, r = tile % 3;
      cell = senses::patch_cell(scene, frame, near ? f - 1 : 3 * f - 2 + lane % 3,
                                near ? u - 1 : 3 * u - 4 + lane / 3 % 3, near ? r - 1 : 3 * r - 4 + lane / 9, counts);
    }
  }
  if (near) {
    cell.write(out);
    if (tile == senses::kAimTile) cell.write(projection.aim + row * kSpatialChannels);
  }
  const senses::Counts totals{count_cells(counts.sight), count_cells(counts.contact), count_cells(counts.ambient)};
  // Keep the saved reduction order, including the initial positive zero in every group.
  for (int c = 0; c < kSpatialChannels; ++c) {
    const float sum = sum_three(sum_three(sum_three(cell.values[c], 1), 3), 9);
    if (lane == 0) {
      const int n = totals.for_channel(c);
      out[senses::kTiles * kSpatialChannels + c] = n ? sim::divide(sum, static_cast<float>(n)) : 0.f;
    }
  }
  if (lane == 0 && tile == 0) {
    senses::sense_scalars(scene, agent, projection.scalar + row * projection.width, projection.width);
  }
}

// One thread owns a near and far pair. Tile zero also writes the scalar row.
__global__ void observe_kernel(senses::Projection projection, int width, int count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(width)) return;
  if (width == count) {
    projection.project(blockIdx.y, i);
  } else {
    projection.project(i / count, i % count);
  }
}

}  // namespace

void observe_cuda(const sim::Environment& env, sim::ReadFrame frame, Perception perception, Observations output,
                  cudaStream_t stream) {
  const auto projection = senses::prepare(env, frame, perception, output);
  const int worlds = env.grid.worlds;
  if (!worlds) return;
  constexpr int kThreads = 128;
  static_assert(kThreads % kWarp == 0);
  const int count = env.agents * senses::kTiles;
  if (perception.vision_rays) {
    const bool rows = worlds <= 65535 && count >= kThreads;
    const int width = rows ? count : worlds * count;
    const dim3 blocks(1 + (width - 1) / kThreads, rows ? worlds : 1);
    observe_kernel<<<blocks, kThreads, 0, stream>>>(projection, width, count);
  } else {
    const int total = worlds * count;
    const int blocks = 1 + (total - 1) / (kThreads / kWarp);
    observe_pooled_kernel<<<blocks, kThreads, 0, stream>>>(projection, total);
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace bruh

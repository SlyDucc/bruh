// Launch the bruh projection on the caller's CUDA stream.
#include <cuda_runtime.h>

#include <stdexcept>

#include "observe.h"
#include "senses/projection.h"

namespace bruh {
namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffU;
constexpr int kGroups = senses::kTiles / 3;
static_assert(senses::kTiles == 3 * 3 * 3 && senses::kTiles + 3 <= kWarp);

// Reduce forward, then up, then right to preserve the summation order of the ambient channels.
template <class T>
__device__ T sum_band(T forward, senses::LateralBand band) {
  const T second = __shfl_down_sync(kFullWarp, forward, 9);
  const T third = __shfl_down_sync(kFullWarp, forward, 18);
  const T column = ((T{} + forward) + second) + third;
  const int start = band.first + 4;
  const T a = __shfl_sync(kFullWarp, column, start);
  const T b = __shfl_sync(kFullWarp, column, start + 1);
  const T c = __shfl_sync(kFullWarp, column, start + 2);
  const T d = __shfl_sync(kFullWarp, column, start + 3);
  if (band.width == 1) return a;
  const T sum = ((T{} + a) + b) + c;
  return band.width == 3 ? sum : sum + d;
}

__device__ senses::Reading sample_group(const senses::ReadScene& scene, int agent, int group, int lane,
                                        senses::Counts& counts) {
  const senses::Frame frame(scene.bodies, agent);
  if (!frame.eye.inside(scene.env.grid)) return {};
  const int f = group / 3, u = group % 3;
  if (lane >= senses::kTiles) {
    return senses::patch_cell(scene, frame, f - 1, u - 1, lane - senses::kTiles - 1, counts);
  }
  senses::Reading forward;
  for (int i = 0; i < 3; ++i) {
    forward.add(senses::patch_cell(scene, frame, 3 * f - 2 + i, 3 * u - 4 + lane / 9, lane % 9 - 4, counts));
  }
  return forward;
}

__device__ void clear_group(const senses::Projection& projection, size_t row, int first, int lane, float* out) {
  static_assert(3 * kSpatialChannels <= kWarp);
  if (lane < 3 * kSpatialChannels) {
    out[lane] = 0.f;
    out[senses::kTiles * kSpatialChannels + lane] = 0.f;
    if (first + lane / kSpatialChannels == senses::kAimTile) {
      projection.aim[row * kSpatialChannels + lane % kSpatialChannels] = 0.f;
    }
  }
  if (first == 0) {
    for (unsigned c = lane; c < static_cast<unsigned>(projection.width); c += kWarp) {
      projection.scalar[row * projection.width + c] = 0.f;
    }
  }
}

// A warp shares the nine lateral columns across three outputs so vision and ambient can use different bands.
__global__ void observe_pooled_kernel(senses::Projection projection, int total) {
  const unsigned index = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
  if (index >= static_cast<unsigned>(total)) return;
  const int lane = threadIdx.x % kWarp;
  const unsigned body = index / kGroups;
  const size_t row = body;
  const int group = index % kGroups;
  const int first = 3 * group;
  auto* out = projection.spatial + (row * kSpatialCells + first) * kSpatialChannels;
  if (!projection.frame.bodies.alive[row]) {
    clear_group(projection, row, first, lane, out);
    return;
  }
  const auto scene = projection.scene_at(body / projection.env.agents);
  const int agent = body % projection.env.agents;
  senses::Reading cell;
  senses::Counts counts;
  if (lane < senses::kTiles + 3) cell = sample_group(scene, agent, group, lane, counts);
  const int near = lane - senses::kTiles;
  if (near >= 0 && near < 3) {
    cell.write(out + near * kSpatialChannels);
    if (first + near == senses::kAimTile) cell.write(projection.aim + row * kSpatialChannels);
  }
  const auto spatial = senses::lateral_band(lane % 3, false);
  const auto ambient = senses::lateral_band(lane % 3, true);
  const senses::Counts totals{sum_band(counts.sight, spatial), sum_band(counts.contact, spatial),
                              sum_band(counts.ambient, ambient), sum_band(counts.non_air, spatial)};
  for (int c = 0; c < kSpatialChannels; ++c) {
    const auto band = senses::ambient_channel(c) ? ambient : spatial;
    const float sum = sum_band(cell.values[c], band);
    const float non_air_sum = c < 3 ? sum_band(cell.non_air_rgb[c], spatial) : 0.f;
    if (lane < 3) {
      out[(senses::kTiles + lane) * kSpatialChannels + c] = totals.mean(c, sum, non_air_sum);
    }
  }
  if (lane == 0 && first == 0) {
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
    const int total = worlds * env.agents * kGroups;
    const int blocks = 1 + (total - 1) / (kThreads / kWarp);
    observe_pooled_kernel<<<blocks, kThreads, 0, stream>>>(projection, total);
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace bruh

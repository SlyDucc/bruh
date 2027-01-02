// Reduce RGB-D filter peaks and optional color matches in one CUDA block per
// body and viewing sector.
#include <cuda_runtime.h>

#include <stdexcept>

#include "senses/camera_grid.h"

namespace bruh::camera {
namespace {
constexpr int kThreads = 256, kWarp = 32, kWarps = kThreads / kWarp;
static_assert(kWarps == kFilters && kCues <= kWarps);

template <typename T>
__device__ Peak<T> warp_peak(Peak<T> p) {
  for (int stride = kWarp / 2; stride; stride /= 2) {
    p.consider({__shfl_down_sync(0xffffffffU, p.score, stride), __shfl_down_sync(0xffffffffU, p.rank, stride),
                __shfl_down_sync(0xffffffffU, p.value, stride)});
  }
  return p;
}

template <typename T, int Count>
__device__ void collect(Peak<T>* peaks, Peak<T> (&winners)[Count][kWarps]) {
  for (int i = 0; i < Count; ++i) {
    const auto peak = warp_peak(peaks[i]);
    if (threadIdx.x % kWarp == 0) winners[i][threadIdx.x / kWarp] = peak;
  }
}

__global__ void pool_tiles(Sensor sensor) {
  const int row = blockIdx.x, tile = blockIdx.y * kWarps + threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int agents = sensor.source.env.agents, agent = row % agents;
  const auto scene = sensor.source.scene_at(row / agents);
  Tile stats;
  if (can_see(scene, senses::Frame(scene.bodies, agent), agent)) {
    const auto* pixels = sensor.image(row);
    for (int i = lane; i < kTile * kTile; i += kWarp) stats.add(pixels, tile, i);
    for (int stride = kWarp / 2; stride; stride /= 2) {
      stats.dx += __shfl_down_sync(0xffffffffU, stats.dx, stride);
      stats.dy += __shfl_down_sync(0xffffffffU, stats.dy, stride);
      stats.depth += __shfl_down_sync(0xffffffffU, stats.depth, stride);
      stats.hits += __shfl_down_sync(0xffffffffU, stats.hits, stride);
      stats.low = min(stats.low, __shfl_down_sync(0xffffffffU, stats.low, stride));
      stats.high = max(stats.high, __shfl_down_sync(0xffffffffU, stats.high, stride));
    }
  }
  if (lane == 0) stats.write(sensor.output(row) + kFeatures + 4 * tile);
}

// Favor more resident warps to hide the latency of voxel and texture reads.
template <bool Query>
__global__ void __launch_bounds__(kThreads, 3) encode_sector(Sensor sensor) {
  const int row = blockIdx.x, sector = blockIdx.y;
  const int agents = sensor.source.env.agents, agent = row % agents;
  const auto scene = sensor.source.scene_at(row / agents);
  const senses::Frame eye(scene.bodies, agent);
  const View view(sensor, row, eye);
  auto* out = sensor.output(row) + sector * kFilters * 4;
  if (!can_see(scene, eye, agent)) {
    if (threadIdx.x < kFilters * 4) out[threadIdx.x] = 0.f;
    if constexpr (Query) {
      if (threadIdx.x < kCues * 4) sensor.match_output(row, sector)[threadIdx.x] = 0.f;
    }
    return;
  }
  FilterPeak peaks[kFilters]{};
  Match matches[kCues]{};
  for (int i = threadIdx.x; i < kRays; i += kThreads) {
    const auto hit = trace(scene, eye, view, sensor.directions + 3 * (sector * kRays + i), sensor.textures);
    if (sensor.pixels) store_pixel(sensor.image(row), sector, i, hit);
    sample<Query>(peaks, matches, sensor, row, hit, i);
  }
  __shared__ FilterPeak winners[kFilters][kWarps];
  __shared__ Match nearest[kCues][kWarps];
  collect(peaks, winners);
  if constexpr (Query) collect(matches, nearest);
  __syncthreads();
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
  const auto winner = warp_peak(lane < kWarps ? winners[warp][lane] : FilterPeak{});
  if (lane == 0) write_peak(winner, out + 4 * warp, sector);
  if constexpr (Query) {
    if (warp < kCues) {
      const auto match = warp_peak(lane < kWarps ? nearest[warp][lane] : Match{});
      if (lane == 0) write_match(match, sensor.match_output(row, sector) + 4 * warp, scene, eye, view);
    }
  }
}
}  // namespace

void encode_cuda(const Sensor& sensor, int rows, cudaStream_t stream) {
  if (!rows) return;
  const dim3 blocks(rows, kSectors);
  if (sensor.cues)
    encode_sector<true><<<blocks, kThreads, 0, stream>>>(sensor);
  else
    encode_sector<false><<<blocks, kThreads, 0, stream>>>(sensor);
  if (sensor.pixels) {
    static_assert(kGrid * kGrid % kWarps == 0);
    pool_tiles<<<dim3(rows, kGrid * kGrid / kWarps), kThreads, 0, stream>>>(sensor);
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace bruh::camera

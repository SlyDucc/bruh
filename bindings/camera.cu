// Reduce RGB-D filter peaks in one CUDA block per body and viewing sector.
#include <cuda_runtime.h>

#include <stdexcept>

#include "senses/camera.h"

namespace bruh::camera {
namespace {
constexpr int kThreads = 256, kWarp = 32, kWarps = kThreads / kWarp;
static_assert(kWarps == kFilters);

__device__ Peak warp_peak(Peak p) {
  for (int stride = kWarp / 2; stride; stride /= 2) {
    p.consider({__shfl_down_sync(0xffffffffU, p.score, stride), __shfl_down_sync(0xffffffffU, p.rank, stride),
                __shfl_down_sync(0xffffffffU, p.proximity, stride)});
  }
  return p;
}

__global__ void encode_sector(Sensor sensor) {
  const int row = blockIdx.x, sector = blockIdx.y;
  const int agents = sensor.source.env.agents, agent = row % agents;
  const auto scene = sensor.source.scene_at(row / agents);
  const senses::Frame eye(scene.bodies, agent);
  auto* out = sensor.features + static_cast<size_t>(row) * kFeatures + sector * kFilters * 4;
  if (!can_see(scene, eye, agent)) {
    if (threadIdx.x < kFilters * 4) out[threadIdx.x] = 0.f;
    return;
  }
  const float* filters = sensor.filters + static_cast<size_t>(row) * kFilters * 5;
  Peak peaks[kFilters]{};
  for (int i = threadIdx.x; i < kRays; i += kThreads) {
    const auto hit = trace(scene, eye, sensor.directions + 3 * (sector * kRays + i));
    sample(peaks, filters, hit, i);
  }
  __shared__ Peak winners[kFilters][kWarps];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
  for (int i = 0; i < kFilters; ++i) {
    const Peak peak = warp_peak(peaks[i]);
    if (lane == 0) winners[i][warp] = peak;
  }
  __syncthreads();
  const Peak winner = warp_peak(lane < kWarps ? winners[warp][lane] : Peak{});
  if (lane == 0) winner.write(out + 4 * warp, sector);
}
}  // namespace

void encode_cuda(const Sensor& sensor, int rows, cudaStream_t stream) {
  if (!rows) return;
  encode_sector<<<dim3(rows, kSectors), kThreads, 0, stream>>>(sensor);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace bruh::camera

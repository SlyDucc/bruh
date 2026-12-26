// Launch the bruh projection on the caller's CUDA stream.
#include <cuda_runtime.h>

#include <stdexcept>

#include "observe.h"
#include "senses/projection.h"

namespace bruh {
namespace {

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
  const int count = env.agents * senses::kTiles;
  const bool rows = worlds <= 65535 && count >= kThreads;
  const int width = rows ? count : worlds * count;
  const dim3 blocks(1 + (width - 1) / kThreads, rows ? worlds : 1);
  observe_kernel<<<blocks, kThreads, 0, stream>>>(projection, width, count);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace bruh

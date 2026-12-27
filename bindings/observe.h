// Project a current Sim frame into the inputs used by bruh's brains.
#pragma once

#include <span>

#include "agents/environment.h"

#ifdef SIM_CUDA
#include <cuda_runtime_api.h>
#endif

namespace bruh {

struct Perception {
  bool allow_hear = true;
  float hearing_radius = 12.f;
  bool vision_rays = false;
  int vision_range = 24;
  bool world_colors = false;
};

inline constexpr int kSpatialCells = 54;
inline constexpr int kSpatialChannels = 10;

int scalar_width(const sim::BodyConfig& body);

struct Observations {
  std::span<float> spatial;       // [worlds, agents, 54, 10]
  std::span<float> scalar;        // [worlds, agents, scalar_width(body)]
  std::span<float> aim_features;  // [worlds, agents, 10]
};

void observe(const sim::Environment& env, sim::ReadFrame frame, Perception perception, Observations output);

#ifdef SIM_CUDA
void observe_cuda(const sim::Environment& env, sim::ReadFrame frame, Perception perception, Observations output,
                  cudaStream_t stream);
#endif

}  // namespace bruh

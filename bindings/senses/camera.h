// Trace the forward RGB-D camera and select the strongest response to each inherited filter in each sector.
#pragma once

#include "projection.h"

namespace bruh::camera {

inline constexpr int kSide = 129, kSectors = 3, kFilters = 8;
inline constexpr int kWidth = kSide / kSectors, kRays = kSide * kWidth;
inline constexpr int kFeatures = kSectors * kFilters * 4;

struct Sensor {
  senses::Projection source;
  const float* directions;
  const float* filters;
  float* features;
};

struct Axis {
  int offset = 0;
  int sign;
  float stride, next;

  SIM_HD explicit Axis(float component)
      : sign(component < 0 ? -1 : 1), stride(component == 0 ? 1.e20f : 1.f / fabsf(component)), next(0.5f * stride) {}

  SIM_HD void advance() {
    offset += sign;
    next += stride;
  }
};

struct Hit {
  float red, green, blue, proximity;
};

SIM_HD inline Hit trace(const senses::ReadScene& scene, const senses::Frame& eye, const float* direction) {
  Axis forward(direction[0]), up(direction[1]), right(direction[2]);
  const auto& grid = scene.env.grid;
  for (;;) {
    if (forward.next <= right.next && forward.next <= up.next)
      forward.advance();
    else if (right.next <= up.next)
      right.advance();
    else
      up.advance();
    const auto point = eye.at(forward.offset, up.offset, right.offset);
    if (!point.inside(grid)) return {};
    const int site = grid.index(point.x, point.y, point.z);
    const int kind = scene.env.chem.id(scene.cells.material[site]);
    const bool body = senses::occupied(scene, point);
    if (!body && scene.env.chem.empty[kind]) continue;
    const float f = forward.offset, u = up.offset, r = right.offset;
    const float proximity = 1.f / sqrtf(f * f + u * u + r * r);
    if (body) return {1.f, -1.f, 1.f, proximity};
    const float scale = (1.f - 0.35f * scene.cells.moisture[site] / 255.f) / 255.f;
    const auto* rgb = scene.env.tables.color + scene.color_offset + 3 * kind;
    return {2.f * (rgb[0] * scale) - 1.f, 2.f * (rgb[1] * scale) - 1.f, 2.f * (rgb[2] * scale) - 1.f, proximity};
  }
}

struct Peak {
  float score;
  int rank;
  float proximity;

  SIM_HD void consider(Peak other) {
    if (other.score > score || (other.score == score && other.rank < rank)) *this = other;
  }

  SIM_HD void write(float* out, int sector) const {
    const int index = rank % kRays;
    const int x = sector * kWidth + index % kWidth, y = index / kWidth;
    const float strength = senses::activation(score);
    out[0] = strength;
    out[1] = strength * ((2 * x + 1 - kSide) / static_cast<float>(kSide));
    out[2] = strength * ((kSide - 1 - 2 * y) / static_cast<float>(kSide));
    out[3] = strength * proximity;
  }
};

// Prefer a ray close to the sector center on a flat surface. Row order breaks any remaining ties.
SIM_HD inline int rank(int index) {
  const int x = index % kWidth - kWidth / 2, y = index / kWidth - kSide / 2;
  return (x * x + y * y) * kRays + index;
}

SIM_HD inline void sample(Peak* peaks, const float* filters, Hit hit, int index) {
  if (!hit.proximity) return;
  for (int i = 0; i < kFilters; ++i) {
    const float* w = filters + i * 5;
    const float color = hit.red * w[0] + hit.green * w[1] + hit.blue * w[2];
    const float score = color + hit.proximity * w[3] + w[4];
    peaks[i].consider({score, rank(index), hit.proximity});
  }
}

SIM_HD inline bool can_see(const senses::ReadScene& scene, const senses::Frame& eye, int agent) {
  return scene.bodies.alive[agent] && eye.eye.inside(scene.env.grid) && (eye.fx || eye.fz);
}

void encode(const Sensor& sensor, int rows);
#ifdef SIM_CUDA
void encode_cuda(const Sensor& sensor, int rows, cudaStream_t stream);
#endif

}  // namespace bruh::camera

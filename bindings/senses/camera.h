// Trace the forward RGB-D camera and select filter peaks and optional color
// matches in each sector.
#pragma once

#include "agents/continuous.h"
#include "projection.h"

namespace bruh::camera {

inline constexpr int kSide = 129, kSectors = 3, kFilters = 8, kCues = 2;
inline constexpr int kWidth = kSide / kSectors, kRays = kSide * kWidth;
inline constexpr int kFeatures = kSectors * kFilters * 4;

struct Sensor {
  senses::Projection source;
  const float* directions;
  const float* filters;
  float* features;
  const float* cues = nullptr;
  float* matches = nullptr;
  const float* poses = nullptr;

  SIM_HD float* match_output(size_t row, int sector) const { return matches + (row * kSectors + sector) * kCues * 4; }
};

namespace motion = sim::agents::continuous;

struct View {
  float f{}, u{}, r{};
  motion::Rotation body{1, 0}, yaw{1, 0}, pitch{1, 0};

  SIM_HD View(const Sensor& sensor, size_t row, const senses::Frame& eye) {
    if (!sensor.poses) return;
    const float* p = sensor.poses + row * sim::kPoseWidth;
    const float x = motion::offset(p[motion::X]), z = motion::offset(p[motion::Z]);
    f = x * eye.fx + z * eye.fz;
    u = motion::offset(p[motion::Y]);
    r = z * eye.fx - x * eye.fz;
    const float heading = motion::offset(p[motion::Heading]);
    body = motion::rotation(0, heading);
    yaw = motion::rotation(0, heading + motion::control(p[motion::Yaw]));
    pitch = motion::rotation(0, motion::control(p[motion::Pitch]));
  }
};

struct Axis {
  int offset = 0;
  int sign;
  float stride, next;

  SIM_HD explicit Axis(float component, float origin)
      : sign(component < 0 ? -1 : 1),
        stride(component == 0 ? 1.e20f : 1.f / fabsf(component)),
        next(component == 0 ? 1.e20f : (0.5f - sign * origin) * stride) {}

  SIM_HD void advance() {
    offset += sign;
    next += stride;
  }
};

struct Hit {
  float red, green, blue, proximity;
  int site;
};

SIM_HD inline Hit trace(const senses::ReadScene& scene, const senses::Frame& eye, const View& view,
                        const float* direction) {
  const auto y = view.yaw, p = view.pitch;
  const float fwd = p.x * direction[0] - p.z * direction[1];
  Axis forward(y.x * fwd - y.z * direction[2], view.f);
  Axis up(p.z * direction[0] + p.x * direction[1], view.u);
  Axis right(y.z * fwd + y.x * direction[2], view.r);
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
    const float f = forward.offset - view.f, u = up.offset - view.u, r = right.offset - view.r;
    const float proximity = 1.f / sqrtf(f * f + u * u + r * r);
    if (body) return {1.f, 0.f, 1.f, proximity, site};
    const float scale = (1.f - 0.35f * scene.cells.moisture[site] / 255.f) / 255.f;
    const auto* rgb = scene.env.tables.color + scene.color_offset + 3 * kind;
    return {rgb[0] * scale, rgb[1] * scale, rgb[2] * scale, proximity, site};
  }
}

template <typename T>
struct Peak {
  float score;
  int rank;
  T value;

  SIM_HD void consider(Peak other) {
    if (other.score > score || (other.score == score && other.rank < rank)) *this = other;
  }
};

using FilterPeak = Peak<float>;
using Match = Peak<int>;

SIM_HD inline void write_peak(FilterPeak peak, float* out, int sector) {
  const int index = peak.rank % kRays;
  const int x = sector * kWidth + index % kWidth, y = index / kWidth;
  const float strength = senses::activation(peak.score);
  out[0] = strength;
  out[1] = strength * ((2 * x + 1 - kSide) / static_cast<float>(kSide));
  out[2] = strength * ((kSide - 1 - 2 * y) / static_cast<float>(kSide));
  out[3] = strength * peak.value;
}

SIM_HD inline void write_match(Match match, float* out, const sim::Grid& grid, const senses::Frame& eye,
                               const View& view) {
  if (!match.score) {
    out[0] = out[1] = out[2] = out[3] = 0.f;
    return;
  }
  const int dx = grid.x(match.value) - eye.eye.x, dz = grid.z(match.value) - eye.eye.z;
  out[0] = 1.f;
  const float f = dx * eye.fx + dz * eye.fz - view.f, r = dz * eye.fx - dx * eye.fz - view.r;
  out[1] = view.body.x * f + view.body.z * r;
  out[2] = grid.y(match.value) - eye.eye.y - view.u;
  out[3] = view.body.x * r - view.body.z * f;
}

// Prefer a ray close to the sector center on a flat surface. Row order breaks
// any remaining ties.
SIM_HD inline int rank(int index) {
  const int x = index % kWidth - kWidth / 2, y = index / kWidth - kSide / 2;
  return (x * x + y * y) * kRays + index;
}

SIM_HD inline void match_colors(Match* matches, const float* cues, Hit hit, int index) {
  // As in foraging.memory._cue, dividing out brightness removes the effect of
  // moisture.
  const float maximum = fmaxf(hit.red, fmaxf(hit.green, hit.blue));
  if (!maximum) return;
  const float r = hit.red / maximum, g = hit.green / maximum, b = hit.blue / maximum;
  for (int i = 0; i < kCues; ++i) {
    const auto* cue = cues + 3 * i;
    if (fabsf(r - cue[0]) < 0.04f && fabsf(g - cue[1]) < 0.04f && fabsf(b - cue[2]) < 0.04f)
      matches[i].consider({hit.proximity, rank(index), hit.site});
  }
}

template <bool Query>
SIM_HD inline void sample(FilterPeak* peaks, Match* matches, const Sensor& sensor, size_t row, Hit hit, int index) {
  if (!hit.proximity) return;
  const float* filters = sensor.filters + row * kFilters * 5;
  const float r = 2.f * hit.red - 1.f, g = 2.f * hit.green - 1.f, b = 2.f * hit.blue - 1.f;
  for (int i = 0; i < kFilters; ++i) {
    const float* w = filters + i * 5;
    const float color = r * w[0] + g * w[1] + b * w[2];
    const float score = color + hit.proximity * w[3] + w[4];
    peaks[i].consider({score, rank(index), hit.proximity});
  }
  if constexpr (Query) match_colors(matches, sensor.cues + row * kCues * 3, hit, index);
}

SIM_HD inline bool can_see(const senses::ReadScene& scene, const senses::Frame& eye, int agent) {
  return scene.bodies.alive[agent] && eye.eye.inside(scene.env.grid) && (eye.fx || eye.fz);
}

void encode(const Sensor& sensor, int rows);
#ifdef SIM_CUDA
void encode_cuda(const Sensor& sensor, int rows, cudaStream_t stream);
#endif

}  // namespace bruh::camera

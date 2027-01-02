// Trace the forward RGB-D camera and select filter peaks and optional color
// matches in each sector.
#pragma once

#include "agents/continuous.h"
#include "projection.h"
#include "textures.h"

namespace bruh::camera {

inline constexpr int kSide = 129, kSectors = 3, kFilters = 8, kCues = 2;
inline constexpr int kWidth = kSide / kSectors, kRays = kSide * kWidth;
inline constexpr int kFeatures = kSectors * kFilters * 4;
inline constexpr int kGrid = 8, kGridFeatures = kGrid * kGrid * 4;

struct alignas(4) Pixel {
  uint8_t r, g, b, depth;
};

struct Sensor {
  senses::Projection source;
  const float* directions;
  const float* filters;
  float* features;
  const float* cues = nullptr;
  float* matches = nullptr;
  const float* poses = nullptr;
  Pixel* pixels = nullptr;
  const uint8_t* textures = nullptr;

  SIM_HD float* match_output(size_t row, int sector) const { return matches + (row * kSectors + sector) * kCues * 4; }
  SIM_HD float* output(size_t row) const { return features + row * (pixels ? kFeatures + kGridFeatures : kFeatures); }
  SIM_HD Pixel* image(size_t row) const { return pixels + row * kSide * kSide; }
};

namespace motion = sim::agents::continuous;

struct Relative {
  float f, u, r;
};

struct View {
  float f{}, u{}, r{};
  motion::Rotation body{1, 0}, yaw{1, 0}, pitch{1, 0};
  const float* poses{};
  int self{};

  SIM_HD View(const Sensor& sensor, size_t row, const senses::Frame& eye) {
    if (!sensor.poses) return;
    self = static_cast<int>(row % sensor.source.env.agents);
    poses = sensor.poses + (row - self) * sim::kPoseWidth;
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

  SIM_HD Relative center(const senses::ReadScene& scene, const senses::Frame& eye, int i) const {
    const auto* pos = scene.bodies.pos + 3ULL * i;
    const float* pose = poses + static_cast<size_t>(i) * sim::kPoseWidth;
    const float x = pos[0] - eye.eye.x + motion::offset(pose[motion::X]);
    const float y = pos[1] - eye.eye.y + motion::offset(pose[motion::Y]) + (sim::kBodyHeight - 1.f) * 0.5f;
    const float z = pos[2] - eye.eye.z + motion::offset(pose[motion::Z]);
    return {x * eye.fx + z * eye.fz - f, y - u, z * eye.fx - x * eye.fz - r};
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

  SIM_HD void advance(bool step) {
    if (step) {
      offset += sign;
      next += stride;
    }
  }
};

struct Hit {
  float red, green, blue, proximity;
  int site;
  float gain = 1.f;
};

// The camera sees flames. Keeping contact colors stable lets a body still recognize the material it holds.
SIM_HD inline Hit with_flame(Hit hit) {
  hit.red = 0.25f * hit.red + 0.75f;
  hit.green = 0.25f * hit.green + 90.f / 255.f;
  hit.blue *= 0.25f;
  return hit;
}

inline constexpr float kMiss = 1.e20f;

SIM_HD inline float sphere_entry(Relative c, Relative ray, float norm2) {
  const float along = c.f * ray.f + c.u * ray.u + c.r * ray.r;
  const float distance2 = c.f * c.f + c.u * c.u + c.r * c.r;
  constexpr float kRadius2 = sim::kBodyRadius * sim::kBodyRadius;
  if (distance2 <= kRadius2) return 0;
  if (along <= 0) return kMiss;
  // Use the perpendicular distance so a small body remains visible far from the observer.
  const float x = c.u * ray.r - c.r * ray.u, y = c.r * ray.f - c.f * ray.r, z = c.f * ray.u - c.u * ray.f;
  const float d = kRadius2 * norm2 - (x * x + y * y + z * z);
  return d < 0 ? kMiss : (along - sqrtf(d)) / norm2;
}

SIM_HD inline float entry(Relative center, Relative ray) {
  constexpr float kHalf = sim::agents::capsule::kSegment * 0.5f;
  constexpr float kRadius2 = sim::kBodyRadius * sim::kBodyRadius;
  const float a = ray.f * ray.f + ray.r * ray.r;
  const float cross = center.f * ray.r - center.r * ray.f;
  const float d = kRadius2 * a - cross * cross;
  if (d < 0) return kMiss;
  if (a > 0) {
    const float along = center.f * ray.f + center.r * ray.r;
    const float t = (along - sqrtf(d)) / a;
    if (t >= 0 && fabsf(t * ray.u - center.u) <= kHalf) return t;
  }
  const float norm2 = a + ray.u * ray.u;
  const float top = sphere_entry({center.f, center.u + kHalf, center.r}, ray, norm2);
  const float bottom = sphere_entry({center.f, center.u - kHalf, center.r}, ray, norm2);
  return fminf(top, bottom);
}

struct Occluder {
  float time = kMiss;
  Hit hit{};
};

SIM_HD inline Occluder nearest_body(const senses::ReadScene& scene, const senses::Frame& eye, const View& view,
                                    Relative ray) {
  Occluder nearest;
  if (!view.poses) return nearest;
  for (int i = 0; i < scene.env.agents; ++i) {
    if (i == view.self || !scene.bodies.alive[i]) continue;
    const auto c = view.center(scene, eye, i);
    const float time = entry(c, ray);
    if (time >= nearest.time) continue;
    const float norm = sqrtf(c.f * c.f + c.u * c.u + c.r * c.r);
    // Negative sites refer to bodies. A matched color then reports the fractional center of that body.
    nearest = {time, {1.f, 0.f, 1.f, 1.f / fmaxf(norm, sim::kBodyRadius), -1 - i}};
  }
  return nearest;
}

SIM_HD inline Hit trace(const senses::ReadScene& scene, const senses::Frame& eye, const View& view,
                        const float* direction, const uint8_t* textures) {
  const auto y = view.yaw, p = view.pitch;
  const float fwd = p.x * direction[0] - p.z * direction[1];
  const Relative ray{y.x * fwd - y.z * direction[2], p.z * direction[0] + p.x * direction[1],
                     y.z * fwd + y.x * direction[2]};
  Axis forward(ray.f, view.f), up(ray.u, view.u), right(ray.r, view.r);
  const auto nearest = nearest_body(scene, eye, view, ray);
  const auto& grid = scene.env.grid;
  for (;;) {
    // Keep the original tie order and let adjacent rays advance different axes without a three-way branch.
    const bool cross_f = forward.next <= right.next && forward.next <= up.next;
    const bool cross_r = !cross_f && right.next <= up.next;
    const float time = cross_f ? forward.next : cross_r ? right.next : up.next;
    if (nearest.time < kMiss && nearest.time <= time) return nearest.hit;
    forward.advance(cross_f);
    right.advance(cross_r);
    up.advance(!cross_f && !cross_r);
    const auto point = eye.at(forward.offset, up.offset, right.offset);
    if (!point.inside(grid)) return {};
    const int site = grid.index(point.x, point.y, point.z);
    const int kind = scene.env.chem.id(scene.cells.material[site]);
    const bool body = !view.poses && senses::occupied(scene, point);
    if (!body && scene.env.chem.empty[kind]) continue;
    const float f = forward.offset - view.f, u = up.offset - view.u, r = right.offset - view.r;
    const float proximity = 1.f / sqrtf(f * f + u * u + r * r);
    if (body) return {1.f, 0.f, 1.f, proximity, site};
    const float scale = (1.f - 0.35f * scene.cells.moisture[site] / 255.f) / 255.f;
    const auto* rgb = scene.env.tables.color + scene.color_offset + 3 * kind;
    const float gain = textures ? face_gain(textures + kind * kFaceBytes, eye, cross_f, cross_r, time * ray.f - f,
                                            time * ray.u - u, time * ray.r - r, time)
                                : 1.f;
    Hit hit{rgb[0] * scale, rgb[1] * scale, rgb[2] * scale, proximity, site, gain};
    return scene.cells.burn[site] ? with_flame(hit) : hit;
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

SIM_HD inline void write_match(Match match, float* out, const senses::ReadScene& scene, const senses::Frame& eye,
                               const View& view) {
  if (!match.score) {
    out[0] = out[1] = out[2] = out[3] = 0.f;
    return;
  }
  Relative target;
  if (match.value < 0) {
    target = view.center(scene, eye, -1 - match.value);
  } else {
    const auto& grid = scene.env.grid;
    const int dx = grid.x(match.value) - eye.eye.x, dz = grid.z(match.value) - eye.eye.z;
    target = {dx * eye.fx + dz * eye.fz - view.f, grid.y(match.value) - eye.eye.y - view.u,
              dz * eye.fx - dx * eye.fz - view.r};
  }
  out[0] = 1.f;
  out[1] = view.body.x * target.f + view.body.z * target.r;
  out[2] = target.u;
  out[3] = view.body.x * target.r - view.body.z * target.f;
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

// Sample a block's visible face at the camera ray's entry point.
#pragma once

#include "geometry.h"

namespace bruh::camera {

inline constexpr int kFaceBytes = 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2;

SIM_HD inline int texel(float uv, int side) {
  const int i = static_cast<int>(uv * side);
  return i < 0 ? 0 : (i < side ? i : side - 1);
}

SIM_HD inline float texture_gain(const uint8_t* texture, float u, float v, float distance) {
  // At 129 rays over pi radians a block covers about 41 / distance pixels.
  // Average before sampling when fine details would alias into false edges.
  if (distance >= 29.f) return 1.f;
  const int level = (distance >= 3.6f) + (distance >= 7.2f) + (distance >= 14.5f);
  const int side = 16 >> level;
  const int start = (256 - side * side) * 4 / 3;
  const int index = start + texel(v, side) * side + texel(u, side);
  return texture[index] * (1.f / 192.f);
}

SIM_HD inline float face_gain(const uint8_t* texture, const senses::Frame& eye, bool forward, bool right, float f,
                              float y, float r, float distance) {
  // Rotate the offset from the cell center back into world space. Opposite faces share the same axes.
  const float x = 0.5f + f * eye.fx - r * eye.fz;
  const float z = 0.5f + f * eye.fz + r * eye.fx;
  const bool across_x = eye.fx ? forward : right;
  return texture_gain(texture, across_x ? z : x, forward || right ? 0.5f - y : z, distance);
}

}  // namespace bruh::camera

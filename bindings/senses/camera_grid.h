// Pool the same visible RGB-D samples into local edges, contrast and depth on CPU and CUDA.
#pragma once

#include "camera.h"

namespace bruh::camera {

// Tiles share a boundary ray so an edge on the border of two tiles cannot disappear.
inline constexpr int kSpan = (kSide - 1) / kGrid, kTile = kSpan + 1;
static_assert(kSpan * kGrid == kSide - 1);

SIM_HD inline uint8_t channel(float x) { return static_cast<uint8_t>(255.f * (x < 1.f ? x : 1.f) + 0.5f); }

SIM_HD inline void store_pixel(Pixel* image, int sector, int i, Hit hit) {
  const int index = (i / kWidth) * kSide + sector * kWidth + i % kWidth;
  // Keep zero for a miss even at the far edge of a large world.
  const auto depth = hit.proximity ? 1 + static_cast<int>(254.f * hit.proximity / (1.f + hit.proximity) + 0.5f) : 0;
  // Texture changes spatial detail while the color filter bank and hue queries keep the base color.
  image[index] = {channel(hit.red * hit.gain), channel(hit.green * hit.gain), channel(hit.blue * hit.gain),
                  static_cast<uint8_t>(depth)};
}

SIM_HD inline int larger(int a, int b) { return a > b ? a : b; }

SIM_HD inline int difference(Pixel a, Pixel b) {
  // Sky has no color. At a silhouette only the depth discontinuity contributes.
  const int depth = abs(a.depth - b.depth);
  if (!a.depth || !b.depth) return depth;
  return larger(larger(abs(a.r - b.r), abs(a.g - b.g)), larger(abs(a.b - b.b), depth));
}

struct Tile {
  int dx{}, dy{}, depth{}, hits{}, low = 1020, high{};

  SIM_HD void add(const Pixel* image, int tile, int i) {
    const int x = i % kTile, y = i / kTile;
    const int origin = ((tile / kGrid) * kSide + tile % kGrid) * kSpan;
    const Pixel* p = image + origin + y * kSide + x;
    if (x < kSpan) dx += difference(*p, p[1]);
    if (y < kSpan) dy += difference(*p, p[kSide]);
    if (!p->depth) return;
    const int brightness = p->r + 2 * p->g + p->b;
    low = brightness < low ? brightness : low;
    high = larger(high, brightness);
    depth += p->depth;
    ++hits;
  }

  SIM_HD void write(float* out) const {
    constexpr float scale = 255.f * kSpan * kTile;
    out[0] = dx / scale;
    out[1] = dy / scale;
    out[2] = hits ? (high - low) / 1020.f : 0.f;
    out[3] = hits ? depth / (255.f * hits) : 0.f;
  }
};

}  // namespace bruh::camera

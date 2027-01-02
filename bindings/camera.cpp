// Encode filter peaks and optional spatial detail from a single RGB-D view.
#include "senses/camera_grid.h"

namespace bruh::camera {

static void pool(const Sensor& sensor, int row, bool visible) {
  for (int tile = 0; tile < kGrid * kGrid; ++tile) {
    Tile stats;
    if (visible) {
      const auto* pixels = sensor.image(row);
      for (int i = 0; i < kTile * kTile; ++i) stats.add(pixels, tile, i);
    }
    stats.write(sensor.output(row) + kFeatures + 4 * tile);
  }
}

template <bool Query>
static void encode_rows(const Sensor& sensor, int rows) {
  const int agents = sensor.source.env.agents;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows >= 16)
#endif
  for (int row = 0; row < rows; ++row) {
    const auto scene = sensor.source.scene_at(row / agents);
    const int agent = row % agents;
    const senses::Frame eye(scene.bodies, agent);
    const View view(sensor, row, eye);
    const bool visible = can_see(scene, eye, agent);
    for (int sector = 0; sector < kSectors; ++sector) {
      FilterPeak peaks[kFilters]{};
      Match matches[kCues]{};
      if (visible) {
        for (int i = 0; i < kRays; ++i) {
          const auto hit = trace(scene, eye, view, sensor.directions + 3 * (sector * kRays + i), sensor.textures);
          if (sensor.pixels) store_pixel(sensor.image(row), sector, i, hit);
          sample<Query>(peaks, matches, sensor, row, hit, i);
        }
      }
      auto* out = sensor.output(row) + sector * kFilters * 4;
      for (int i = 0; i < kFilters; ++i) write_peak(peaks[i], out + i * 4, sector);
      if constexpr (Query) {
        auto* targets = sensor.match_output(row, sector);
        for (int i = 0; i < kCues; ++i) write_match(matches[i], targets + i * 4, scene, eye, view);
      }
    }
    if (sensor.pixels) pool(sensor, row, visible);
  }
}

void encode(const Sensor& sensor, int rows) {
  if (sensor.cues) return encode_rows<true>(sensor, rows);
  encode_rows<false>(sensor, rows);
}

}  // namespace bruh::camera

// Encode the RGB-D view without keeping a full pixel buffer for each body.
#include "senses/camera.h"

namespace bruh::camera {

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
    for (int sector = 0; sector < kSectors; ++sector) {
      FilterPeak peaks[kFilters]{};
      Match matches[kCues]{};
      if (can_see(scene, eye, agent)) {
        for (int i = 0; i < kRays; ++i) {
          const auto hit = trace(scene, eye, view, sensor.directions + 3 * (sector * kRays + i));
          sample<Query>(peaks, matches, sensor, row, hit, i);
        }
      }
      auto* out = sensor.features + static_cast<size_t>(row) * kFeatures + sector * kFilters * 4;
      for (int i = 0; i < kFilters; ++i) write_peak(peaks[i], out + i * 4, sector);
      if constexpr (Query) {
        auto* targets = sensor.match_output(row, sector);
        for (int i = 0; i < kCues; ++i) write_match(matches[i], targets + i * 4, scene.env.grid, eye, view);
      }
    }
  }
}

void encode(const Sensor& sensor, int rows) {
  if (sensor.cues) return encode_rows<true>(sensor, rows);
  encode_rows<false>(sensor, rows);
}

}  // namespace bruh::camera

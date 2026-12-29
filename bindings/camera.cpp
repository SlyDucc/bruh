// Encode the RGB-D view without keeping a full pixel buffer for each body.
#include "senses/camera.h"

namespace bruh::camera {

void encode(const Sensor& sensor, int rows) {
  const int agents = sensor.source.env.agents;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows >= 16)
#endif
  for (int row = 0; row < rows; ++row) {
    const auto scene = sensor.source.scene_at(row / agents);
    const int agent = row % agents;
    const senses::Frame eye(scene.bodies, agent);
    const float* filters = sensor.filters + static_cast<size_t>(row) * kFilters * 5;
    for (int sector = 0; sector < kSectors; ++sector) {
      Peak peaks[kFilters]{};
      if (can_see(scene, eye, agent)) {
        for (int i = 0; i < kRays; ++i) {
          const auto hit = trace(scene, eye, sensor.directions + 3 * (sector * kRays + i));
          sample(peaks, filters, hit, i);
        }
      }
      auto* out = sensor.features + static_cast<size_t>(row) * kFeatures + sector * kFilters * 4;
      for (int i = 0; i < kFilters; ++i) peaks[i].write(out + i * 4, sector);
    }
  }
}

}  // namespace bruh::camera

// Encode spatial, scalar and aim features with the same rules on CPU and GPU.
#pragma once

#include "geometry.h"
#include "math.h"

namespace bruh::senses {

using sim::from_bf16;

inline constexpr int kTiles = kSpatialCells / 2;
inline constexpr int kBaseScalars = 16;

SIM_HD inline void material_features(const ReadScene& scene, int material, uint8_t moisture, float* values) {
  constexpr float kScale = 1.f / 255.f;
  // A single patch rounds the moisture term before applying it to the color.
  const float lightness = scene.env.agents == 1 && scene.env.grid.worlds == 1
                              ? 1.f - 0.35f * (moisture * kScale)
                              : scene.env.chem.multiply_add(-0.35f, moisture * kScale, 1.f);
  for (int i = 0; i < 3; ++i) values[i] = (scene.env.tables.color[material * 3 + i] * kScale) * lightness;
  values[3] = scene.env.chem.state[material] * (1.f / 3.f);
  values[4] = log_density(scene.env.chem.density[material]);
}

SIM_HD inline float temperature(uint16_t value) { return activation((from_bf16(value) - 20.f) * 0.01f); }

struct Reading {
  float values[kSpatialChannels]{};

  SIM_HD void add(const Reading& other) {
    for (int c = 0; c < kSpatialChannels; ++c) values[c] += other.values[c];
  }

  SIM_HD void write(float* out) const {
    for (int c = 0; c < kSpatialChannels; ++c) out[c] = values[c];
  }
};

// Pool sight, contact and ambient channels over their own valid cells.
struct Counts {
  int sight = 0, contact = 0, ambient = 0;

  SIM_HD int for_channel(int channel) const {
    if (channel == 7 || channel == 8) return ambient;
    if (channel == 5 || channel == 9) return contact;
    return sight;
  }
};

SIM_HD inline Reading patch_cell(const ReadScene& scene, const Frame& frame, int f, int u, int r, Counts& counts) {
  const auto target = frame.at(f, u, r);
  const auto& grid = scene.env.grid;
  if (!target.inside(grid)) return {};
  const auto& cells = scene.cells;
  const int site = grid.index(target.x, target.y, target.z);
  const int coarse = ((target.x / 2) * (grid.ny / 2) + target.y / 2) * (grid.nz / 2) + target.z / 2;
  const bool sight = f >= 0 && visible(scene, frame.eye, target);
  const bool contact = sight || (f == -1 && u == 0 && r == 0);
  counts.sight += sight;
  counts.contact += contact;
  ++counts.ambient;
  Reading reading;
  auto* values = reading.values;
  if (sight) {
    material_features(scene, scene.env.chem.id(cells.material[site]), cells.moisture ? cells.moisture[site] : 0,
                      values);
  }
  values[5] = contact ? temperature(cells.temp[site]) : 0.f;
  values[6] = sight ? from_bf16(cells.light[site]) : 0.f;
  values[7] = activation(from_bf16(cells.odor[coarse]));
  values[8] = activation(from_bf16(cells.sound[coarse]));
  values[9] = contact && (f || u || r) && occupied(scene, target);
  return reading;
}

SIM_HD inline void pool(const ReadScene& scene, const Frame& frame, int tile, float* out) {
  const int f = 3 * (tile / 9) - 2;
  const int u = 3 * (tile / 3 % 3) - 4;
  const int r = 3 * (tile % 3) - 4;
  Counts counts;
  Reading sum;
  // Preserve the order of the reference reductions on each backend.
#ifdef __CUDA_ARCH__
  for (int k = 0; k < 3; ++k) {
    Reading plane;
    for (int j = 0; j < 3; ++j) {
      Reading row;
      for (int i = 0; i < 3; ++i) row.add(patch_cell(scene, frame, f + i, u + j, r + k, counts));
      plane.add(row);
    }
    sum.add(plane);
  }
#else
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Reading row;
      auto& accumulator = scene.env.grid.worlds == 1 ? row : sum;
      for (int k = 0; k < 3; ++k) accumulator.add(patch_cell(scene, frame, f + i, u + j, r + k, counts));
      if (scene.env.grid.worlds == 1) sum.add(row);
    }
  }
#endif
  for (int c = 0; c < kSpatialChannels; ++c) {
    const int n = counts.for_channel(c);
    out[c] = n ? divide(sum.values[c], static_cast<float>(n)) : 0.f;
  }
}

SIM_HD inline void cast_ray(const ReadScene& scene, const Frame& frame, int tile, float* out) {
  const auto ray = direction(tile);
  const auto& cells = scene.cells;
  for (int step = 1; step <= scene.perception.vision_range; ++step) {
    const auto target =
        frame.at(static_cast<int>(nearbyintf(step * ray.forward)), static_cast<int>(nearbyintf(step * ray.up)),
                 static_cast<int>(nearbyintf(step * ray.right)));
    if (!target.inside(scene.env.grid)) break;
    const int site = scene.env.grid.index(target.x, target.y, target.z);
    const int material = scene.env.chem.id(cells.material[site]);
    const bool present = occupied(scene, target);
    if (scene.env.chem.empty[material] && !present) continue;
    material_features(scene, material, cells.moisture ? cells.moisture[site] : 0, out);
    out[5] = temperature(cells.temp[site]);
    out[6] = from_bf16(cells.light[site]);
    out[7] = 1.f / (1.f + step);
    out[8] = 0.f;
    out[9] = present;
    return;
  }
  Reading{}.write(out);
}

SIM_HD inline float direction_component(float value, float total) {
  return total > 0.f ? fminf(1.f, fmaxf(-1.f, divide(value, total))) : 0.f;
}

SIM_HD inline void hear(const ReadScene& scene, int agent, float* out) {
  const int channels = scene.env.body.signal_channels;
  const auto& bodies = scene.bodies;
  const Frame frame(bodies, agent);
  const float radius = fmaxf(scene.perception.hearing_radius, 1e-6f);
  const bool tf32 = uses_tf32(scene.env.agents, channels);
  for (int c = 0; c < channels; ++c) out[c] = scene.env.agents == 1 ? 0.f * bodies.signal[c] : 0.f;
  float total = 0.f, mean_x = 0.f, mean_z = 0.f;
  for (int i = 0; i < scene.env.agents; ++i) {
    if (i == agent || !bodies.alive[i]) continue;
    const auto* pos = bodies.pos + 3ULL * i;
    const float dx = static_cast<float>(pos[0]) - frame.eye.x;
    const float dy = static_cast<float>(pos[1]) - frame.eye.y;
    const float dz = static_cast<float>(pos[2]) - frame.eye.z;
    const float distance = signal_root(dx * dx + dy * dy + dz * dz);
    if (distance > 2.f * radius) continue;
    const float attenuation = divide(1.f, scene.env.chem.multiply_add(distance, 1.f / radius, 1.f));
    const float gain = signal_operand(attenuation, tf32);
    float energy = 0.f;
    const auto* signal = bodies.signal + static_cast<size_t>(i) * channels;
    for (int c = 0; c < channels; ++c) {
      // Small CPU matrix products switch to a separate multiply at these widths.
      const float value = signal_operand(signal[c], tf32);
      out[c] = scene.env.agents >= 9 && scene.env.agents <= 12 ? out[c] + gain * value
                                                               : scene.env.chem.multiply_add(gain, value, out[c]);
      // The first pair rounds the second square before adding the first.
      const int j = channels > 1 && c < 2 ? 1 - c : c;
      energy = scene.env.chem.multiply_add(signal[j], signal[j], energy);
    }
    const float magnitude = signal_root(energy);
    const float weight = attenuation * magnitude;
    const float horizontal = signal_root(dx * dx + dz * dz);
    total = scene.env.chem.multiply_add(attenuation, magnitude, total);
    if (horizontal > 0.f) {
      mean_x = scene.env.chem.multiply_add(weight, divide(dx, horizontal), mean_x);
      mean_z = scene.env.chem.multiply_add(weight, divide(dz, horizontal), mean_z);
    }
  }
  for (int c = 0; c < channels; ++c) out[c] = tf32 ? tanhf(out[c]) : activation(out[c]);
  out[channels] = direction_component(mean_x * frame.fx + mean_z * frame.fz, total);
  out[channels + 1] = direction_component(mean_x * (-frame.fz) + mean_z * frame.fx, total);
  if (!scene.perception.allow_hear) {
    for (int c = 0; c < channels + 2; ++c) out[c] *= 0.f;
  }
}

// One tile owns one row of the near patch and one pooled cell or ray. The
// center row of the front face also owns the unmasked aim reading.
SIM_HD inline void sense_tile(const ReadScene& scene, int agent, int tile, float* spatial, float* aim) {
  auto* near = spatial + static_cast<size_t>(tile) * kSpatialChannels;
  auto* far = near + static_cast<size_t>(kTiles) * kSpatialChannels;
  constexpr int kAimTile = 22;
  const auto clear = [&] {
    Reading{}.write(near);
    Reading{}.write(far);
    if (tile == kAimTile) Reading{}.write(aim);
  };
  if (!scene.bodies.alive[agent]) return clear();
  const Frame frame(scene.bodies, agent);
  if (!frame.eye.inside(scene.env.grid)) return clear();
  Counts counts;
  const auto cell = patch_cell(scene, frame, tile / 9 - 1, tile / 3 % 3 - 1, tile % 3 - 1, counts);
  cell.write(near);
  if (tile == kAimTile) cell.write(aim);
  if (scene.perception.vision_rays) {
    cast_ray(scene, frame, tile, far);
  } else {
    pool(scene, frame, tile, far);
  }
}

SIM_HD inline void sense_scalars(const ReadScene& scene, int agent, float* scalar, int width) {
  const auto& bodies = scene.bodies;
  const auto& cfg = scene.env.body;
  if (!bodies.alive[agent]) {
    for (int c = 0; c < width; ++c) scalar[c] = 0.f;
    return;
  }
  scalar[0] = bodies.energy[agent] * (1.f / cfg.max_energy);
  scalar[1] = bodies.health[agent] * (1.f / cfg.max_health);
  scalar[2] = activation((bodies.body_temp[agent] - 20.f) * 0.02f);
  scalar[3] = bodies.grounded[agent];
  for (int i = 0; i < 4; ++i) scalar[4 + i] = bodies.facing[agent] == i;
  int count = 0;
  size_t top = 0;
  for (int i = 0; i < cfg.inventory_size; ++i) {
    const auto slot = static_cast<size_t>(agent) * cfg.inventory_size + i;
    if (bodies.inv_has[slot]) {
      ++count;
      top = slot;
    }
  }
  scalar[8] = count * (1.f / cfg.inventory_size);
  if (count) {
    material_features(scene, scene.env.chem.id(bodies.inv_mat[top]), 0, scalar + 9);
    scalar[14] = temperature(bodies.inv_temp[top]);
  } else {
    for (int c = 9; c <= 14; ++c) scalar[c] = 0.f;
  }
  scalar[15] = bodies.oxygen[agent];
  if (cfg.signal_channels > 0) hear(scene, agent, scalar + kBaseScalars);
}

struct Projection {
  sim::Environment env;
  sim::ReadFrame frame;
  Perception perception;
  int width{};
  float* spatial{};
  float* scalar{};
  float* aim{};

  SIM_HD void project(int world, int i) const {
    const ReadScene scene{env, frame.cells.world(env.grid, world), frame.bodies.world(world, env.agents, env.body),
                          perception};
    const int agent = i / kTiles;
    const int tile = i % kTiles;
    const size_t row = static_cast<size_t>(world) * env.agents + agent;
    sense_tile(scene, agent, tile, spatial + row * kSpatialCells * kSpatialChannels, aim + row * kSpatialChannels);
    if (tile == 0) sense_scalars(scene, agent, scalar + row * width, width);
  }
};

Projection prepare(const sim::Environment& env, sim::ReadFrame frame, Perception perception, Observations output);

}  // namespace bruh::senses

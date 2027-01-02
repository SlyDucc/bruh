// Encode spatial, scalar and aim features with the same rules on CPU and GPU.
#pragma once

#include "geometry.h"
#include "math.h"

namespace bruh::senses {

using sim::from_bf16;

inline constexpr int kTiles = kSpatialCells / 2;
inline constexpr int kAimTile = 22;
inline constexpr int kBaseScalars = 16;

// Blend the flame with the surface so different fuels keep some of their original color.
SIM_HD inline void flame(float& red, float& green, float& blue) {
  red = 0.25f * red + 0.75f;
  green = 0.25f * green + 90.f / 255.f;
  blue *= 0.25f;
}

SIM_HD inline void material_features(const ReadScene& scene, int material, uint8_t moisture, bool burning,
                                     float* values) {
  constexpr float kScale = 1.f / 255.f;
  const float lightness = scene.env.chem.multiply_add(-0.35f, moisture * kScale, 1.f);
  const auto* rgb = scene.env.tables.color + scene.color_offset + material * 3;
  for (int i = 0; i < 3; ++i) values[i] = (rgb[i] * kScale) * lightness;
  if (burning) flame(values[0], values[1], values[2]);
  values[3] = scene.env.chem.state[material] * (1.f / 3.f);
  values[4] = log_density(scene.env.chem.density[material]);
}

SIM_HD inline float temperature(uint16_t value) { return activation((from_bf16(value) - 20.f) * 0.01f); }

struct Reading {
  float values[kSpatialChannels]{};
  float non_air_rgb[3]{};

  SIM_HD void add(const Reading& other) {
    for (int c = 0; c < kSpatialChannels; ++c) values[c] += other.values[c];
    for (int c = 0; c < 3; ++c) non_air_rgb[c] += other.non_air_rgb[c];
  }

  SIM_HD void write(float* out) const {
    for (int c = 0; c < kSpatialChannels; ++c) out[c] = values[c];
  }
};

SIM_HD inline bool ambient_channel(int channel) { return channel == 7 || channel == 8; }

// Pool sight, contact and ambient channels over their own valid cells.
struct Counts {
  int sight = 0, contact = 0, ambient = 0, non_air = 0;

  SIM_HD int for_channel(int channel) const {
    if (ambient_channel(channel)) return ambient;
    if (channel == 5 || channel == 9) return contact;
    return sight;
  }

  SIM_HD float mean(int channel, float sum, float non_air_sum) const {
    // Keep the original sky color when only air is visible, and zero when the view is blocked.
    if (channel < 3 && non_air) return divide(non_air_sum, static_cast<float>(non_air));
    const int n = for_channel(channel);
    return n ? divide(sum, static_cast<float>(n)) : 0.f;
  }
};

// Keep off-axis objects out of the center column so a mirrored pair suggests opposite turns.
struct LateralBand {
  int first, width;
};

SIM_HD inline LateralBand lateral_band(int slot, bool ambient) {
  if (ambient) return {3 * slot - 4, 3};
  if (slot == 1) return {0, 1};
  return {slot == 0 ? -4 : 1, 4};
}

SIM_HD inline void read_ambient(const ReadScene& scene, Point target, Counts& counts, Reading& reading) {
  const auto& grid = scene.env.grid;
  const int coarse = ((target.x / 2) * (grid.ny / 2) + target.y / 2) * (grid.nz / 2) + target.z / 2;
  ++counts.ambient;
  reading.values[7] = activation(from_bf16(scene.cells.odor[coarse]));
  reading.values[8] = activation(from_bf16(scene.cells.sound[coarse]));
}

SIM_HD inline Reading read_spatial(const ReadScene& scene, const Frame& frame, Point target, int f, int u, int r,
                                   Counts& counts) {
  const auto& cells = scene.cells;
  const int site = scene.env.grid.index(target.x, target.y, target.z);
  const bool sight = f >= 0 && visible(scene, frame.eye, target);
  const bool contact = sight || (f == -1 && u == 0 && r == 0);
  counts.sight += sight;
  counts.contact += contact;
  Reading reading;
  auto* values = reading.values;
  if (sight) {
    const int material = scene.env.chem.id(cells.material[site]);
    material_features(scene, material, cells.moisture ? cells.moisture[site] : 0, cells.burn[site], values);
    if (material != scene.env.chem.air) {
      ++counts.non_air;
      for (int c = 0; c < 3; ++c) reading.non_air_rgb[c] = values[c];
    }
  }
  values[5] = contact ? temperature(cells.temp[site]) : 0.f;
  values[6] = sight ? from_bf16(cells.light[site]) : 0.f;
  values[9] = contact && (f || u || r) && occupied(scene, target);
  return reading;
}

SIM_HD inline Reading patch_cell(const ReadScene& scene, const Frame& frame, int f, int u, int r, Counts& counts) {
  const auto target = frame.at(f, u, r);
  if (!target.inside(scene.env.grid)) return {};
  auto reading = read_spatial(scene, frame, target, f, u, r, counts);
  read_ambient(scene, target, counts, reading);
  return reading;
}

inline void pool(const ReadScene& scene, const Frame& frame, int tile, float* out) {
  const int f = 3 * (tile / 9) - 2;
  const int u = 3 * (tile / 3 % 3) - 4;
  const auto spatial = lateral_band(tile % 3, false);
  const auto ambient = lateral_band(tile % 3, true);
  Counts counts;
  Reading sum;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int r = spatial.first; r < spatial.first + spatial.width; ++r) {
        const auto target = frame.at(f + i, u + j, r);
        if (target.inside(scene.env.grid)) sum.add(read_spatial(scene, frame, target, f + i, u + j, r, counts));
      }
      for (int r = ambient.first; r < ambient.first + ambient.width; ++r) {
        const auto target = frame.at(f + i, u + j, r);
        if (!target.inside(scene.env.grid)) continue;
        Reading cell;
        read_ambient(scene, target, counts, cell);
        sum.add(cell);
      }
    }
  }
  for (int c = 0; c < kSpatialChannels; ++c) {
    out[c] = counts.mean(c, sum.values[c], c < 3 ? sum.non_air_rgb[c] : 0.f);
  }
}

SIM_HD inline void cast_ray(const ReadScene& scene, const Frame& frame, int tile, float* out) {
  const auto ray = direction(tile);
  const auto& cells = scene.cells;
  RayAxis forward(ray.forward), up(ray.up), right(ray.right);
  while (true) {
    auto& first = forward.before(up) ? forward : up;
    auto& axis = first.before(right) ? first : right;
    const int64_t face = axis.next_face();
    if (face > int64_t{axis.speed} * scene.perception.vision_range) break;
    ++axis.cells;
    const auto target =
        frame.at(forward.cells, ray.up < 0 ? -up.cells : up.cells, ray.right < 0 ? -right.cells : right.cells);
    if (!target.inside(scene.env.grid)) break;
    const int site = scene.env.grid.index(target.x, target.y, target.z);
    const int material = scene.env.chem.id(cells.material[site]);
    const bool present = occupied(scene, target);
    if (scene.env.chem.empty[material] && !present) continue;
    material_features(scene, material, cells.moisture ? cells.moisture[site] : 0, cells.burn[site], out);
    out[5] = temperature(cells.temp[site]);
    out[6] = from_bf16(cells.light[site]);
    // Keep the original integer distance buckets for proximity.
    const int step = static_cast<int>((face + axis.speed - 1) / axis.speed);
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
  // Multiplying by zero would preserve the signs of the call and its direction.
  if (!scene.perception.allow_hear) {
    for (int c = 0; c < channels + 2; ++c) out[c] = 0.f;
    return;
  }
  const auto& bodies = scene.bodies;
  const Frame frame(bodies, agent);
  const float radius = fmaxf(scene.perception.hearing_radius, 1e-6f);
  for (int c = 0; c < channels; ++c) out[c] = 0.f;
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
    float energy = 0.f;
    const auto* signal = bodies.signal + static_cast<size_t>(i) * channels;
    for (int c = 0; c < channels; ++c) {
      out[c] = scene.env.chem.multiply_add(attenuation, signal[c], out[c]);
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
  for (int c = 0; c < channels; ++c) out[c] = activation(out[c]);
  out[channels] = direction_component(mean_x * frame.fx + mean_z * frame.fz, total);
  out[channels + 1] = direction_component(mean_x * (-frame.fz) + mean_z * frame.fx, total);
}

// One tile owns one row of the near patch and one pooled cell or ray. The
// center row of the front face also owns the unmasked aim reading.
SIM_HD inline void sense_tile(const ReadScene& scene, int agent, int tile, float* spatial, float* aim) {
  auto* near = spatial + static_cast<size_t>(tile) * kSpatialChannels;
  auto* far = near + static_cast<size_t>(kTiles) * kSpatialChannels;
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
#ifndef __CUDA_ARCH__
  if (!scene.perception.vision_rays) return pool(scene, frame, tile, far);
#endif
  cast_ray(scene, frame, tile, far);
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
    material_features(scene, scene.env.chem.id(bodies.inv_mat[top]), 0, bodies.inv_burn[top], scalar + 9);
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

  SIM_HD ReadScene scene_at(int world) const {
    const size_t offset = perception.world_colors ? static_cast<size_t>(world) * env.chem.kinds * 3 : 0;
    return {env, frame.cells.world(env.grid, world), frame.bodies.world(world, env.agents, env.body),
            perception, offset};
  }

  SIM_HD void project(int world, int i) const {
    const auto scene = scene_at(world);
    const int agent = i / kTiles;
    const int tile = i % kTiles;
    const size_t row = static_cast<size_t>(world) * env.agents + agent;
    sense_tile(scene, agent, tile, spatial + row * kSpatialCells * kSpatialChannels, aim + row * kSpatialChannels);
    if (tile == 0) sense_scalars(scene, agent, scalar + row * width, width);
  }
};

Projection prepare(const sim::Environment& env, sim::ReadFrame frame, Perception perception, Observations output);

}  // namespace bruh::senses

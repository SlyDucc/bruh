// Validate the projection inputs for both backends and run the CPU projection.
#include "observe.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "senses/projection.h"

namespace bruh {
namespace {

constexpr int kLimit = std::numeric_limits<int>::max();

struct Range {
  uintptr_t begin, end;

  template <class T>
  Range(const T* data, size_t count) : begin(reinterpret_cast<uintptr_t>(data)) {
    if (!data || begin % alignof(T) || count > (std::numeric_limits<uintptr_t>::max() - begin) / sizeof(T)) {
      throw std::invalid_argument("missing, misaligned or overflowing observation buffer");
    }
    end = begin + count * sizeof(T);
  }

  void check_disjoint(Range other) const {
    if (begin < other.end && other.begin < end) throw std::invalid_argument("overlapping observation buffers");
  }
};

template <class Read>
void check_frame(const sim::Environment& env, const sim::ReadFrame& frame, Read read) {
  const size_t worlds = env.grid.worlds, rows = worlds * env.agents, sites = worlds * env.grid.n;
  const auto& cells = frame.cells;
  read(cells.material, sites);
  read(cells.temp, sites);
  read(cells.charge, sites);
  read(cells.burn, sites);
  read(cells.age, sites);
  read(cells.light, sites);
  read(cells.odor, sites / 8);
  read(cells.sound, sites / 8);
  read(cells.dig_progress, sites);
  read(cells.moisture, sites);
  if (env.flow) {
    const size_t faces = sites - worlds * env.grid.nx * env.grid.nz;
    read(cells.pressure_pa, sites);
    read(cells.velocity_m_s, 3 * sites);
    read(cells.displacement, 3 * sites);
    read(cells.exchange_m_s, faces);
    read(cells.exchange_displacement, faces);
  } else if (cells.pressure_pa || cells.velocity_m_s || cells.displacement || cells.exchange_m_s ||
             cells.exchange_displacement) {
    throw std::invalid_argument("unexpected fluid buffers");
  }
  read(frame.keys, worlds);
  read(frame.tick, worlds);
  read(frame.step, worlds);
  const auto& bodies = frame.bodies;
  const size_t slots = rows * env.body.inventory_size;
  read(bodies.pos, 3 * rows);
  read(bodies.facing, rows);
  read(bodies.energy, rows);
  read(bodies.health, rows);
  read(bodies.body_temp, rows);
  read(bodies.grounded, rows);
  read(bodies.inv_mat, slots);
  read(bodies.inv_temp, slots);
  read(bodies.inv_age, slots);
  read(bodies.inv_burn, slots);
  read(bodies.inv_has, slots);
  read(bodies.inv_moisture, slots);
  read(bodies.alive, rows);
  read(bodies.signal, rows * env.body.signal_width());
  read(bodies.oxygen, rows);
}

void check_buffers(const sim::Environment& env, sim::ReadFrame frame, Observations output, int width) {
  const size_t rows = static_cast<size_t>(env.grid.worlds) * env.agents;
  if (output.spatial.size() != rows * kSpatialCells * kSpatialChannels || output.scalar.size() != rows * width ||
      output.aim_features.size() != rows * kSpatialChannels) {
    throw std::invalid_argument("wrong observation size");
  }
  if (!rows) return;
  const std::array writes{Range(output.spatial.data(), output.spatial.size()),
                          Range(output.scalar.data(), output.scalar.size()),
                          Range(output.aim_features.data(), output.aim_features.size())};
  writes[0].check_disjoint(writes[1]);
  writes[0].check_disjoint(writes[2]);
  writes[1].check_disjoint(writes[2]);
  // The compiler can reuse a read-only buffer for several identical inputs.
  const auto read = [&](const auto* data, size_t count) {
    const Range input(data, count);
    for (const auto& write : writes) write.check_disjoint(input);
  };
  check_frame(env, frame, read);
  const size_t material = env.chem.kinds, pair = material * material, reaction = pair * env.chem.slots;
  const size_t emit = material * env.chem.emits, scalar = 1, rgb = material * 3;
#define SIM_TABLE(type, name, shape) read(env.chem.name, shape);
#include "catalog/tables.inc"
#undef SIM_TABLE
#define SIM_BODY_TABLE(type, name, shape) read(env.tables.name, shape);
#include "catalog/body_tables.inc"
#undef SIM_BODY_TABLE
}

}  // namespace

int scalar_width(const sim::BodyConfig& body) {
  const int channels = body.signal_channels;
  if (channels < 0 || channels > kLimit - senses::kBaseScalars - 2) {
    throw std::invalid_argument("invalid signal width for observations");
  }
  return senses::kBaseScalars + (channels ? channels + 2 : 0);
}

senses::Projection senses::prepare(const sim::Environment& env, sim::ReadFrame frame, Perception perception,
                                   Observations output) {
  sim::state_bytes(env);
  const int width = scalar_width(env.body);
  if (env.agents > kLimit / kTiles || env.grid.worlds > kLimit / (env.agents * kTiles) || width > kLimit / env.agents) {
    throw std::invalid_argument("too many observation tiles or scalars");
  }
  if (perception.vision_range < 1 || perception.vision_range >= kLimit / 120) {
    throw std::invalid_argument("invalid vision range");
  }
  if (!std::isfinite(perception.hearing_radius) || perception.hearing_radius < 0.f) {
    throw std::invalid_argument("invalid hearing radius");
  }
  check_buffers(env, frame, output, width);
  return {env, frame, perception, width, output.spatial.data(), output.scalar.data(), output.aim_features.data()};
}

void observe(const sim::Environment& env, sim::ReadFrame frame, Perception perception, Observations output) {
  const auto projection = senses::prepare(env, frame, perception, output);
  const int count = env.agents * senses::kTiles;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (env.grid.worlds > 1 && env.grid.worlds * count >= 4096)
#endif
  for (int world = 0; world < env.grid.worlds; ++world) {
    for (int i = 0; i < count; ++i) projection.project(world, i);
  }
}

}  // namespace bruh

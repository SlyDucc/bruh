// Check bruh's native projection against saved readings and malformed inputs.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "observe.h"

namespace {

using sim::to_bf16;

constexpr size_t kAgents = 4;
constexpr int kSites = 16 * 12 * 16;
constexpr int kSpatial = bruh::kSpatialCells * bruh::kSpatialChannels;
constexpr int kScalar = 20;

template <typename T>
void fill(T* dst, std::initializer_list<std::type_identity_t<T>> values) {
  std::ranges::copy(values, dst);
}

struct Fixture {
  sim::Environment env;
  bruh::Perception perception{true, 2.5f, false, 24};
  std::vector<std::byte> storage;
  sim::Frame frame;
  sim::Cells cells;
  sim::Bodies bodies;
  std::vector<float> spatial, scalar, aim;
  uint8_t colors[9]{0, 0, 0, 255, 0, 0, 0, 255, 128};
  int8_t state[3]{3, 0, 2};
  float density[3]{1.2f, 5000.f, 0.6f}, transparency[3]{1.f, 0.25f, 0.25000003f};
  uint8_t empty[3]{1, 0, 0};

  explicit Fixture(int worlds = 1)
      : env{sim::make_grid(16, 12, 16, worlds), kAgents},
        spatial(worlds * kAgents * kSpatial),
        scalar(worlds * kAgents * kScalar),
        aim(worlds * kAgents * bruh::kSpatialChannels) {
    env.body.inventory_size = 3;
    env.body.signal_channels = 2;
    env.chem.kinds = 3;
    env.chem.air = 0;
    env.chem.state = state;
    env.chem.density = density;
    env.chem.transparency = transparency;
    env.chem.empty = empty;
    env.tables.color = colors;
    storage.resize(sim::state_bytes(env));
    frame = sim::bind_state(env, storage);
    // Put the replay in the final world to exercise every per-world offset.
    cells = frame.cells.world(env.grid, worlds - 1);
    bodies = frame.bodies.world(worlds - 1, kAgents, env.body);
    fill(bodies.pos, {7, 6, 7, 10, 6, 11, 6, 6, 1, 0, 0, 0});
    fill(bodies.facing, {0, 1, 2, 3});
    fill(bodies.energy, {75, 100, 55, 0});
    fill(bodies.health, {25, 100, 100, 0});
    fill(bodies.body_temp, {35, 20, 0, -2});
    fill(bodies.grounded, {1, 0, 0, 1});
    fill(bodies.alive, {1, 1, 1, 1});
    fill(bodies.inv_mat, {1, 0, 2});
    fill(bodies.inv_has, {1, 0, 1});
    fill(bodies.inv_temp, {to_bf16(20), to_bf16(20), to_bf16(70)});
    fill(bodies.signal, {1, 0, 0.75f, -0.75f, -0.5f, 0.875f, 0, 1});
    fill(bodies.oxygen, {0.625f, 1, 1, 1});
  }

  bruh::Observations output() { return {spatial, scalar, aim}; }
  void observe() { bruh::observe(env, frame.read(), perception, output()); }

  int offset(int x, int y, int z) const {
    const auto* pos = bodies.pos;
    return env.grid.index(pos[0] + x, pos[1] + y, pos[2] + z);
  }
};

bool gates() {
  Fixture f;
  const auto& spatial = f.spatial;
  const auto seen = [&](int tile) {
    f.observe();
    return spatial[10 * tile + 6] == 1.f;
  };
  f.cells.light[f.offset(1, 1, 0)] = to_bf16(1);
  f.cells.material[f.offset(1, 0, 0)] = f.cells.material[f.offset(0, 1, 0)] = 1;
  if (seen(25)) return false;
  f.cells.material[f.offset(1, 0, 0)] = 2;
  if (!seen(25)) return false;

  // At the vertex, opening one face and its opposite edge does not give a path.
  f.cells.light[f.offset(1, 1, 1)] = to_bf16(1);
  f.cells.material[f.offset(0, 0, 1)] = 1;
  f.cells.material[f.offset(1, 0, 1)] = f.cells.material[f.offset(1, 1, 0)] = 1;
  if (seen(26)) return false;
  f.cells.material[f.offset(1, 1, 0)] = 2;
  if (!seen(26)) return false;

  // A transparent interior cell exposes the light two cells ahead.
  std::fill_n(f.cells.material, kSites, 0);
  std::fill_n(f.cells.light, kSites, 0);
  f.cells.light[f.offset(2, 0, 0)] = to_bf16(1);
  f.cells.material[f.offset(1, 0, 0)] = 1;
  f.observe();
  if (spatial[400 + 6] != 0.f) return false;
  f.cells.material[f.offset(1, 0, 0)] = 2;
  f.cells.light[f.offset(2, 0, -1)] = f.cells.light[f.offset(2, 0, 1)] = to_bf16(1);
  f.observe();
  return spatial[390 + 6] == 1.f / 36.f && spatial[400 + 6] == 1.f / 9.f && spatial[410 + 6] == 1.f / 36.f;
}

bool touch_and_rays() {
  Fixture f;
  const auto& spatial = f.spatial;
  const int rear = f.offset(-1, 0, 0);
  f.cells.material[rear] = 1;
  f.cells.temp[rear] = to_bf16(70);
  f.bodies.pos[3] = 6;
  f.bodies.pos[5] = 7;
  std::fill_n(f.cells.odor, kSites / 8, to_bf16(0.25f));
  f.observe();
  if (spatial[40] != 0 || spatial[49] != 1 || sim::float_bits(spatial[45]) != 0x3eec9a9fU ||
      sim::float_bits(spatial[55]) != 0 || sim::float_bits(spatial[57]) != 0x3e7acbf5U) {
    return false;
  }

  // The central ray sees a body in an empty cell before the first material.
  f.perception.vision_rays = true;
  f.bodies.pos[3] = 10;
  f.cells.material[f.offset(5, 0, 0)] = 1;
  const float* hit = spatial.data() + 400;
  f.observe();
  if (hit[0] != 0 || hit[7] != 0.25f || hit[8] != 0 || hit[9] != 1) return false;
  f.bodies.alive[1] = 0;
  f.observe();
  if (hit[0] != 1 || hit[7] != 1.f / 6.f || hit[9] != 0) return false;
  f.perception.vision_range = 4;
  f.observe();
  return std::ranges::all_of(std::span(hit, 10), [](float x) { return x == 0; });
}

bool diagonal_rays() {
  Fixture f;
  f.perception.vision_rays = true;
  f.perception.vision_range = 1;
  f.cells.material[f.offset(1, 0, 0)] = 1;
  f.cells.material[f.offset(0, 0, 1)] = 2;
  // The 32-degree ray crosses the front face first, the 50-degree ray the right face.
  f.observe();
  const auto* center = f.spatial.data() + 400;
  if (center[30] != 1 || center[37] != 0.5f || center[41] != 1 || center[47] != 0.5f) return false;

  // The 8-degree ray crosses a body and then a material between distances 3 and 4.
  std::fill_n(f.cells.material, kSites, 0);
  fill(f.bodies.pos + 3, {11, 6, 7});
  f.cells.material[f.offset(4, 0, 1)] = 1;
  f.perception.vision_range = 3;
  f.observe();
  if (center[17] != 0) return false;
  f.perception.vision_range = 4;
  f.observe();
  return center[19] == 1 && center[17] == 0.2f;
}

bool scalar_and_dead() {
  Fixture f;
  const auto& scalar = f.scalar;
  f.observe();
  // The top occupied slot follows a gap. The only audible source is exactly two radii away.
  if (scalar[8] != 2.f / 3.f || scalar[10] != 1.f || scalar[15] != 0.625f ||
      sim::float_bits(scalar[16]) != 0x3e7acbf5U || sim::float_bits(scalar[17]) != 0xbe7acbf5U ||
      sim::float_bits(scalar[18]) != 0x3f19999aU || sim::float_bits(scalar[19]) != 0x3f4cccceU) {
    return false;
  }
  f.perception.allow_hear = false;
  f.observe();
  if (scalar[16] != 0 || scalar[17] != 0 || scalar[18] != 0 || scalar[19] != 0) return false;
  f.bodies.alive[0] = 0;
  std::ranges::fill(f.scalar, -1);
  std::ranges::fill(f.spatial, -1);
  std::ranges::fill(f.aim, -1);
  f.observe();
  const auto zero = [](float value) { return sim::float_bits(value) == 0; };
  return std::ranges::all_of(std::span(f.scalar).first(kScalar), zero) &&
         std::ranges::all_of(std::span(f.spatial).first(kSpatial), zero) &&
         std::ranges::all_of(std::span(f.aim).first(bruh::kSpatialChannels), zero);
}

template <class Fn>
bool rejected(Fn fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool dimensions() {
  Fixture f;
  const auto observe = [&] { f.observe(); };
  constexpr int kLimit = std::numeric_limits<int>::max();
  for (const int range : {-1, 0, kLimit / 120, kLimit}) {
    f.perception.vision_range = range;
    if (!rejected(observe)) return false;
  }
  f.perception.vision_range = 1;
  for (const float radius : {-1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    f.perception.hearing_radius = radius;
    if (!rejected(observe)) return false;
  }
  f.perception.hearing_radius = 0.f;
  f.observe();
  if (bruh::scalar_width(f.env.body) != kScalar) return false;
  for (const int channels : {-1, kLimit}) {
    f.env.body.signal_channels = channels;
    if (!rejected([&] { bruh::scalar_width(f.env.body); })) return false;
  }
  f.env.body.signal_channels = 0;
  f.scalar.resize(kAgents * 16);
  f.observe();
  if (bruh::scalar_width(f.env.body) != 16 || f.scalar[15] != 0.625f) return false;
  f.env.grid.worlds = 0;
  bruh::observe(f.env, {}, {}, {});
  f.env.agents = kLimit / 27 + 1;
  return rejected([&] { bruh::observe(f.env, {}, {}, {}); });
}

bool buffers() {
  Fixture f;
  auto input = f.frame.read();
  auto output = f.output();
  const auto observe = [&] { bruh::observe(f.env, input, f.perception, output); };
  for (auto* field : {&output.spatial, &output.scalar, &output.aim_features}) {
    *field = field->subspan(1);
    if (!rejected(observe)) return false;
    output = f.output();
  }
  output.aim_features = output.scalar.first(output.aim_features.size());
  if (!rejected(observe)) return false;
  output = f.output();
  input.bodies.energy = output.scalar.data() + 1;
  if (!rejected(observe)) return false;
  input.bodies.energy = nullptr;
  if (!rejected(observe)) return false;
  input.bodies.energy = std::bit_cast<const float*>(std::numeric_limits<uintptr_t>::max() - 3);
  if (!rejected(observe)) return false;
  input.bodies.energy = input.bodies.health;
  f.bodies.pos[0] = std::numeric_limits<int32_t>::max();
  observe();
  return std::ranges::all_of(std::span(f.spatial).first(kSpatial), [](float value) { return value == 0.f; });
}

// FNV-1a over spatial, scalar and aim readings in row-major order.
uint64_t replay(bool rays, int worlds, bool fused = false) {
  Fixture f(worlds);
  if (fused) f.env.chem.contract = true;
  for (int i = 0; i < kSites; ++i) {
    f.cells.material[i] = i % 13 == 0 ? 1 : (i % 7 == 0 ? 2 : 0);
    f.cells.moisture[i] = static_cast<uint8_t>(i);
    f.cells.temp[i] = to_bf16(i % 172 - 42);
    f.cells.light[i] = to_bf16((i % 9) / 8.f);
  }
  for (int i = 0; i < kSites / 8; ++i) {
    f.cells.odor[i] = to_bf16((i % 17) / 8.f);
    f.cells.sound[i] = to_bf16((i % 23) / 16.f);
  }
  f.perception.vision_rays = rays;
  f.observe();
  uint64_t hash = 14695981039346656037ULL;
  const auto add = [&](std::span<const float> field) {
    for (auto byte : std::as_bytes(field)) hash = (hash ^ static_cast<uint8_t>(byte)) * 1099511628211ULL;
  };
  add(std::span(f.spatial).last(kAgents * kSpatial));
  add(std::span(f.scalar).last(kAgents * kScalar));
  add(std::span(f.aim).last(kAgents * bruh::kSpatialChannels));
  return hash;
}

}  // namespace

int main() {
  if (!gates()) {
    std::cerr << "Line-of-sight gates failed\n";
    return 1;
  }
  if (!touch_and_rays() || !diagonal_rays()) {
    std::cerr << "Touch or ray readings failed\n";
    return 1;
  }
  if (!scalar_and_dead()) {
    std::cerr << "Inventory, hearing or dead body readings failed\n";
    return 1;
  }
  if (!dimensions() || !buffers()) {
    std::cerr << "Projection dimensions or buffer checks failed\n";
    return 1;
  }
  for (int worlds : {1, 2}) {
    // The reference used 256 precomputed float32 shades.
    if (replay(false, worlds) != 0xc827062cbbb2b3edULL || replay(true, worlds) != 0xf965077bdc8b4acdULL) {
      std::cerr << "Separate sensor replay failed for batch size " << worlds << '\n';
      return 1;
    }
    // CPU replay with fused wetness arithmetic.
    if (replay(false, worlds, true) != 0x191b0b686425a98bULL || replay(true, worlds, true) != 0x43d1436340fc001cULL) {
      std::cerr << "Fused sensor replay failed for batch size " << worlds << '\n';
      return 1;
    }
  }
}

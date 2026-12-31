// Connect host tensor storage and variable-length layout results to Sim's world generators.
#include "worlds/generation.h"

#include <cstring>

#include "adapter.h"

namespace {

using Emit = bool (*)(const char* name, const char* type, const void* data, size_t bytes);

void send(Emit emit, const char* name, const char* type, const void* data, size_t bytes) {
  if (!emit(name, type, data, bytes)) throw std::runtime_error("could not copy world layout");
}

void send_names(Emit emit, std::span<const std::string_view> names) {
  for (auto name : names) send(emit, "", "name", name.data(), name.size());
}

void send_positions(Emit emit, const char* name, const std::vector<sim::Position>& positions) {
  static_assert(sizeof(sim::Position) == 3 * sizeof(int32_t));
  send(emit, name, "positions", positions.data(), positions.size() * sizeof(sim::Position));
}

std::vector<sim::Position> copy_positions(const void* data, size_t rows) {
  if (rows && !data) throw std::invalid_argument("missing spawn positions");
  std::vector<sim::Position> spots(rows);
  if (rows) std::memcpy(spots.data(), data, rows * sizeof(sim::Position));
  return spots;
}

void send_layout(Emit emit, const sim::WorldLayout& layout) {
  send_positions(emit, "spawn", layout.spawn);
  for (const auto& [key, field] : layout.fields) {
    std::visit(
        [&]<class T>(const T& value) {
          if constexpr (std::is_same_v<T, int32_t>) {
            send(emit, key.c_str(), "scalar", &value, sizeof(value));
          } else if constexpr (std::is_same_v<T, sim::FloorMask>) {
            send(emit, key.c_str(), "mask", value.data(), value.size());
          } else if constexpr (std::is_same_v<T, std::vector<int32_t>>) {
            send(emit, key.c_str(), "integers", value.data(), value.size() * sizeof(int32_t));
          } else {
            send_positions(emit, key.c_str(), value);
          }
        },
        field);
  }
}

struct Regions {
  int side;
  const char* const* names;

  void apply(sim::WorldOptions& options, std::vector<std::string_view>& biomes) const {
    for (auto name = names; *name; ++name) biomes.emplace_back(*name);
    if (!biomes.empty()) options.region_biomes = biomes;
    options.region_side = side;
  }
};

struct Options {
  const char* preset;
  Regions regions;
  double density;
  int agents;
  const int *per_cue, *side, *food_side, *n_bricks;
  int breach_width, ledge_height;

  sim::WorldOptions unpack(const sim::Environment& env, std::vector<std::string_view>& biomes) const {
    sim::WorldOptions options;
    if (preset) options.preset = preset;
    regions.apply(options, biomes);
    options.extra_food_density = density;
    options.edible = {env.tables.edible, static_cast<size_t>(env.chem.kinds)};
    options.agents = agents;
    if (per_cue) options.per_cue = *per_cue;
    if (side) options.side = *side;
    if (food_side) options.food_side = *food_side;
    if (n_bricks) options.n_bricks = *n_bricks;
    options.breach_width = breach_width;
    options.ledge_height = ledge_height;
    return options;
  }
};

}  // namespace

extern "C" const char* bruh_biome_names(Emit emit) {
  return bruh::checked([&] { send_names(emit, sim::biome_names()); });
}

extern "C" const char* bruh_environment_names(Emit emit) {
  return bruh::checked([&] { send_names(emit, sim::environment_names()); });
}

extern "C" const char* bruh_world_presets(Emit emit) {
  return bruh::checked([&] { send_names(emit, sim::world_presets()); });
}

extern "C" const char* bruh_default_environment(Emit emit) {
  return bruh::checked([&] {
    const auto name = sim::WorldOptions{}.preset;
    send(emit, "", "name", name.data(), name.size());
  });
}

extern "C" int bruh_default_region_side() { return sim::WorldOptions{}.region_side; }

extern "C" const char* bruh_region_bounds(int size, int side, Emit emit) {
  return bruh::checked([&] {
    for (const auto& bounds : sim::region_bounds(size, side)) {
      send(emit, "", "bounds", bounds.data(), 2 * sizeof(int));
    }
  });
}

extern "C" const char* bruh_patchwork_plan(int x, int y, int z, uint64_t seed, Regions regions, Emit emit) {
  return bruh::checked([&] {
    sim::WorldOptions options;
    std::vector<std::string_view> biomes;
    regions.apply(options, biomes);
    for (const auto& region : sim::patchwork_plan(sim::make_grid(x, y, z), seed, options)) {
      const int64_t bounds[] = {region.x0, region.x1, region.z0, region.z1, region.seed};
      send(emit, region.biome.c_str(), "region", bounds, sizeof(bounds));
    }
  });
}

namespace {
const char* generate(const bruh::Settings* settings, bruh::Buffers buffers, uint64_t seed, const Options* args,
                     Emit emit, const float* saturation, const int* width) {
  return bruh::checked([&] {
    const auto env = settings->environment();
    auto cells = buffers.cells(env);
    const size_t n = env.grid.n;
    sim::WorldGenerator customize;
    if (const auto* data = buffers.take<uint8_t>(n, true)) {
      customize = [=](sim::WorldCanvas canvas, sim::WorldLayout&) { canvas.load_materials({data, n}); };
    }
    buffers.finish();
    std::vector<std::string_view> biomes;
    auto options = args->unpack(env, biomes);
    if (saturation) options.subsoil_saturation = *saturation;
    if (width) options.subsoil_width = *width;
    send_layout(emit, sim::generate_world(env.grid, cells, seed, options, env.chem, customize));
  });
}

}  // namespace

extern "C" const char* bruh_generate_world(const bruh::Settings* settings, bruh::Buffers buffers, uint64_t seed,
                                           const Options* args, Emit emit) {
  return generate(settings, buffers, seed, args, emit, nullptr, nullptr);
}

extern "C" const char* bruh_generate_world_with_subsoil(const bruh::Settings* settings, bruh::Buffers buffers,
                                                        uint64_t seed, const Options* args, float saturation,
                                                        const int* width, Emit emit) {
  return generate(settings, buffers, seed, args, emit, &saturation, width);
}

extern "C" const char* bruh_safe_spawn_spots(const bruh::Settings* settings, bruh::Buffers buffers, Emit emit) {
  return bruh::checked([&] {
    const auto env = settings->environment();
    const size_t n = env.grid.n;
    const auto* data = buffers.take<uint8_t>(n);
    buffers.finish();
    send_positions(emit, "spawn", sim::safe_spawn_spots(env.grid, {data, n}, env.chem));
  });
}

extern "C" const char* bruh_choose_spawns(const void* data, size_t rows, int count, bool cluster, uint64_t seed,
                                          Emit emit) {
  return bruh::checked(
      [&] { send_positions(emit, "spawn", sim::choose_spawns(copy_positions(data, rows), count, cluster, seed)); });
}

extern "C" const char* bruh_sample_spawns(const void* data, size_t rows, int count, uint64_t seed, Emit emit) {
  return bruh::checked(
      [&] { send_positions(emit, "spawn", sim::sample_spawns(copy_positions(data, rows), count, seed)); });
}

extern "C" const char* bruh_scatter_food(const bruh::Settings* settings, bruh::Buffers buffers, uint64_t seed,
                                         double density, const uint8_t* foods, size_t count) {
  return bruh::checked([&] {
    const auto env = settings->environment();
    const size_t n = env.grid.n;
    auto* data = buffers.take<uint8_t>(n);
    buffers.finish();
    sim::scatter_food(env.grid, {data, n}, env.chem, seed, density,
                      {env.tables.edible, static_cast<size_t>(env.chem.kinds)}, {foods, count});
  });
}

// Bind validated PyTorch buffers to the views in Sim's C++ headers.
#pragma once

#include <limits>
#include <stdexcept>

#include "agents/buffers.h"
#include "calls.h"
#include "observe.h"

namespace bruh {

struct Settings {
  int worlds, nx, ny, nz, agents, flow, rates;
  int colors, energy, toxicity;
  const double* options;
  const void* const* tables;
  int season_ticks;
  sim::ThermalConfig thermal{};

  sim::Environment environment() const {
    sim::Environment env{sim::make_grid(nx, ny, nz, worlds), agents};
    env.flow = flow;
    env.use_pass_rates = rates;
    env.season_ticks = season_ticks;
    if (options) {
      auto* item = options;
#define SIM_BODY_OPTION(type, name, value) env.body.name = static_cast<type>(*item++);
#include "agents/body_config.inc"
#undef SIM_BODY_OPTION
    }
    auto* table = tables;
    sim::agents::visit_catalog(env, [&]<class T>(const T*& field, size_t) { field = static_cast<const T*>(*table++); });
    sim::agents::check_environment(env);
    return env;
  }
};

struct Buffer {
  void* ptr;
  size_t bytes;
};

struct Buffers {
  const Buffer* fields;
  size_t remaining;

  template <class T>
  T* take(size_t count, bool optional = false) {
    if (remaining == 0) throw std::invalid_argument("missing tensors");
    const auto [ptr, bytes] = *fields++;
    --remaining;
    if (optional && !ptr && bytes == 0) return nullptr;
    if ((count && !ptr) || count > SIZE_MAX / sizeof(T) || bytes != count * sizeof(T) ||
        reinterpret_cast<uintptr_t>(ptr) % alignof(T)) {
      throw std::invalid_argument("invalid tensor storage");
    }
    return static_cast<T*>(ptr);
  }

  void finish() const {
    if (remaining) throw std::invalid_argument("unexpected extra tensors");
  }

  sim::Cells cells(const sim::Environment& env) {
    const auto& g = env.grid;
    const size_t n = static_cast<size_t>(g.n) * g.worlds;
    sim::Cells c{take<uint8_t>(n),  take<uint16_t>(n),     take<int8_t>(n),       take<uint8_t>(n), take<uint8_t>(n),
                 take<uint16_t>(n), take<uint16_t>(n / 8), take<uint16_t>(n / 8), take<uint8_t>(n), take<uint8_t>(n)};
    if (env.flow) {
      const size_t vertical = n - static_cast<size_t>(g.worlds) * g.nx * g.nz;
      c.pressure_pa = take<float>(n);
      c.velocity_m_s = take<float>(3 * n);
      c.displacement = take<float>(3 * n);
      c.exchange_m_s = take<float>(vertical);
      c.exchange_displacement = take<float>(vertical);
    }
    return c;
  }

  sim::Bodies bodies(const sim::Environment& env) {
    const size_t n = static_cast<size_t>(env.agents) * env.grid.worlds;
    const size_t slots = n * env.body.inventory_size;
    return {take<int32_t>(3 * n),
            take<int32_t>(n),
            take<float>(n),
            take<float>(n),
            take<float>(n),
            take<uint8_t>(n),
            take<uint8_t>(slots),
            take<uint16_t>(slots),
            take<uint8_t>(slots),
            take<uint8_t>(slots),
            take<uint8_t>(slots),
            take<uint8_t>(n),
            take<float>(n * env.body.signal_width()),
            take<float>(n),
            take<uint8_t>(slots)};
  }

  sim::Frame frame(const sim::Environment& env) {
    const auto w = env.grid.worlds;
    return {cells(env), bodies(env), take<sim::Key>(w), take<int32_t>(w), take<int32_t>(w)};
  }

  sim::Actions actions(const sim::Environment& env) {
    const size_t n = static_cast<size_t>(env.agents) * env.grid.worlds;
    const size_t m = n * sim::kMotionWidth, s = n * env.body.signal_width();
    return {{take<float>(m), m}, {take<uint8_t>(n), n}, {take<float>(s), s}};
  }
};

}  // namespace bruh

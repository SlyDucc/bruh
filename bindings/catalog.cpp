// Describe the linked Sim catalog so clients can read and override tables by name.
#include "agents/buffers.h"
#include "worlds/worlds.h"

namespace {

struct BodyOption {
  const char* name;
  double value;
};

struct Table {
  const char* name;
  const char* dtype;
  const void* data;
  int shape[3];
};

}  // namespace

extern "C" const char* material_name(int index) {
  const auto names = sim::material_names();
  return index >= 0 && static_cast<size_t>(index) < names.size() ? names[index].data() : nullptr;
}

extern "C" const Table* catalog() {
  sim::Environment env;
  const auto& chem = env.chem;
  const int n = static_cast<int>(sim::material_names().size());
  static const Table tables[] = {
#define material {n}
#define rgb {n, 3}
#define pair {n, n}
#define reaction {n, n, chem.slots}
#define emit {n, chem.emits}
#define scalar {0}
#define SIM_TABLE(type, name, shape) {#name, #type, chem.name, shape},
#include "catalog/tables.inc"
#undef SIM_TABLE
#define SIM_BODY_TABLE(type, name, shape) {#name, #type, env.tables.name, shape},
#include "catalog/body_tables.inc"
#undef SIM_BODY_TABLE
#undef scalar
#undef emit
#undef reaction
#undef pair
#undef rgb
#undef material
      {}};
  // Check the order before Settings::environment binds untyped device pointers to these fields.
  size_t i = 0;
  bool matches = true;
  sim::agents::visit_catalog(env, [&](const auto* data, size_t) {
    matches = matches && i < std::size(tables) - 1 && data == tables[i].data;
    ++i;
  });
  return matches && i == std::size(tables) - 1 ? tables : nullptr;
}

extern "C" const BodyOption* body_defaults() {
  constexpr sim::BodyConfig body{};
  static constexpr BodyOption options[] = {
#define SIM_BODY_OPTION(type, name, value) {#name, body.name},
#include "agents/body_config.inc"
#undef SIM_BODY_OPTION
      {}};
  return options;
}

extern "C" void pass_rates(int ticks, int* rates) {
  const auto schedule = sim::pass_rates_for_ticks(ticks);
  for (int i = 0; i < schedule.count; ++i) rates[i] = schedule.rates[i];
}

extern "C" const char* source_revision() {
#ifdef SIM_SOURCE_ID
  return SIM_SOURCE_ID;
#else
  return "unknown";
#endif
}

extern "C" bool supports_cuda() {
#ifdef SIM_CUDA
  return true;
#else
  return false;
#endif
}

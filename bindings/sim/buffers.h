#pragma once

#include <algorithm>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "simulation/simulation.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace binding {

// Buffer and arithmetic options in sim.native._Flag.
enum Flag : uint16_t {
  kDig = 1U << 0U,
  kMoisture = 1U << 1U,
  kFlow = 1U << 2U,
  kRates = 1U << 3U,
  kDirect = 1U << 4U,
  kProjection = 1U << 5U,
  kThreshold = 1U << 6U,
  kDiffusivity = 1U << 7U,
  kReserved = 1U << 8U,
  kSeparateRounding = 1U << 9U,
  kActiveBlocks = 1U << 10U,
  kX64Draws = 1U << 11U,
  kChanged = 1U << 12U,
  kReload = 1U << 13U,
  kPressureBatches = 1U << 14U,
};

using Dims = std::initializer_list<int64_t>;
using Options = ffi::Span<const int32_t>;

template <class T>
constexpr ffi::DataType dtype() {
  if constexpr (std::is_same_v<T, uint8_t>) return ffi::U8;
  if constexpr (std::is_same_v<T, int8_t>) return ffi::S8;
  if constexpr (std::is_same_v<T, uint16_t>) return ffi::BF16;
  if constexpr (std::is_same_v<T, int32_t>) return ffi::S32;
  if constexpr (std::is_same_v<T, sim::Key>) return ffi::U32;
  if constexpr (std::is_same_v<T, float>) return ffi::F32;
}

inline void check(ffi::AnyBuffer b, ffi::DataType type, Dims shape, const char* name) {
  const auto dims = b.dimensions();
  if (b.element_type() != type || !std::equal(dims.begin(), dims.end(), shape.begin(), shape.end())) {
    throw std::invalid_argument(std::string("invalid shape or type for ") + name);
  }
}

class Buffers {
 public:
  Buffers(ffi::RemainingArgs args, ffi::RemainingRets rets) : args_(args), rets_(rets) {}

  template <class T>
  const T* input(Dims shape, const char* name, ffi::DataType type = dtype<T>()) {
    auto arg = args_.get<ffi::AnyBuffer>(in_++);
    if (!arg) throw std::invalid_argument(std::string("missing input ") + name);
    check(*arg, type, shape, name);
    return static_cast<const T*>(arg->untyped_data());
  }

  template <class T>
  T* output(Dims shape, const char* name, ffi::DataType type = dtype<T>()) {
    auto ret = rets_.get<ffi::AnyBuffer>(out_++);
    if (!ret) throw std::invalid_argument(std::string("missing output ") + name);
    check(**ret, type, shape, name);
    return static_cast<T*>((*ret)->untyped_data());
  }

  template <class T>
  void field(T*& ptr, Dims shape, const char* name, bool alias = true,
             ffi::DataType type = dtype<std::remove_const_t<T>>()) {
    if constexpr (std::is_const_v<T>) {
      ptr = input<std::remove_const_t<T>>(shape, name, type);
    } else {
      ptr = output<T>(shape, name, type);
      if (alias && ptr != input<T>(shape, name, type)) {
        throw std::invalid_argument(std::string("missing input/output alias for ") + name);
      }
    }
  }

  void finish() const {
    if (out_ != rets_.size() || in_ != args_.size()) throw std::invalid_argument("invalid buffer count");
  }

  std::span<std::byte> scratch(size_t bytes) {
    auto ret = rets_.get<ffi::AnyBuffer>(out_++);
    if (!ret) throw std::invalid_argument("missing workspace");
    finish();
    check(**ret, ffi::U8, {static_cast<int64_t>(bytes)}, "workspace");
    return {static_cast<std::byte*>((*ret)->untyped_data()), bytes};
  }

 private:
  ffi::RemainingArgs args_;
  ffi::RemainingRets rets_;
  size_t in_ = 0, out_ = 0;
};

template <bool ReadOnly>
void cells(Buffers& buffers, sim::CellFields<ReadOnly>& c, sim::Grid g, unsigned flags, sim::Operation op, bool alias) {
  const Dims full{g.worlds, g.nx, g.ny, g.nz}, coarse{g.worlds, g.nx / 2, g.ny / 2, g.nz / 2};
  if (flags & kProjection) {
    buffers.field(c.pressure_pa, full, "pressure_pa", alias);
    return;
  }
  buffers.field(c.material, full, "material", alias);
  if ((flags & kDirect) && op == sim::Operation::Light) {
    buffers.field(c.light, full, "light", alias);
    return;
  }
  buffers.field(c.temp, full, "temp", alias);
  buffers.field(c.charge, full, "charge", alias);
  buffers.field(c.burn, full, "burn", alias);
  buffers.field(c.age, full, "age", alias);
  buffers.field(c.light, full, "light", alias);
  buffers.field(c.odor, coarse, "odor", alias);
  buffers.field(c.sound, coarse, "sound", alias);
  if (flags & kDig) buffers.field(c.dig_progress, full, "dig_progress", alias);
  if (flags & kMoisture) buffers.field(c.moisture, full, "moisture", alias);
  if (flags & kFlow) {
    const Dims faces{g.worlds, 3, g.nx, g.ny, g.nz}, vertical{g.worlds, g.nx, g.ny - 1, g.nz};
    buffers.field(c.pressure_pa, full, "pressure_pa", alias);
    if (op != sim::Operation::Column && op != sim::Operation::InitColumn) {
      buffers.field(c.velocity_m_s, faces, "velocity_m_s", alias);
      buffers.field(c.displacement, faces, "displacement", alias);
    }
    buffers.field(c.exchange_m_s, vertical, "exchange_m_s", alias);
    buffers.field(c.exchange_displacement, vertical, "exchange_displacement", alias);
  }
}

inline sim::Chemistry tables(Buffers& buffers, int kinds, int air, int slots, int emits) {
  sim::Chemistry chem{};
  chem.kinds = kinds;
  chem.air = air;
  chem.slots = slots;
  chem.emits = emits;
  const Dims shape_material{kinds}, shape_pair{kinds, kinds}, shape_reaction{kinds, kinds, slots},
      shape_emit{kinds, emits}, shape_scalar{};
#define SIM_TABLE(type, name, shape) \
  chem.name = buffers.input<type>(shape_##shape, #name, std::is_same_v<type, uint8_t> ? ffi::PRED : dtype<type>());
#include "catalog/tables.inc"
#undef SIM_TABLE
  return chem;
}

}  // namespace binding

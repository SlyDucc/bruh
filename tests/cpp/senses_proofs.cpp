// Prove ownership and bounds of the spatial and scalar outputs.
#include <z3++.h>

#include <iostream>
#include <stdexcept>
#include <string>

#include "senses/projection.h"

namespace {

void prove(const char* name, const z3::expr& domain, const z3::expr& claim) {
  z3::solver solver(domain.ctx());
  solver.set("timeout", 15000U);
  solver.add(domain);
  if (solver.check() != z3::sat) throw std::runtime_error(std::string(name) + " has no confirmed inputs");
  solver.add(!claim);
  const auto result = solver.check();
  if (result == z3::sat) std::cerr << solver.get_model() << '\n';
  if (result == z3::unknown) std::cerr << solver.reason_unknown() << '\n';
  if (result != z3::unsat) throw std::runtime_error(std::string(name) + " failed");
  std::cout << name << " proved\n";
}

void observe(z3::context& ctx) {
  constexpr int kTiles = bruh::senses::kTiles;
  constexpr int kChannels = bruh::kSpatialChannels;
  static_assert(2 * kTiles == bruh::kSpatialCells);
  const auto tile = ctx.int_const("tile"), channel = ctx.int_const("channel");
  const auto valid = tile >= 0 && tile < kTiles && channel >= 0 && channel < kChannels;
  const auto near = tile * kChannels + channel;
  const auto far = (tile + kTiles) * kChannels + channel;
  prove("near, far and aim channel indices", valid,
        near >= 0 && near < kTiles * kChannels && far >= kTiles * kChannels && far < bruh::kSpatialCells * kChannels &&
            channel >= 0 && channel < kChannels);

  const auto offset = ctx.int_const("offset");
  const auto owner = (offset / kChannels) % kTiles;
  const auto half = (offset / kChannels) / kTiles;
  prove("spatial coverage", offset >= 0 && offset < bruh::kSpatialCells * kChannels,
        owner >= 0 && owner < kTiles && half >= 0 && half < 2 &&
            offset == (owner + half * kTiles) * kChannels + offset % kChannels);
  prove("unique spatial writer", valid && (offset == near || offset == far),
        tile == owner && offset % kChannels == channel);
  const auto k = ctx.int_const("signal_channels");
  const auto width = z3::ite(k == 0, ctx.int_val(bruh::senses::kBaseScalars), bruh::senses::kBaseScalars + k + 2);
  prove("last scalar index", k >= 0, width - 1 == z3::ite(k == 0, ctx.int_val(15), bruh::senses::kBaseScalars + k + 1));
}

}  // namespace

int main() {
  try {
    z3::context ctx;
    observe(ctx);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

// Prove ownership and bounds of the spatial, scalar and camera outputs.
#include <z3++.h>

#include <iostream>
#include <stdexcept>
#include <string>

#include "senses/camera_grid.h"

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

void camera(z3::context& ctx) {
  using namespace bruh::camera;
  const auto sector = ctx.int_const("sector"), ray = ctx.int_const("ray");
  const auto index = ray / kWidth * kSide + sector * kWidth + ray % kWidth;
  prove("unique pixel writer", sector >= 0 && sector < kSectors && ray >= 0 && ray < kRays,
        index >= 0 && index < kSide * kSide && index % kSide / kWidth == sector &&
            index / kSide * kWidth + index % kWidth == ray);
  const auto tile = ctx.int_const("camera_tile"), i = ctx.int_const("sample");
  const auto valid = tile >= 0 && tile < kGrid * kGrid && i >= 0 && i < kTile * kTile;
  const auto x = tile % kGrid * kSpan + i % kTile, y = tile / kGrid * kSpan + i / kTile;
  prove("tile and edge samples", valid,
        x >= 0 && x < kSide && y >= 0 && y < kSide && z3::implies(i % kTile < kSpan, x + 1 < kSide) &&
            z3::implies(i / kTile < kSpan, y + 1 < kSide));
  const auto feature = kFeatures + 4 * tile + i % 4;
  prove("grid follows filter peaks", valid,
        feature >= kFeatures && feature < kFeatures + kGridFeatures && (feature - kFeatures) / 4 == tile);
}

}  // namespace

int main() {
  try {
    z3::context ctx;
    observe(ctx);
    camera(ctx);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

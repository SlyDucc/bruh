// Encode what an agent consumed for the retinal learning trace before physics
// changes the scene.
#pragma once

#include "agents/lifecycle.h"
#include "projection.h"

namespace bruh::senses {

struct BiteTrace {
  float* samples{};
  bool world_colors{};

  SIM_HD void record(const sim::Environment& env, sim::ReadFrame input, sim::Bodies output, int w, int agent,
                     const float* motion, int eaten, sim::agents::continuous::Buffers poses) const {
    namespace actions = sim::agents::action_detail;
    const size_t row = static_cast<size_t>(w) * env.agents + agent;
    const size_t offset = world_colors ? static_cast<size_t>(w) * env.chem.kinds * 3 : 0;
    const auto before = sim::agents::world(env, input, w);
    const ReadScene scene{env, before.cells, before.bodies, {}, offset};
    auto* out = samples + row * kSpatialChannels;
    Reading sample;

    // A held item has no cell at the bite site. Match the inventory reading in
    // sense_scalars.
    const size_t first = row * env.body.inventory_size;
    for (int j = 0; j < env.body.inventory_size; ++j) {
      const size_t slot = first + j;
      if (input.bodies.inv_has[slot] && !output.inv_has[slot]) {
        material_features(scene, eaten, 0, input.bodies.inv_burn[slot], sample.values);
        sample.values[5] = temperature(input.bodies.inv_temp[slot]);
        return sample.write(out);
      }
    }

    const auto body = output.world(w, env.agents, env.body);
    const actions::Command cmd{motion + row * sim::kMotionWidth, sim::Interaction::Eat, nullptr};
    const auto delta = poses.after ? sim::agents::continuous::aim(poses.after + row * sim::kPoseWidth,
                                                                  body.facing[agent], poses.legacy_cells)
                                   : actions::aim(cmd, body.facing[agent]);
    const auto target = (actions::position(body, agent) + delta).clipped(env.grid);
    const int site = target.index(env.grid);
    // An earlier actor can replace this voxel. Sim's consumption marker
    // identifies the item in either case.
    const bool same = scene.cells.material[site] == eaten;
    const auto wet = same && scene.cells.moisture ? scene.cells.moisture[site] : 0;
    material_features(scene, eaten, wet, same && scene.cells.burn[site], sample.values);
    if (same) sample.values[5] = temperature(scene.cells.temp[site]);
    sample.values[6] = sim::from_bf16(scene.cells.light[site]);
    Counts counts;
    read_ambient(scene, {target.x, target.y, target.z}, counts, sample);
    sample.write(out);
  }
};

}  // namespace bruh::senses

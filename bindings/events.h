// Attribute construction changes to the actor that actually completed each
// edit.
#pragma once

#include "agents/lifecycle.h"

namespace bruh {

namespace analog = sim::agents::continuous;
namespace actions = sim::agents::action_detail;

struct Events {
  uint8_t *dig{}, *place{};
  int32_t *x{}, *y{}, *z{};
  uint8_t *before{}, *after{};

  SIM_HD void record(size_t row, actions::Point target, sim::Interaction command, uint8_t original, uint8_t current,
                     bool lost_item) const {
    x[row] = target.x;
    y[row] = target.y;
    z[row] = target.z;
    before[row] = original;
    after[row] = current;
    dig[row] = command == sim::Interaction::Dig && original != current;
    place[row] = command == sim::Interaction::Place && lost_item;
  }
};

SIM_HD inline bool item_used(sim::ReadBodies input, sim::Bodies output, int agent, int slots) {
  const size_t first = static_cast<size_t>(agent) * slots;
  for (int j = 0; j < slots; ++j)
    if (input.inv_has[first + j] && !output.inv_has[first + j]) return true;
  return false;
}

SIM_HD inline void single_event(const sim::Environment& env, sim::ReadFrame input, sim::Frame output, int w,
                                const float* motion, const uint8_t* codes, Events events, analog::Buffers poses) {
  const auto& cfg = env.body;
  const auto before = sim::agents::world(env, input, w);
  const auto after = sim::agents::world(env, output, w);
  const actions::Command command{motion + static_cast<size_t>(w) * sim::kMotionWidth, actions::interaction(codes[w]),
                                 nullptr};
  const auto aim = poses.after ? analog::aim(poses.after + static_cast<size_t>(w) * sim::kPoseWidth,
                                             after.bodies.facing[0], poses.legacy_cells)
                               : actions::aim(command, after.bodies.facing[0]);
  const auto target = (actions::position(after.bodies, 0) + aim).clipped(env.grid);
  const int site = target.index(env.grid);
  events.record(w, target, command.interaction, before.cells.material[site], after.cells.material[site],
                item_used(before.bodies, after.bodies, 0, cfg.inventory_size));
}

struct Trace {
  Events events;
  const float* motion;
  const uint8_t* codes;
  const float* signals;
  sim::agents::AgentScratch* scratch;
  analog::Buffers poses{};

  SIM_HD void resolve(const sim::agents::Scene& scene, sim::ReadBodies before, size_t base, int agent,
                      uint8_t air) const {
    const size_t row = base + agent;
    const auto& b = scene.bodies;
    const actions::Command action{motion + row * sim::kMotionWidth, actions::interaction(codes[row]),
                                  signals + row * scene.cfg.signal_width()};
    if (poses.before) {
      const analog::Effort work{poses.before + row * sim::kPoseWidth, poses.after + row * sim::kPoseWidth,
                                poses.effort[row], poses.world(base)};
      const auto plan = analog::prepare(scene, agent, action, work.prev, work.pose, work.world);
      const auto target = (plan.end + plan.delta).clipped(scene.grid);
      const int site = target.index(scene.grid);
      const uint8_t original = scene.cells.material[site];
      analog::execute(scene, agent, action, air, plan, work);
      events.record(row, target, action.interaction, original, scene.cells.material[site],
                    item_used(before, b, agent, scene.cfg.inventory_size));
      return;
    }
    const int facing = (static_cast<unsigned>(b.facing[agent]) + actions::step(action[sim::kTurn])) & 3U;
    const auto start = actions::position(b, agent);
    const auto end = b.alive[agent] ? actions::destination(scene, agent, start, action, facing) : start;
    const auto target = (end + actions::aim(action, facing)).clipped(scene.grid);
    const int site = target.index(scene.grid);
    const uint8_t original = scene.cells.material[site];
    actions::resolve(scene, agent, action, air);
    events.record(row, target, action.interaction, original, scene.cells.material[site],
                  item_used(before, b, agent, scene.cfg.inventory_size));
  }
};

// A later actor can overwrite the same site. Replay only a requested
// multi-agent trace in the output allocation before Sim reuses it for step. See
// test_bodies_actions_race.py.
template <class Exec>
void trace_events(const Exec& exec, const sim::Environment& env, sim::ReadFrame input, sim::Frame output, Trace trace) {
  sim::agents::copy_cells(exec, env.grid, input.cells, output.cells);
  exec.each("construction events", env.grid.worlds, 1, [=] SIM_DEVICE(int w, int) {
    const auto s = sim::agents::world(env, output, w);
    const auto before = input.bodies.world(w, env.agents, env.body);
    const size_t base = static_cast<size_t>(w) * env.agents;
    auto* order = trace.scratch + base;
    trace.poses.begin(base, env.agents);
    actions::draw_order(order, env.agents, sim::split(input.keys[w], 1));
    for (int i = 0; i < env.agents; ++i) sim::agents::copy_body(before, s.bodies, env.body, i);
    for (int i = 0; i < env.agents; ++i) trace.resolve(s, before, base, order[i].order, env.chem.air);
  });
}

}  // namespace bruh

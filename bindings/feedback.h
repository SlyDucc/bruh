// Collect learning signals and query Sim body effects at sandbox and scenario
// edit boundaries.
#pragma once

#include "adapter.h"
#include "events.h"
#include "senses/bite.h"

namespace bruh {

struct Feedback {
  sim::Environment env;
  sim::ReadFrame input;
  sim::Frame output, snapshot;
  const float* motion;
  const uint8_t* interaction;
  float *cost, *food;
  bool world_energy, world_toxicity;
  Events events;
  sim::Key* physics_keys;
  senses::BiteTrace bite{};
  analog::Buffers poses{};
  float* saved_pose{};

  SIM_HD void finish_agent(int w, int agent) const {
    const size_t i = static_cast<size_t>(w) * env.agents + agent;
    const auto& b = output.bodies;
    const int eaten = -static_cast<int>(b.health[i]) - 1;
    if (bite.samples && eaten >= 0) bite.record(env, input, b, w, agent, motion, eaten, poses);
    const auto base = static_cast<size_t>(w) * env.chem.kinds;
    const float gain = eaten < 0 ? 0.f : env.tables.energy[(world_energy ? base : 0) + eaten];
    const float poison = eaten < 0 ? 0.f : env.tables.toxicity[(world_toxicity ? base : 0) + eaten];
    cost[i] = -b.energy[i];
    food[i] = poison <= 0.f && gain > 0.f ? gain : 0.f;
    b.energy[i] = (input.bodies.energy[i] + gain) - cost[i];
    b.health[i] = input.bodies.health[i] + (eaten < 0 ? 0.f : -poison);
    if (events.dig && env.agents == 1) single_event(env, input, output, w, motion, interaction, events, poses);
    if (snapshot.bodies.pos) {
      if (saved_pose) {
        const size_t start = i * sim::kPoseWidth;
        for (size_t j = start; j < start + sim::kPoseWidth; ++j) saved_pose[j] = poses.after[j];
      }
      const auto src = b.world(w, env.agents, env.body);
      const auto dst = snapshot.bodies.world(w, env.agents, env.body);
      sim::agents::copy_body(src.read(), dst, env.body, agent);
    }
  }
};

template <class Backend>
struct Observe : Backend {
  Feedback feedback;

  void finish(const sim::Key* keys) const {
    const Feedback f = feedback;
    const auto grid = f.env.grid;
    if (f.snapshot.cells.material) sim::agents::copy_cells(*this, grid, f.output.cells.read(), f.snapshot.cells);
    this->each("measure actions", grid.worlds, f.env.agents, [=] SIM_DEVICE(int w, int agent) {
      if (f.physics_keys && agent == 0) f.physics_keys[w] = keys[w];
      f.finish_agent(w, agent);
    });
  }

  void run(const sim::Batch& batch, const sim::Schedule& schedule, std::span<std::byte> workspace) const {
    finish(batch.keys);
    Backend::run(batch, schedule, workspace);
  }
};

template <class Backend>
void training_step(const Backend& backend, const Settings& settings, Buffers buffers, const int* options) {
  auto env = settings.environment();
  const int ticks = options[0];
  const bool actions_only = options[1], snapshot = options[2], events = options[3] & 1;
  const bool legacy_cells = options[3] & 2;
  const size_t worlds = env.grid.worlds, rows = worlds * env.agents;
  auto input = buffers.frame(env).read();
  const auto actions = buffers.actions(env);
  const auto output = buffers.frame(env);
  sim::StepOptions clock{{buffers.take<int32_t>(worlds), worlds}};
  const auto bytes = sim::environment_bytes(env);
  const std::span workspace{buffers.take<std::byte>(bytes), bytes};
  auto* cost = buffers.take<float>(rows);
  auto* food = buffers.take<float>(rows);
  Feedback f{env,
             input,
             output,
             {},
             actions.motion.data(),
             actions.interaction.data(),
             cost,
             food,
             settings.energy != 0,
             settings.toxicity != 0,
             {},
             nullptr};

  // Sim adds the meal's energy, subtracts costs and subtracts toxicity before
  // testing either reserve. Zero baselines expose exact costs and a one-based
  // food ID even at full energy. Compare the restored frame against public step
  // in tests/python/matter/test_native.py.
  input.bodies.energy = cost;
  input.bodies.health = food;
  env.tables.energy = buffers.take<float>(env.chem.kinds);
  env.tables.toxicity = buffers.take<float>(env.chem.kinds);
  if (actions_only) f.physics_keys = buffers.take<sim::Key>(worlds);
  if (snapshot) {
    f.snapshot.cells = buffers.cells(env);
    f.snapshot.bodies = buffers.bodies(env);
  }
  if (events) {
    f.events = {buffers.take<uint8_t>(rows), buffers.take<uint8_t>(rows), buffers.take<int32_t>(rows),
                buffers.take<int32_t>(rows), buffers.take<int32_t>(rows), buffers.take<uint8_t>(rows),
                buffers.take<uint8_t>(rows)};
  }
  if (options[3] & 4) {
    const size_t count = rows * sim::kHeatWidth;
    clock.heat = {{buffers.take<float>(worlds), worlds},
                  {buffers.take<int32_t>(worlds), worlds},
                  {buffers.take<float>(count), count},
                  settings.thermal};
    if (options[3] & 8) {
      clock.heat.effort = {buffers.take<float>(rows), rows};
      clock.heat.active_cost = {buffers.take<float>(rows), rows};
    }
    if (options[3] & 16) clock.heat.solar = {buffers.take<float>(worlds), worlds};
    if (options[3] & 32) clock.heat.solar_gain = {buffers.take<float>(rows), rows};
  }
  // The optional bite trace alone adds one buffer. Continuous commands supply a
  // complete pose pair and effort.
  if (buffers.remaining > 1) {
    const size_t count = rows * sim::kPoseWidth;
    f.poses = {buffers.take<float>(count), buffers.take<float>(count), buffers.take<float>(rows), legacy_cells};
    clock.continuous = {{f.poses.before, count}, {f.poses.after, count}, {f.poses.effort, rows}, legacy_cells};
    if (snapshot) f.saved_pose = buffers.take<float>(count);
  }
  if (buffers.remaining) f.bite = {buffers.take<float>(rows * kSpatialChannels), settings.colors != 0};
  buffers.finish();
  const Observe<Backend> exec{backend, f};
  if (events && env.agents > 1) {
    const auto ws = sim::agents::check_step(env, f.input, actions, output, ticks, workspace, clock);
    trace_events(backend, f.env, f.input, output,
                 {f.events, f.motion, f.interaction, actions.signal.data(), ws.scratch, f.poses});
  }
  if (actions_only) {
    const auto ws = sim::agents::check_step(env, input, actions, output, ticks, workspace, clock);
    sim::agents::act(exec, env, input, actions, output, ticks, ws, f.poses);
    exec.finish(ws.physics_keys);
    return;
  }
  sim::agents::step_batch(exec, env, input, actions, output, ticks, workspace, clock);
}

template <class Backend>
void settle(const Backend& backend, const Settings& settings, Buffers buffers) {
  const auto env = settings.environment();
  sim::Frame frame{buffers.cells(env), buffers.bodies(env)};
  const auto bytes = sim::environment_bytes(env);
  auto* scratch = reinterpret_cast<sim::agents::AgentScratch*>(buffers.take<std::byte>(bytes));
  auto* poses = buffers.remaining
                    ? buffers.take<float>(static_cast<size_t>(env.grid.worlds) * env.agents * sim::kPoseWidth)
                    : nullptr;
  buffers.finish();
  if (poses) sim::agents::update_poses(backend, env, frame, scratch, poses, false);
  backend.each("settle bodies", env.grid.worlds, 1, [=] SIM_DEVICE(int w, int) {
    sim::agents::settle(sim::agents::world(env, frame, w), scratch + static_cast<size_t>(w) * env.agents,
                        poses != nullptr);
  });
}

template <class Backend>
void grounding(const Backend& backend, const Settings& settings, Buffers buffers) {
  const auto env = settings.environment();
  const size_t worlds = env.grid.worlds, rows = worlds * env.agents;
  if (rows > std::numeric_limits<int>::max()) throw std::invalid_argument("too many bodies");
  auto* material = buffers.take<uint8_t>(worlds * env.grid.n);
  auto* pos = buffers.take<int32_t>(3 * rows);
  auto* alive = buffers.take<uint8_t>(rows);
  auto* grounded = buffers.take<uint8_t>(rows);
  const auto* poses = buffers.remaining ? buffers.take<float>(rows * sim::kPoseWidth) : nullptr;
  buffers.finish();
  backend.each("grounded bodies", env.grid.worlds, env.agents, [=] SIM_DEVICE(int w, int agent) {
    const size_t base = static_cast<size_t>(w) * env.agents;
    sim::agents::Scene scene{};
    scene.grid = env.grid;
    scene.chem = env.chem;
    scene.agents = env.agents;
    scene.cells.material = material + static_cast<size_t>(w) * env.grid.n;
    scene.bodies.pos = pos + 3 * base;
    scene.bodies.alive = alive + base;
    const auto* p = scene.bodies.pos + 3 * static_cast<size_t>(agent);
    const actions::Point point{p[0], p[1], p[2]};
    grounded[base + agent] = point == point.clipped(env.grid) &&
                             (poses ? sim::agents::capsule::grounded(scene, poses + base * sim::kPoseWidth, agent)
                                    : sim::agents::grounded(scene.read(), agent));
  });
}

template <class Backend>
void feedback(const Backend& backend, const Settings& settings, Buffers buffers, const int* options) {
  if (options[0] == -2) return grounding(backend, settings, buffers);
  if (options[0] < 0) return settle(backend, settings, buffers);
  training_step(backend, settings, buffers, options);
}

}  // namespace bruh

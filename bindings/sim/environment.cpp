#include "agents/environment.h"

#include <bit>
#include <string_view>

#include "buffers.h"

#ifdef SIM_CUDA
#include "agents/environment.cuh"
#endif

extern "C" const char* sim_body_tables() {
#define SIM_BODY_TABLE(type, name, shape) #name " "
  return
#include "catalog/body_tables.inc"
      ;
#undef SIM_BODY_TABLE
}

extern "C" const char* sim_body_options() {
#define SIM_BODY_OPTION(type, name, value) #type ":" #name " "
  return
#include "agents/body_config.inc"
      ;
#undef SIM_BODY_OPTION
}

extern "C" size_t sim_agent_workspace(int x, int y, int z, int worlds, int kinds, int agents, int flow, int reset) {
  try {
    sim::Environment env{sim::make_grid(x, y, z, worlds), agents};
    env.flow = flow != 0;
    env.chem.kinds = kinds;
    return reset ? sim::reset_bytes(env) : sim::environment_bytes(env);
  } catch (const std::invalid_argument&) {
    return 0;
  }
}

namespace {

using binding::Buffers;
using binding::Dims;
using binding::Options;

enum class Call : uint8_t { Reset, Step, Observe };

enum Mode : unsigned { kCustom = 1, kSpawn = 2, kEvents = 4, kSnapshot = 8, kPersistent = 16 };

template <class T>
T decode(int32_t word) {
  if constexpr (std::is_same_v<T, float>) return std::bit_cast<float>(word);
  return static_cast<T>(word);
}

sim::Environment environment(Options opts) {
  constexpr size_t kFixed = 15;
  if (opts.size() < kFixed) throw std::invalid_argument("missing environment options");
  sim::Environment env{sim::make_grid(opts[0], opts[1], opts[2], opts[3]), opts[9]};
  env.chem.kinds = opts[4];
  env.chem.air = opts[5];
  env.chem.slots = opts[6];
  env.chem.emits = opts[7];
  env.flow = (opts[8] & binding::kFlow) != 0;
  env.shell = opts[10];
  env.use_pass_rates = opts[11] != 0;
  size_t i = kFixed;
#define SIM_BODY_OPTION(type, name, value)                             \
  if (i >= opts.size()) throw std::invalid_argument("missing " #name); \
  env.body.name = decode<type>(opts[i++]);
#include "agents/body_config.inc"
#undef SIM_BODY_OPTION
  if (i != opts.size()) throw std::invalid_argument("unexpected body options");
  sim::state_bytes(env);
  return env;
}

void catalog(Buffers& b, sim::Environment& env, unsigned flags) {
  const int kinds = env.chem.kinds;
  env.chem = binding::tables(b, kinds, env.chem.air, env.chem.slots, env.chem.emits);
  env.chem.contract = !(flags & binding::kSeparateRounding);
  env.chem.x64_draws = (flags & binding::kX64Draws) != 0;
  const Dims shape_material{kinds}, shape_rgb{kinds, 3};
  constexpr auto is_bool = [](std::string_view name) {
    return name == "edible" || name == "submerges" || name == "carryable";
  };
#define SIM_BODY_TABLE(type, name, shape) \
  env.tables.name = b.input<type>(shape_##shape, #name, is_bool(#name) ? ffi::PRED : binding::dtype<type>());
#include "catalog/body_tables.inc"
#undef SIM_BODY_TABLE
}

template <bool ReadOnly>
void bodies(Buffers& b, sim::BodyFields<ReadOnly>& body, const sim::Environment& env) {
  const int w = env.grid.worlds, a = env.agents;
  const Dims agents{w, a}, slots{w, a, env.body.inventory_size};
  b.field(body.pos, {w, a, 3}, "pos", false);
  b.field(body.facing, agents, "facing", false);
  b.field(body.energy, agents, "energy", false);
  b.field(body.health, agents, "health", false);
  b.field(body.body_temp, agents, "body_temp", false);
  b.field(body.grounded, agents, "grounded", false, ffi::PRED);
  b.field(body.inv_mat, slots, "inv_mat", false);
  b.field(body.inv_temp, slots, "inv_temp", false);
  b.field(body.inv_age, slots, "inv_age", false);
  b.field(body.inv_burn, slots, "inv_burn", false);
  b.field(body.inv_has, slots, "inv_has", false, ffi::PRED);
  b.field(body.alive, agents, "alive", false, ffi::PRED);
  b.field(body.signal, {w, a, env.body.signal_width()}, "signal", false);
  b.field(body.oxygen, agents, "oxygen", false);
  b.field(body.inv_moisture, slots, "inv_moisture", false);
}

template <bool ReadOnly>
void frame(Buffers& b, sim::FrameFields<ReadOnly>& f, const sim::Environment& env, unsigned mode = 0) {
  const int w = env.grid.worlds;
  const unsigned flags = binding::kDig | binding::kMoisture | (env.flow ? binding::kFlow : 0U);
  binding::cells(b, f.cells, env.grid, flags, sim::Operation::Move, (mode & kCustom) != 0);
  bodies(b, f.bodies, env);
  b.field(f.keys, {w, 2}, "key", false);
  b.field(f.tick, {w}, "tick", (mode & kPersistent) != 0);
  b.field(f.step, {w}, "step", false);
}

struct Target {
#ifdef SIM_CUDA
  cudaStream_t stream{};
  bool gpu{};
#endif

  void reset(const sim::Environment& env, sim::AgentState state, const sim::Reset& opts,
             std::span<std::byte> scratch) const {
#ifdef SIM_CUDA
    if (gpu) return sim::reset_cuda(env, state, opts, scratch, stream);
#endif
    sim::reset(env, state, opts, scratch);
  }

  void observe(const sim::Environment& env, sim::ReadState state, sim::Observations obs) const {
#ifdef SIM_CUDA
    if (gpu) return sim::observe_cuda(env, state, obs, stream);
#endif
    sim::observe(env, state, obs);
  }

  void step(const sim::Environment& env, sim::ReadFrame in, std::span<const float> actions, sim::AgentState out,
            std::span<uint8_t> done, int ticks, std::span<std::byte> scratch, const sim::StepOptions& opts) const {
#ifdef SIM_CUDA
    if (gpu) return sim::step_cuda(env, in, actions, out.frame, out.reward, done, ticks, scratch, stream, opts);
#endif
    sim::step(env, in, actions, out.frame, out.reward, done, ticks, scratch, opts);
  }
};

void reset(Target target, Buffers& b, sim::Environment& env, Options opts) {
  const unsigned mode = opts[14];
  const int w = env.grid.worlds, a = env.agents;
  const size_t count = static_cast<size_t>(w) * a;
  sim::AgentState out{};
  frame(b, out.frame, env, mode);
  out.reward = {b.output<float>({w, a}, "reward"), count};
  sim::Reset options{};
  if (mode & kCustom) options.mode = sim::ResetMode::UseCells;
  if (mode & kPersistent) options.mode = sim::ResetMode::BodiesOnly;
  options.seeds = {b.input<sim::Key>({w, 2}, "seeds"), static_cast<size_t>(w)};
  if (mode & kSpawn) options.spawn = {b.input<int32_t>({w, a, 3}, "spawn"), 3 * count};
  options.failed = {b.output<uint8_t>({w}, "failed", ffi::PRED), static_cast<size_t>(w)};
  catalog(b, env, opts[8]);
  std::span<std::byte> workspace{};
  if (env.flow && !(mode & kCustom)) {
    workspace = b.scratch(sim::reset_bytes(env));
  } else {
    b.finish();
  }
  target.reset(env, out, options, workspace);
}

void observe(Target target, Buffers& b, sim::Environment& env, Options opts) {
  const int w = env.grid.worlds, a = env.agents;
  const size_t count = static_cast<size_t>(w) * a;
  sim::ReadState state{};
  frame(b, state.frame, env);
  catalog(b, env, opts[8]);
  const int width = env.body.scalar_width();
  constexpr int kCells = sim::kSpatialCells, kChannels = sim::kSpatialChannels;
  sim::Observations obs{
      {b.output<float>({w, a, kCells, kChannels}, "spatial"), count * kCells * kChannels},
      {b.output<float>({w, a, width}, "scalar"), count * width},
      {b.output<float>({w, a, kChannels}, "aim_features"), count * kChannels},
  };
  b.finish();
  target.observe(env, state, obs);
}

void step(Target target, Buffers& b, sim::Environment& env, Options opts) {
  const int w = env.grid.worlds, a = env.agents;
  const size_t count = static_cast<size_t>(w) * a;
  const Dims agents{w, a};
  sim::ReadFrame in{};
  sim::AgentState out{};
  frame(b, in, env);
  frame(b, out.frame, env);
  out.reward = {b.output<float>(agents, "reward"), count};
  const int width = env.body.action_width();
  const auto* actions = b.input<float>({w, a, width}, "actions");
  auto* done = b.output<uint8_t>({w}, "done", ffi::PRED);
  sim::StepOptions options{};
  options.rate_tick = {b.input<int32_t>({w}, "rate_tick"), static_cast<size_t>(w)};
  options.rate_residue = opts[13];
  options.food_eaten = {b.output<float>(agents, "food_eaten"), count};
  const unsigned mode = opts[14];
  if (mode & kSnapshot) {
    binding::cells(b, options.acted_cells, env.grid, opts[8], sim::Operation::Move, false);
    bodies(b, options.acted_bodies, env);
    options.expected_cost = {b.output<float>(agents, "expected_cost"), count};
  }
  if (mode & kEvents) {
    options.events = {b.output<uint8_t>(agents, "dug", ffi::PRED),
                      b.output<uint8_t>(agents, "placed", ffi::PRED),
                      b.output<int32_t>(agents, "x"),
                      b.output<int32_t>(agents, "y"),
                      b.output<int32_t>(agents, "z"),
                      b.output<uint8_t>(agents, "before"),
                      b.output<uint8_t>(agents, "after")};
  }
  catalog(b, env, opts[8]);
  target.step(env, in, {actions, count * width}, out, {done, static_cast<size_t>(w)}, opts[12],
              b.scratch(sim::environment_bytes(env)), options);
}

template <Call Operation>
ffi::Error dispatch(Target target, ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  try {
    Buffers b(args, rets);
    auto env = environment(opts);
    if constexpr (Operation == Call::Reset) reset(target, b, env, opts);
    if constexpr (Operation == Call::Observe) observe(target, b, env, opts);
    if constexpr (Operation == Call::Step) step(target, b, env, opts);
    return ffi::Error::Success();
  } catch (const std::invalid_argument& e) {
    return ffi::Error::InvalidArgument(e.what());
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
}

template <Call Operation>
ffi::Error cpu(ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  return dispatch<Operation>({}, args, rets, opts);
}

#ifdef SIM_CUDA
template <Call Operation>
ffi::Error gpu(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  return dispatch<Operation>({stream, true}, args, rets, opts);
}
#endif

}  // namespace

#define BIND_CPU(symbol, op)                           \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(symbol, cpu<Call::op>, \
                                ffi::Ffi::Bind().RemainingArgs().RemainingRets().Attr<Options>("options"))
BIND_CPU(sim_reset_cpu, Reset);
BIND_CPU(sim_step_cpu, Step);
BIND_CPU(sim_observe_cpu, Observe);
#undef BIND_CPU

#ifdef SIM_CUDA
#define BIND_GPU(symbol, op)                                                                                   \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                                               \
      symbol, gpu<Call::op>,                                                                                   \
      ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attr<Options>( \
          "options"),                                                                                          \
      {ffi::Traits::kCmdBufferCompatible})
BIND_GPU(sim_reset_cuda, Reset);
BIND_GPU(sim_step_cuda, Step);
BIND_GPU(sim_observe_cuda, Observe);
#undef BIND_GPU
#endif

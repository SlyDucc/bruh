// Bind Sim's frame operations and bruh's sensor projection to XLA.

#include "agents/environment.h"

#include <bit>
#include <string_view>

#include "buffers.h"
#include "observe.h"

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

constexpr unsigned kCustom = 1U, kSpawn = 2U, kPersistent = 16U;

template <class T>
T decode(int32_t word) {
  if constexpr (std::is_same_v<T, float>) return std::bit_cast<float>(word);
  if constexpr (std::is_same_v<T, bool>) {
    if (word != 0 && word != 1) throw std::invalid_argument("invalid boolean option");
  }
  return static_cast<T>(word);
}

sim::Environment environment(Options opts, Call call) {
  constexpr size_t kFixed = 15;
  if (opts.size() < kFixed) throw std::invalid_argument("missing environment options");
  const unsigned modes = call == Call::Reset ? kCustom | kSpawn | kPersistent : 0U;
  if (static_cast<unsigned>(opts[14]) & ~modes) throw std::invalid_argument("invalid reset mode");
  sim::Environment env{sim::make_grid(opts[0], opts[1], opts[2], opts[3]), opts[9]};
  env.chem.kinds = opts[4];
  env.chem.air = opts[5];
  env.chem.slots = opts[6];
  env.chem.emits = opts[7];
  env.flow = (static_cast<unsigned>(opts[8]) & binding::kFlow) != 0;
  env.shell = opts[10];
  env.use_pass_rates = decode<bool>(opts[11]);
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
  unsigned flags = binding::kDig | binding::kMoisture;
  if (env.flow) flags |= binding::kFlow;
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

  void reset(const sim::Environment& env, sim::Frame state, const sim::Reset& opts,
             std::span<std::byte> scratch) const {
#ifdef SIM_CUDA
    if (gpu) return sim::reset_cuda(env, state, opts, scratch, stream);
#endif
    sim::reset(env, state, opts, scratch);
  }

  void observe(const sim::Environment& env, sim::ReadFrame state, bruh::Perception perception,
               bruh::Observations obs) const {
#ifdef SIM_CUDA
    if (gpu) return bruh::observe_cuda(env, state, perception, obs, stream);
#endif
    bruh::observe(env, state, perception, obs);
  }

  void step(const sim::Environment& env, sim::ReadFrame in, sim::Actions actions, sim::Frame out, int ticks,
            std::span<std::byte> scratch, const sim::StepOptions& opts) const {
#ifdef SIM_CUDA
    if (gpu) return sim::step_cuda(env, in, actions, out, ticks, scratch, stream, opts);
#endif
    sim::step(env, in, actions, out, ticks, scratch, opts);
  }
};

void reset(Target target, Buffers& b, Options opts) {
  auto env = environment(opts, Call::Reset);
  const unsigned mode = opts[14];
  if ((mode & kPersistent) && !(mode & kCustom)) throw std::invalid_argument("a persistent reset requires cells");
  const int w = env.grid.worlds, a = env.agents;
  const size_t count = static_cast<size_t>(w) * a;
  sim::Frame out{};
  frame(b, out, env, mode);
  sim::Reset options{};
  if (mode & kCustom) options.mode = sim::ResetMode::UseCells;
  if (mode & kPersistent) options.mode = sim::ResetMode::BodiesOnly;
  options.seeds = {b.input<sim::Key>({w, 2}, "seeds"), static_cast<size_t>(w)};
  if (mode & kSpawn) options.spawn = {b.input<int32_t>({w, a, 3}, "spawn"), 3 * count};
  catalog(b, env, opts[8]);
  std::span<std::byte> workspace{};
  if (env.flow && !(mode & kCustom)) {
    workspace = b.scratch(sim::reset_bytes(env));
  } else {
    b.finish();
  }
  target.reset(env, out, options, workspace);
}

void observe(Target target, Buffers& b, Options opts) {
  constexpr size_t kPerception = 4;
  if (opts.size() < kPerception) throw std::invalid_argument("missing perception options");
  auto env = environment(opts.first(opts.size() - kPerception), Call::Observe);
  const auto p = opts.last(kPerception);
  const bruh::Perception perception{decode<bool>(p[0]), decode<float>(p[1]), decode<bool>(p[2]), decode<int>(p[3])};
  const int w = env.grid.worlds, a = env.agents;
  const size_t count = static_cast<size_t>(w) * a;
  sim::ReadFrame state{};
  frame(b, state, env);
  catalog(b, env, opts[8]);
  const int width = bruh::scalar_width(env.body);
  constexpr int kCells = bruh::kSpatialCells, kChannels = bruh::kSpatialChannels;
  bruh::Observations obs{
      {b.output<float>({w, a, kCells, kChannels}, "spatial"), count * kCells * kChannels},
      {b.output<float>({w, a, width}, "scalar"), count * width},
      {b.output<float>({w, a, kChannels}, "aim_features"), count * kChannels},
  };
  b.finish();
  target.observe(env, state, perception, obs);
}

void step(Target target, Buffers& b, Options opts) {
  auto env = environment(opts, Call::Step);
  const int w = env.grid.worlds, a = env.agents;
  const size_t count = static_cast<size_t>(w) * a;
  sim::ReadFrame in{};
  sim::Frame out{};
  frame(b, in, env);
  frame(b, out, env);
  const int width = env.body.signal_width();
  const sim::Actions actions{
      {b.input<float>({w, a, sim::kMotionWidth}, "motion"), count * sim::kMotionWidth},
      {b.input<uint8_t>({w, a}, "interaction"), count},
      {b.input<float>({w, a, width}, "signal"), count * width},
  };
  sim::StepOptions options{};
  options.rate_tick = {b.input<int32_t>({w}, "rate_tick"), static_cast<size_t>(w)};
  options.rate_residue = opts[13];
  catalog(b, env, opts[8]);
  target.step(env, in, actions, out, opts[12], b.scratch(sim::environment_bytes(env)), options);
}

template <Call Operation>
ffi::Error dispatch(Target target, ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  try {
    Buffers b(args, rets);
    if constexpr (Operation == Call::Reset) reset(target, b, opts);
    if constexpr (Operation == Call::Observe) observe(target, b, opts);
    if constexpr (Operation == Call::Step) step(target, b, opts);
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
BIND_CPU(bruh_observe_cpu, Observe);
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
BIND_GPU(bruh_observe_cuda, Observe);
#undef BIND_GPU
#endif

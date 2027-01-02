// Dispatch frame, sensor and grid requests to the linked CPU or CUDA
// implementation.
#include "adapter.h"
#include "senses/camera.h"

#ifdef SIM_CUDA
#include "agents/environment.cuh"
#include "simulation/simulation.cuh"
#endif

namespace {

enum class Work { Reset, Step, Ticks };

size_t size(const sim::Environment& env, Work work) {
  switch (work) {
    case Work::Reset:
      return sim::reset_bytes(env);
    case Work::Step:
      return sim::environment_bytes(env);
    case Work::Ticks:
      return sim::workspace_bytes(env.grid, env.chem.kinds, env.flow);
  }
  throw std::invalid_argument("unknown workspace kind");
}

struct Request {
  bool cuda;
  void* stream;
  const bruh::Settings& spec;
  bruh::Buffers buffers;
  const int* options;
  sim::Environment env;

  std::span<std::byte> scratch(Work work) {
    const size_t bytes = size(env, work);
    return {buffers.take<std::byte>(bytes), bytes};
  }

  void reset() {
    const size_t n = spec.worlds;
    auto out = buffers.frame(env);
    sim::Reset init{.mode = static_cast<sim::ResetMode>(options[0])};
    init.seeds = {buffers.take<sim::Key>(n), n};
    if (const auto* spawn = buffers.take<int32_t>(n * spec.agents * 3, true)) init.spawn = {spawn, n * spec.agents * 3};
    const auto workspace = scratch(Work::Reset);
    buffers.finish();
#ifdef SIM_CUDA
    if (cuda) return sim::reset_cuda(env, out, init, workspace, static_cast<cudaStream_t>(stream));
#endif
    sim::reset(env, out, init, workspace);
  }

  void observe() {
    const size_t n = static_cast<size_t>(spec.worlds) * spec.agents;
    const size_t spatial = n * bruh::kSpatialCells * bruh::kSpatialChannels;
    const size_t scalar = n * bruh::scalar_width(env.body), aim = n * bruh::kSpatialChannels;
    const auto frame = buffers.frame(env).read();
    const bruh::Observations out{{buffers.take<float>(spatial), spatial},
                                 {buffers.take<float>(scalar), scalar},
                                 {buffers.take<float>(aim), aim}};
    buffers.finish();
    const bruh::Perception p{options[0] != 0, std::bit_cast<float>(options[1]), options[2] != 0, options[3],
                             spec.colors != 0};
#ifdef SIM_CUDA
    if (cuda) return bruh::observe_cuda(env, frame, p, out, static_cast<cudaStream_t>(stream));
#endif
    bruh::observe(env, frame, p, out);
  }

  void camera() { encode_camera(false); }
  void camera_query() { encode_camera(true); }
  void camera_grid() { encode_camera(options[0] != 0, true); }
  void camera_textured() { encode_camera(options[0] != 0, true, true); }

  void encode_camera(bool query, bool grid = false, bool textured = false) {
    using namespace bruh::camera;
    const size_t rows = static_cast<size_t>(spec.worlds) * spec.agents;
    if (rows > std::numeric_limits<int>::max()) throw std::invalid_argument("too many camera rows");
    const auto frame = buffers.frame(env).read();
    const bruh::Perception p{.world_colors = spec.colors != 0};
    Sensor sensor{{env, frame, p},
                  buffers.take<float>(kSide * kSide * 3),
                  buffers.take<float>(rows * kFilters * 5),
                  buffers.take<float>(rows * (grid ? kFeatures + kGridFeatures : kFeatures))};
    if (grid) sensor.pixels = buffers.take<Pixel>(rows * kSide * kSide);
    if (textured) sensor.textures = buffers.take<uint8_t>(env.chem.kinds * kFaceBytes);
    if (query) {
      sensor.cues = buffers.take<float>(rows * kCues * 3);
      sensor.matches = buffers.take<float>(rows * kSectors * kCues * 4);
    }
    if (buffers.remaining) sensor.poses = buffers.take<float>(rows * sim::kPoseWidth);
    buffers.finish();
#ifdef SIM_CUDA
    if (cuda) return encode_cuda(sensor, rows, static_cast<cudaStream_t>(stream));
#endif
    encode(sensor, rows);
  }

  void step() {
    const auto before = buffers.frame(env).read();
    const auto actions = buffers.actions(env);
    const auto after = buffers.frame(env);
    const auto* rate = buffers.take<int32_t>(spec.worlds);
    const sim::StepOptions clock{{rate, static_cast<size_t>(spec.worlds)}};
    const auto workspace = scratch(Work::Step);
    buffers.finish();
#ifdef SIM_CUDA
    if (cuda)
      return sim::step_cuda(env, before, actions, after, options[0], workspace, static_cast<cudaStream_t>(stream),
                            clock);
#endif
    sim::step(env, before, actions, after, options[0], workspace, clock);
  }

  void ticks() {
    auto schedule = sim::Schedule{};
    schedule.season_ticks = env.season_ticks;
    schedule.ticks = options[0];
    schedule.direct = options[1];
    schedule.iterations = options[2];
    schedule.count = options[3];
    if (schedule.count < 1 || schedule.count > sim::kMaxPasses) throw std::invalid_argument("invalid pass count");
    for (int i = 0; i < schedule.count; ++i) {
      schedule.ops[i] = static_cast<sim::Operation>(options[4 + 2 * i]);
      schedule.rates[i] = options[5 + 2 * i];
    }
    const size_t w = spec.worlds, sites = w * env.grid.n;
    sim::Batch batch{env.grid,
                     buffers.cells(env),
                     env.chem,
                     buffers.take<sim::Key>(w),
                     buffers.take<int32_t>(w),
                     buffers.take<int32_t>(w)};
    batch.changed = buffers.take<uint8_t>(sites, true);
    batch.reload = buffers.take<uint8_t>(sites, true);
    batch.saturation = buffers.take<float>(w, true);
    const auto workspace = scratch(Work::Ticks);
    buffers.finish();
#ifdef SIM_CUDA
    if (cuda) return sim::run_ticks_cuda(batch, schedule, workspace, static_cast<cudaStream_t>(stream));
#endif
    sim::run_ticks(batch, schedule, workspace);
  }
};

}  // namespace

extern "C" size_t bruh_settings_size() { return sizeof(bruh::Settings); }

extern "C" int bruh_regulation_version() { return 2; }

extern "C" int bruh_solar_version() { return 1; }

extern "C" int bruh_airflow_version() { return static_cast<int>(sim::Airflow::Ventilated); }

extern "C" const char* workspace_size(const bruh::Settings* spec, int work, size_t* bytes) {
  return bruh::checked([&] { *bytes = size(spec->environment(), static_cast<Work>(work)); });
}

using Call = void (Request::*)();

static const char* run(Call call, bool cuda, void* stream, const bruh::Settings* spec, bruh::Buffers buffers,
                       const int* options) {
  return bruh::checked([&] {
#ifndef SIM_CUDA
    if (cuda) throw std::runtime_error("build with SIM_ENABLE_CUDA=ON to run on a GPU");
#endif
    Request request{cuda, stream, *spec, buffers, options, spec->environment()};
    (request.*call)();
  });
}

#define BRUH_CALL(name)                                                                                          \
  extern "C" const char* bruh_##name(bool cuda, void* stream, const bruh::Settings* spec, bruh::Buffers buffers, \
                                     const int* options) {                                                       \
    return run(&Request::name, cuda, stream, spec, buffers, options);                                            \
  }

BRUH_CALL(reset)
BRUH_CALL(step)
BRUH_CALL(observe)
BRUH_CALL(camera)
BRUH_CALL(camera_query)
BRUH_CALL(camera_grid)
BRUH_CALL(camera_textured)
BRUH_CALL(ticks)

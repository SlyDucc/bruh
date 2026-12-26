#include "buffers.h"
#include "fluids/pipe.h"
#include "simulation/simulation.h"
#ifdef SIM_CUDA
#include "fluids/pipe.cuh"
#include "simulation/simulation.cuh"
#endif

using binding::Options;

extern "C" const char* sim_tables() {
#define SIM_TABLE(type, name, shape) #name " "
  return
#include "catalog/tables.inc"
      ;
#undef SIM_TABLE
}

// Query from Python while tracing, before XLA plans or allocates any outputs.
extern "C" size_t sim_workspace(int x, int y, int z, int worlds, int kinds, int fluid) {
  try {
    return sim::workspace_bytes(sim::make_grid(x, y, z, worlds), kinds, fluid != 0);
  } catch (const std::invalid_argument&) {
    return 0;
  }
}

namespace {

using namespace binding;

template <class Run>
ffi::Error ticks(ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts, Run run) {
  try {
    if (opts.size() < 14) throw std::invalid_argument("missing schedule");
    const auto grid = sim::make_grid(opts[0], opts[1], opts[2], opts[3]);
    const unsigned flags = static_cast<unsigned>(opts[8]);
    sim::Schedule plan;
    plan.direct = (flags & kDirect) != 0;
    plan.ticks = opts[9];
    plan.residue = opts[10];
    plan.count = opts[11];
    plan.iterations = opts[12];
    plan.paths = opts[13] != 0;
    const size_t extra = (flags & kPressureBatches) ? 2 : 0;
    if (plan.count < 0 || plan.count > sim::kMaxPasses ||
        opts.size() != 14 + 2 * static_cast<size_t>(plan.count) + extra) {
      throw std::invalid_argument("invalid pass count");
    }
    for (int i = 0; i < plan.count; ++i) {
      const int op = opts[14 + i];
      if (op < 0 || op > static_cast<int>(sim::Operation::Hydrate)) throw std::invalid_argument("invalid operation");
      plan.ops[i] = static_cast<sim::Operation>(op);
      plan.rates[i] = opts[14 + plan.count + i];
    }

    Buffers buffers(args, rets);
    sim::Cells state;
    cells(buffers, state, grid, flags, plan.ops[0], true);
    const Dims full{grid.worlds, grid.nx, grid.ny, grid.nz};
    float* rounding = nullptr;
    if (plan.ops[0] == sim::Operation::Project) buffers.field(rounding, full, "rounding");
    const auto* keys = buffers.input<sim::Key>({grid.worlds, 2}, "keys");
    const auto* tick = buffers.input<int32_t>({grid.worlds}, "tick");
    const auto* sched = buffers.input<int32_t>({grid.worlds}, "rate_tick");
    const auto* rates = (flags & kRates) ? buffers.input<int32_t>({grid.worlds, plan.count}, "rates") : nullptr;
    sim::Batch batch{grid, state, {}, keys, tick, sched, rates};
    if (flags & kProjection) {
      const Dims faces{grid.worlds, 3, grid.nx, grid.ny, grid.nz};
      batch.projection.response = buffers.input<float>(faces, "response");
      batch.projection.predicted = buffers.input<float>(faces, "predicted_m_s");
      batch.projection.weight = buffers.input<float>(full, "weight");
      batch.projection.rounding = rounding;
      if (flags & kThreshold) batch.projection.threshold = buffers.input<float>(faces, "threshold");
    }
    if (flags & kDiffusivity) batch.diffusivity = buffers.input<float>({grid.worlds}, "diffusivity");
    if (flags & kReserved) {
      batch.reserved = buffers.input<uint8_t>({grid.worlds, grid.nx, grid.ny, grid.nz}, "reserved", ffi::PRED);
    }
    if (flags & kActiveBlocks) {
      const Dims shape{grid.worlds, grid.nx / 2, grid.ny / 2, grid.nz / 2};
      batch.active_blocks = buffers.input<uint8_t>(shape, "active_blocks", ffi::PRED);
    }
    if (flags & kChanged) batch.changed = buffers.input<uint8_t>(full, "changed", ffi::PRED);
    if (flags & kReload) batch.reload = buffers.input<uint8_t>(full, "reload", ffi::PRED);
    if (plan.ops[0] == sim::Operation::Hydrate) batch.saturation = buffers.input<float>({grid.worlds}, "saturation");
    batch.chem = tables(buffers, opts[4], opts[5], opts[6], opts[7]);
    batch.chem.contract = (flags & kSeparateRounding) == 0;
    batch.chem.x64_draws = (flags & kX64Draws) != 0;
    if (flags & kPressureBatches) {
      const int64_t first = opts[opts.size() - 2], full = opts[opts.size() - 1];
      if (first < 1 || first > full || full < grid.worlds) throw std::invalid_argument("invalid pressure batches");
      plan.contract_first_pressure = grid.n * first < sim::kSeparatePressureRounding;
      batch.chem.contract_reductions = grid.n * full < sim::kSeparatePressureRounding;
    }
    run(batch, plan, buffers.scratch(sim::workspace_bytes(grid, batch.chem.kinds, state.pressure_pa != nullptr)));
    return ffi::Error::Success();
  } catch (const std::invalid_argument& e) {
    return ffi::Error::InvalidArgument(e.what());
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
}

template <class Run>
ffi::Error pipe_paths(ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts, Run run) {
  try {
    if (opts.size() != 4) throw std::invalid_argument("missing pipe grid");
    const auto g = sim::make_grid(opts[0], opts[1], opts[2], opts[3]);
    const Dims full{g.worlds, g.nx, g.ny, g.nz};
    Buffers buffers(args, rets);
    sim::PipeSearch search{g,
                           buffers.input<uint8_t>(full, "material"),
                           buffers.input<uint8_t>(full, "gas", ffi::PRED),
                           buffers.input<uint8_t>(full, "remaining", ffi::PRED),
                           buffers.input<uint8_t>(full, "used", ffi::PRED),
                           buffers.output<uint8_t>(full, "next", ffi::PRED),
                           buffers.output<int32_t>(full, "sources"),
                           nullptr};
    auto scratch = buffers.scratch(3ULL * g.worlds * g.n * sizeof(int32_t));
    search.scratch = reinterpret_cast<int32_t*>(scratch.data());
    run(search);
    return ffi::Error::Success();
  } catch (const std::invalid_argument& e) {
    return ffi::Error::InvalidArgument(e.what());
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
}

ffi::Error pipe_cpu(ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  return pipe_paths(args, rets, opts, sim::find_pipe_cycles);
}

ffi::Error cpu(ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  return ticks(args, rets, opts, sim::run_ticks);
}
#ifdef SIM_CUDA
ffi::Error pipe_gpu(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  return pipe_paths(args, rets, opts, [stream](const auto& search) { sim::find_pipe_cycles_cuda(search, stream); });
}

ffi::Error gpu(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, Options opts) {
  return ticks(args, rets, opts, [stream](const auto& batch, const auto& plan, auto scratch) {
    sim::run_ticks_cuda(batch, plan, scratch, stream);
  });
}
#endif
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sim_ticks_cpu, cpu,
                              ffi::Ffi::Bind().RemainingArgs().RemainingRets().Attr<Options>("options"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(sim_pipe_cpu, pipe_cpu,
                              ffi::Ffi::Bind().RemainingArgs().RemainingRets().Attr<Options>("options"));
#ifdef SIM_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    sim_pipe_cuda, pipe_gpu,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attr<Options>("options"),
    {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    sim_ticks_cuda, gpu,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attr<Options>("options"),
    {ffi::Traits::kCmdBufferCompatible});
#endif

// Schedule the learning readout and Sim kernels on the same PyTorch CUDA stream.
#include "feedback.h"
#include "simulation/execution.cuh"
#include "simulation/simulation.cuh"

namespace bruh {

struct Device {
  cudaStream_t stream;

  template <class Fn>
  void each(const char* name, int worlds, int count, const Fn& fn) const {
    const int threads = count == 1 && worlds <= 128 ? 1 : 128;
    sim::detail::CudaFor{stream, threads}.each(name, worlds, count, fn);
  }

  void run(const sim::Batch& batch, const sim::Schedule& schedule, std::span<std::byte> workspace) const {
    sim::run_ticks_cuda(batch, schedule, workspace, stream);
  }
};

void feedback_cuda(void* stream, const Settings& settings, Buffers buffers, const int* options) {
  const Device device{static_cast<cudaStream_t>(stream)};
  if (options[0] < 0) return settle(device, settings, buffers);
  training_step(device, settings, buffers, options);
}

}  // namespace bruh

// Run feedback collectors with Sim's CPU implementation or the caller's CUDA stream.
#include "feedback.h"

namespace bruh {

struct Host {
  template <class Fn>
  void each(const char*, int worlds, int count, const Fn& fn) const {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (worlds > 1 && worlds * count >= 4096)
#endif
    for (int w = 0; w < worlds; ++w)
      for (int i = 0; i < count; ++i) fn(w, i);
  }

  void run(const sim::Batch& batch, const sim::Schedule& schedule, std::span<std::byte> workspace) const {
    sim::run_ticks(batch, schedule, workspace);
  }
};

#ifdef SIM_CUDA
void feedback_cuda(void* stream, const Settings& settings, Buffers buffers, const int* options);
#endif

extern "C" const char* bruh_feedback(bool cuda, void* stream, const Settings* settings, Buffers buffers,
                                     const int* options) {
  return checked([&] {
#ifdef SIM_CUDA
    if (cuda) return feedback_cuda(stream, *settings, buffers, options);
#else
    (void)stream;
    if (cuda) throw std::runtime_error("build with SIM_ENABLE_CUDA=ON to run on a GPU");
#endif
    if (options[0] < 0) return settle(Host{}, *settings, buffers);
    training_step(Host{}, *settings, buffers, options);
  });
}

}  // namespace bruh

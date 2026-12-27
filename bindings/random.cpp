// Draw independent streams for the brains with the same key format as the world.
#include "simulation/random.h"

#include "calls.h"

#ifdef SIM_CUDA
#include "simulation/execution.cuh"
#endif

extern "C" const char* random_pairs(bool cuda, void* stream, const sim::Key* keys, const int32_t* offsets, int batches,
                                    int draws, sim::Key* result) {
  return bruh::checked([=] {
    const auto draw = [=] SIM_HD(int b, int i) {
      const uint32_t start = offsets ? static_cast<uint32_t>(offsets[b]) : 0;
      result[b * draws + i] = sim::threefry(keys[b], start + static_cast<uint64_t>(i));
    };
#ifdef SIM_CUDA
    if (cuda) {
      sim::detail::CudaFor{static_cast<cudaStream_t>(stream), 256}.each("brain random keys", batches, draws, draw);
      return;
    }
#else
    (void)stream;
    if (cuda) throw std::runtime_error("build with SIM_ENABLE_CUDA=ON to run on a GPU");
#endif
    for (int b = 0; b < batches; ++b)
      for (int i = 0; i < draws; ++i) draw(b, i);
  });
}

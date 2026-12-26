// Reproduce JAX arithmetic for the material and signal features.
#pragma once

#include "worlds/state.h"

namespace bruh::senses {

using sim::divide;
using sim::float_bits;

// JAX 0.12.1 CPU rounds these rational approximations differently from the
// standard library. Keep each fused step explicit for host and device replay.
SIM_HD inline float activation(float value) {
  if (fabsf(value) < 0.0004f) return value;
  if (fabsf(value) >= 20.f) return copysignf(1.f, value);
  const float x = fminf(7.99881172f, fmaxf(-7.99881172f, value));
  const float square = x * x;
  float p = fmaf(-2.76076837e-16f, square, 2.00018794e-13f);
  p = fmaf(p, square, -8.60467184e-11f);
  p = fmaf(p, square, 5.12229725e-08f);
  p = fmaf(p, square, 1.48572235e-05f);
  p = fmaf(p, square, 0.000637261954f);
  p = fmaf(p, square, 0.00489352457f);
  float q = fmaf(1.19825836e-06f, square, 0.000118534706f);
  q = fmaf(q, square, 0.00226843474f);
  q = fmaf(q, square, 0.00489352504f);
  return divide(x * p, q);
}

SIM_HD inline float log_density(float density) {
#ifdef __CUDA_ARCH__
  return 0.1f * log1pf(fmaxf(density, 0.f));
#else
  // Reduce 1 + density to a mantissa in [1/sqrt(2), sqrt(2)] and a power of two.
  if (density <= 0.f) return 0.f;
  int exponent = 0;
  float mantissa = frexpf(1.f + density, &exponent);
  if (mantissa <= 0.707106781f) {
    mantissa *= 2.f;
    --exponent;
  }
  const float x = exponent == 0 ? density : (exponent == 1 ? 0.5f * density - 0.5f : mantissa - 1.f);
  const float square = x * x;
  const float p = fmaf(fmaf(0.00109759613f, square, -0.284526885f), x, fmaf(-0.00868221093f, square, -0.37500003f));
  const float q = fmaf(1.06905341f, x, fmaf(0.355070919f, square, 0.75f));
  return 0.1f * fmaf(static_cast<float>(exponent), 0.693147182f, fmaf(p / q, square, x));
#endif
}

// The GPU reference uses the approximate square root for signal distances.
SIM_HD inline float signal_root(float value) {
#ifdef __CUDA_ARCH__
  float result;
  asm("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
#else
  return sqrtf(value);
#endif
}

// JAX GPU selects a TF32 product for larger signal matrices. Round the
// operands to ten fraction bits and keep a fixed scalar accumulation order.
SIM_HD inline bool uses_tf32([[maybe_unused]] int agents, [[maybe_unused]] int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const auto count = static_cast<size_t>(agents);
  return agents > 1 && channels > 1 && count * (count + channels) >= 100;
#else
  return false;
#endif
}

SIM_HD inline float signal_operand(float value, [[maybe_unused]] bool tf32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (tf32) return __uint_as_float((float_bits(value) + 0x1000U) & 0xffffe000U);
#endif
  return value;
}

}  // namespace bruh::senses

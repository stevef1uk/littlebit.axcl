// Standalone comparison; does not change the distributed worker.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "backends/arm_cpu/matmul.h"

using littlebit::common::Block;
using littlebit::common::MatmulWorkspace;

extern "C" void littlebit_asm_int4_row_batch4(const Block*, const int8_t*,
                                               const float*, int, int, float*);

namespace {
constexpr int kBatch = 4;
constexpr int kThreads = 4;

void asm_matmul(const Block* weights, const float* input, float* output,
                int in_features, int out_features, MatmulWorkspace& ws) {
  const int blocks = in_features / 32;
  for (int t = 0; t < kBatch; ++t) {
    littlebit::common::quantize_row_int8(input + static_cast<size_t>(t) * in_features,
                                         ws.qx.data() + static_cast<size_t>(t) * in_features,
                                         ws.act_scales.data() + static_cast<size_t>(t) * blocks,
                                         in_features);
  }
#pragma omp parallel for schedule(static) num_threads(kThreads)
  for (int row = 0; row < out_features; ++row) {
    float result[kBatch];
    littlebit_asm_int4_row_batch4(weights + static_cast<size_t>(row) * blocks,
                                  ws.qx.data(), ws.act_scales.data(), blocks,
                                  in_features, result);
    for (int t = 0; t < kBatch; ++t) {
      output[static_cast<size_t>(t) * out_features + row] = result[t];
    }
  }
}

void check(const std::vector<float>& expected, const std::vector<float>& actual,
           const char* label) {
  float max_abs = 0.0f;
  size_t different = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float error = std::abs(expected[i] - actual[i]);
    if (!std::isfinite(actual[i]) ||
        error > 1e-4f + 1e-5f * std::abs(expected[i])) {
      std::fprintf(stderr, "%s mismatch at %zu: expected %.9g, got %.9g\n",
                   label, i, expected[i], actual[i]);
      std::exit(1);
    }
    if (expected[i] != actual[i]) ++different;
    max_abs = std::max(max_abs, error);
  }
  std::printf("CHECK %s values=%zu different=%zu max_abs=%.9g\n",
              label, expected.size(), different, max_abs);
}

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void run_shape(int in_features, int out_features, int repetitions) {
  const int blocks = in_features / 32;
  std::mt19937 rng(20261211);
  std::uniform_real_distribution<float> input_dist(-1.0f, 1.0f);
  std::vector<Block> weights(static_cast<size_t>(out_features) * blocks);
  for (Block& block : weights) {
    block.scale = 0.001f + static_cast<float>(rng() % 1000) * 0.00001f;
    for (uint8_t& value : block.q) value = static_cast<uint8_t>(rng());
  }
  std::vector<float> input(static_cast<size_t>(kBatch) * in_features);
  for (float& value : input) value = input_dist(rng);
  std::vector<float> baseline(static_cast<size_t>(kBatch) * out_features);
  std::vector<float> assembled(baseline.size());
  MatmulWorkspace neon_ws, asm_ws;
  neon_ws.ensure(kBatch, in_features);
  asm_ws.ensure(kBatch, in_features);
  auto neon = [&] {
    littlebit::cpu::int4_matmul_neon(weights.data(), input.data(), baseline.data(),
                                    in_features, out_features, kBatch, neon_ws, kThreads);
  };
  auto assembly = [&] {
    asm_matmul(weights.data(), input.data(), assembled.data(), in_features,
               out_features, asm_ws);
  };
  neon();
  assembly();
  check(baseline, assembled, "warmup");
  if (out_features == 3) {
    std::vector<float> scalar(baseline.size());
    MatmulWorkspace scalar_ws;
    scalar_ws.ensure(kBatch, in_features);
    littlebit::cpu::int4_matmul_scalar(weights.data(), input.data(), scalar.data(),
                                      in_features, out_features, kBatch, scalar_ws, 1);
    check(scalar, baseline, "scalar_neon");
    check(scalar, assembled, "scalar_asm");
  }
  std::printf("SHAPE in=%d out=%d batch=%d threads=%d weight_mib=%.2f\n",
              in_features, out_features, kBatch, kThreads,
              weights.size() * sizeof(Block) / 1048576.0);
  for (int i = 0; i < repetitions; ++i) {
    double neon_ms, asm_ms;
    if (i % 2 == 0) {
      double start = now_ms(); neon(); neon_ms = now_ms() - start;
      start = now_ms(); assembly(); asm_ms = now_ms() - start;
    } else {
      double start = now_ms(); assembly(); asm_ms = now_ms() - start;
      start = now_ms(); neon(); neon_ms = now_ms() - start;
    }
    check(baseline, assembled, "sample");
    std::printf("RUN %d neon_ms=%.6f asm_ms=%.6f\n", i, neon_ms, asm_ms);
    std::fflush(stdout);
  }
}
}  // namespace

int main() {
  run_shape(64, 3, 0);
  run_shape(3584, 18944, 7);
  run_shape(18944, 3584, 7);
  return 0;
}

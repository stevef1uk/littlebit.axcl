// Isolated A76 experiment: two output rows by two input tokens.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "common/quantization/quant_block.h"

#if !defined(__aarch64__) || !defined(__ARM_FEATURE_DOTPROD)
#error "This experiment requires AArch64 NEON DotProd"
#endif
#include <arm_neon.h>

namespace {
using littlebit::common::Block;
using littlebit::common::MatmulWorkspace;
using littlebit::common::kQuantBlockSize;
using littlebit::cpu::int4_matmul_bn;
using littlebit::cpu::int4_matmul_reuse;
using littlebit::cpu::int4_matmul_scalar;

void tile2(const Block* weights, const float* inputs, float* outputs,
           int in_features, int out_features, int batch,
           MatmulWorkspace& ws, int threads) {
  if (batch != 2) {
    int4_matmul_reuse(weights, inputs, outputs, in_features, out_features,
                      batch, ws, threads);
    return;
  }
  ws.ensure(batch, in_features);
  const int blocks = in_features / kQuantBlockSize;
#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int t = 0; t < 2; ++t) {
    littlebit::common::quantize_row_int8(
        inputs + static_cast<size_t>(t) * in_features,
        ws.qx.data() + static_cast<size_t>(t) * in_features,
        ws.act_scales.data() + static_cast<size_t>(t) * blocks, in_features);
  }

  const uint8x16_t mask = vdupq_n_u8(15);
  const int8x16_t offset = vdupq_n_s8(8);
#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int row = 0; row < out_features; row += 2) {
    const int rows = std::min(2, out_features - row);
    float acc[2][2] = {};
    for (int b = 0; b < blocks; ++b) {
      const size_t xoff = static_cast<size_t>(b) * kQuantBlockSize;
      const int8x16_t x0lo = vld1q_s8(ws.qx.data() + xoff);
      const int8x16_t x0hi = vld1q_s8(ws.qx.data() + xoff + 16);
      const int8x16_t x1lo = vld1q_s8(ws.qx.data() + in_features + xoff);
      const int8x16_t x1hi = vld1q_s8(ws.qx.data() + in_features + xoff + 16);
      for (int r = 0; r < rows; ++r) {
        const Block& w = weights[static_cast<size_t>(row + r) * blocks + b];
        const uint8x16_t packed = vld1q_u8(w.q);
        const int8x16_t lo = vsubq_s8(
            vreinterpretq_s8_u8(vandq_u8(packed, mask)), offset);
        const int8x16_t hi = vsubq_s8(
            vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), lo, x0lo);
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), lo, x1lo);
        d0 = vdotq_s32(d0, hi, x0hi);
        d1 = vdotq_s32(d1, hi, x1hi);
        acc[0][r] += (static_cast<float>(vaddvq_s32(d0)) * w.scale) *
                     ws.act_scales[b];
        acc[1][r] += (static_cast<float>(vaddvq_s32(d1)) * w.scale) *
                     ws.act_scales[blocks + b];
      }
    }
    for (int r = 0; r < rows; ++r) {
      outputs[row + r] = acc[0][r];
      outputs[static_cast<size_t>(out_features) + row + r] = acc[1][r];
    }
  }
}

void fill(std::vector<Block>& weights, std::vector<float>& inputs,
          std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i].scale = 0.002f * static_cast<float>(1 + i % 17);
    for (auto& value : weights[i].q) value = static_cast<uint8_t>(rng());
  }
  for (float& value : inputs) value = dist(rng);
}

bool equal(const std::vector<float>& expected, const std::vector<float>& actual,
           const char* label, int in, int out, int batch, int threads) {
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(actual[i]) || actual[i] != expected[i]) {
      std::fprintf(stderr,
                   "%s mismatch in=%d out=%d batch=%d threads=%d index=%zu "
                   "expected=%.9g actual=%.9g\n",
                   label, in, out, batch, threads, i, expected[i], actual[i]);
      return false;
    }
  }
  return true;
}

int correctness() {
  std::mt19937 rng(20270101);
  for (int in : {32, 96, 768, 2048}) {
    for (int out : {1, 2, 3, 7, 32}) {
      for (int batch : {1, 2, 3, 4, 5}) {
        std::vector<Block> weights(static_cast<size_t>(out) * in / 32);
        std::vector<float> inputs(static_cast<size_t>(batch) * in);
        fill(weights, inputs, rng);
        for (int pattern = 0; pattern < 2; ++pattern) {
          if (pattern == 1) std::fill(inputs.begin(), inputs.end(), 0.0f);
          std::vector<float> scalar(static_cast<size_t>(batch) * out);
          std::vector<float> actual(scalar.size());
          MatmulWorkspace ref_ws;
          ref_ws.ensure(batch, in);
          int4_matmul_scalar(weights.data(), inputs.data(), scalar.data(), in,
                             out, batch, ref_ws, 1);
          for (int threads : {1, 4}) {
            MatmulWorkspace ws;
            tile2(weights.data(), inputs.data(), actual.data(), in, out, batch,
                  ws, threads);
            if (!equal(scalar, actual, "tile2", in, out, batch, threads))
              return 1;
          }
        }
      }
    }
  }
  std::puts("correctness: scalar exact parity passed");
  return 0;
}

double median(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

int benchmark() {
  using Clock = std::chrono::steady_clock;
  constexpr int batch = 2;
  constexpr int repeats = 9;
  std::mt19937 rng(20270101);
  std::puts("in,out,batch,threads,default_ms,hybrid_ms,tile2_ms,hybrid_over_tile2");
  for (const auto shape : {std::pair<int, int>{2048, 768}, {768, 2048},
                           {2048, 4096}}) {
    const int in = shape.first, out = shape.second;
    std::vector<Block> weights(static_cast<size_t>(out) * in / 32);
    std::vector<float> inputs(static_cast<size_t>(batch) * in);
    fill(weights, inputs, rng);
    std::vector<float> current(static_cast<size_t>(batch) * out);
    std::vector<float> baseline(static_cast<size_t>(batch) * out);
    std::vector<float> actual(baseline.size());
    for (int threads : {1, 4}) {
      MatmulWorkspace current_ws, baseline_ws, tile_ws;
      current_ws.ensure(batch, in);
      auto run_current = [&] {
        int4_matmul_bn(weights.data(), inputs.data(), current.data(), in,
                       out, batch, current_ws, threads);
      };
      auto run_baseline = [&] {
        int4_matmul_reuse(weights.data(), inputs.data(), baseline.data(), in,
                          out, batch, baseline_ws, threads);
      };
      auto run_tile = [&] {
        tile2(weights.data(), inputs.data(), actual.data(), in, out, batch,
              tile_ws, threads);
      };
      run_current();
      run_baseline();
      run_tile();
      if (!equal(current, actual, "default", in, out, batch, threads)) return 1;
      if (!equal(baseline, actual, "hybrid", in, out, batch, threads)) return 1;
      std::vector<double> ct, bt, tt;
      auto timed = [&](auto& fn, std::vector<double>& times) {
        const auto start = Clock::now();
        fn();
        times.push_back(std::chrono::duration<double, std::milli>(
                            Clock::now() - start).count());
      };
      for (int i = 0; i < repeats; ++i) {
        if (i % 3 == 0) {
          timed(run_current, ct);
          timed(run_baseline, bt);
          timed(run_tile, tt);
        } else if (i % 3 == 1) {
          timed(run_tile, tt);
          timed(run_current, ct);
          timed(run_baseline, bt);
        } else {
          timed(run_baseline, bt);
          timed(run_tile, tt);
          timed(run_current, ct);
        }
      }
      if (!equal(current, actual, "default", in, out, batch, threads)) return 1;
      if (!equal(baseline, actual, "hybrid", in, out, batch, threads)) return 1;
      const double base = median(bt), candidate = median(tt);
      std::printf("%d,%d,%d,%d,%.6f,%.6f,%.6f,%.4f\n",
                  in, out, batch, threads, median(ct), base, candidate,
                  base / candidate);
    }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s --test|--bench\n", argv[0]);
    return 2;
  }
  if (std::string(argv[1]) == "--test") return correctness();
  if (std::string(argv[1]) == "--bench") return benchmark();
  std::fprintf(stderr, "unknown option: %s\n", argv[1]);
  return 2;
}

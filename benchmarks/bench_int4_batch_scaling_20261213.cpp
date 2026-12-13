// Standalone Milestone 1 microbenchmark: INT4 matmul and 7B transformer layer
// batch-size scaling (batch = 1, 2, 4, 8, 16) comparing the existing baseline
// kernel (int4_matmul_bn) against weight-reusing NEON matmul.
// Does not modify any existing runtime, worker, or benchmark baseline.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backends/arm_cpu/matmul.h"
#include "backends/arm_cpu/ops.h"
#include "backends/arm_cpu/transformer.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_BENCH_HAVE_NEON 1
#endif

namespace {

using littlebit::common::Block;
using littlebit::common::kQuantBlockSize;
using littlebit::common::MatmulWorkspace;
using littlebit::common::quantize_row_int8;
using littlebit::cpu::KVCache;
using littlebit::cpu::LayerBuffers;
using littlebit::cpu::LayerDims;
using littlebit::cpu::LayerWeights;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch())
      .count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n == 0) return 0.0;
  if (n % 2 == 1) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double min_val(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  return *std::min_element(v.begin(), v.end());
}

#ifdef LITTLEBIT_BENCH_HAVE_NEON
template <int Batch>
void matmul_neon_reuse_fixed(const Block* weights, float* outputs,
                             int in_features, int out_features,
                             const MatmulWorkspace& workspace, int threads) {
  const int blocks = in_features / kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float acc[Batch] = {};
    for (int b = 0; b < blocks; ++b) {
      const Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo =
          vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi =
          vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);
      for (int t = 0; t < Batch; ++t) {
        const int8_t* xb = workspace.qx.data() +
                           static_cast<size_t>(t) * in_features +
                           static_cast<size_t>(b) * kQuantBlockSize;
        const float scale =
            workspace.act_scales[static_cast<size_t>(t) * blocks + b];
        int32x4_t d = vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(xb));
        d = vdotq_s32(d, whi, vld1q_s8(xb + 16));
        acc[t] += static_cast<float>(vaddvq_s32(d)) * blk.scale * scale;
      }
    }
    for (int t = 0; t < Batch; ++t) {
      outputs[static_cast<size_t>(t) * out_features + o] = acc[t];
    }
  }
}
#endif

void int4_matmul_reuse(const Block* weights, const float* inputs,
                       float* outputs, int in_features, int out_features,
                       int batch, MatmulWorkspace& workspace, int threads) {
#ifdef LITTLEBIT_BENCH_HAVE_NEON
  const int blocks = in_features / kQuantBlockSize;
  for (int t = 0; t < batch; ++t) {
    quantize_row_int8(inputs + static_cast<size_t>(t) * in_features,
                      workspace.qx.data() + static_cast<size_t>(t) * in_features,
                      workspace.act_scales.data() + static_cast<size_t>(t) * blocks,
                      in_features);
  }
  switch (batch) {
    case 1:
      matmul_neon_reuse_fixed<1>(weights, outputs, in_features, out_features,
                                 workspace, threads);
      return;
    case 2:
      matmul_neon_reuse_fixed<2>(weights, outputs, in_features, out_features,
                                 workspace, threads);
      return;
    case 4:
      matmul_neon_reuse_fixed<4>(weights, outputs, in_features, out_features,
                                 workspace, threads);
      return;
    case 8:
      matmul_neon_reuse_fixed<8>(weights, outputs, in_features, out_features,
                                 workspace, threads);
      return;
    case 16:
      matmul_neon_reuse_fixed<16>(weights, outputs, in_features, out_features,
                                  workspace, threads);
      return;
    default:
      break;
  }
#endif
  littlebit::cpu::int4_matmul_bn(weights, inputs, outputs, in_features,
                                 out_features, batch, workspace, threads);
}

void check_parity(const std::vector<float>& expected,
                  const std::vector<float>& actual, const char* label) {
  if (expected.size() != actual.size()) {
    std::fprintf(stderr, "PARITY FAIL %s: size mismatch %zu vs %zu\n", label,
                 expected.size(), actual.size());
    std::exit(1);
  }
  float max_abs = 0.0f;
  size_t diff = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float err = std::abs(expected[i] - actual[i]);
    if (!std::isfinite(actual[i]) ||
        err > 1e-4f + 1e-5f * std::abs(expected[i])) {
      std::fprintf(stderr,
                   "PARITY FAIL %s at %zu: expected %.9g got %.9g err %.9g\n",
                   label, i, expected[i], actual[i], err);
      std::exit(1);
    }
    if (expected[i] != actual[i]) ++diff;
    if (err > max_abs) max_abs = err;
  }
  std::printf("PARITY OK %s values=%zu diff=%zu max_abs=%.9g\n", label,
              expected.size(), diff, max_abs);
}

void fill_random_blocks(std::vector<Block>& weights, std::mt19937& rng) {
  for (Block& blk : weights) {
    blk.scale = 0.001f + static_cast<float>(rng() % 1000) * 0.00001f;
    for (uint8_t& q : blk.q) q = static_cast<uint8_t>(rng());
  }
}

void fill_random_floats(std::vector<float>& v, std::mt19937& rng,
                        float lo = -1.0f, float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& x : v) x = dist(rng);
}

void run_parity_suite(int threads) {
  constexpr int kIn = 64;
  constexpr int kOut = 7;
  constexpr int kBatches[] = {1, 2, 4, 8, 16};
  std::mt19937 rng(20261213);
  std::vector<Block> weights(static_cast<size_t>(kOut) * (kIn / kQuantBlockSize));
  fill_random_blocks(weights, rng);

  for (int batch : kBatches) {
    std::vector<float> input(static_cast<size_t>(batch) * kIn);
    fill_random_floats(input, rng);
    std::vector<float> out_scalar(static_cast<size_t>(batch) * kOut);
    std::vector<float> out_base(out_scalar.size());
    std::vector<float> out_reuse(out_scalar.size());

    MatmulWorkspace ws;
    ws.ensure(batch, kIn);
    littlebit::cpu::int4_matmul_scalar(weights.data(), input.data(),
                                       out_scalar.data(), kIn, kOut, batch, ws,
                                       1);
    littlebit::cpu::int4_matmul_bn(weights.data(), input.data(),
                                   out_base.data(), kIn, kOut, batch, ws,
                                   threads);
    int4_matmul_reuse(weights.data(), input.data(), out_reuse.data(), kIn, kOut,
                      batch, ws, threads);

    char label[64];
    std::snprintf(label, sizeof(label), "small_b%d_scalar_vs_base", batch);
    check_parity(out_scalar, out_base, label);
    std::snprintf(label, sizeof(label), "small_b%d_scalar_vs_reuse", batch);
    check_parity(out_scalar, out_reuse, label);
  }
}

struct ShapeSpec {
  const char* name;
  int in_features;
  int out_features;
};

void run_matmul_sweep(int threads, int reps) {
  const ShapeSpec shapes[] = {
      {"q_o_proj", 3584, 3584},
      {"k_v_proj", 3584, 512},
      {"gate_up_proj", 3584, 18944},
      {"down_proj", 18944, 3584},
  };
  constexpr int kBatches[] = {1, 2, 4, 8, 16};
  constexpr int kMaxBatch = 16;

  std::printf("\n=== MATMUL SWEEP (threads=%d reps=%d) ===\n", threads, reps);
  std::printf(
      "shape,in,out,weight_mib,batch,base_med_ms,base_min_ms,reuse_med_ms,"
      "reuse_min_ms,reuse_ms_per_tok,reuse_eff_vs_b1,reuse_speedup_vs_base\n");

  for (const ShapeSpec& s : shapes) {
    const int blocks = s.in_features / kQuantBlockSize;
    std::mt19937 rng(20261213 + s.in_features + s.out_features);
    std::vector<Block> weights(static_cast<size_t>(s.out_features) * blocks);
    fill_random_blocks(weights, rng);
    const double weight_mib =
        static_cast<double>(weights.size() * sizeof(Block)) / 1048576.0;

    std::vector<float> input(static_cast<size_t>(kMaxBatch) * s.in_features);
    fill_random_floats(input, rng);
    std::vector<float> out_base(static_cast<size_t>(kMaxBatch) * s.out_features);
    std::vector<float> out_reuse(out_base.size());
    MatmulWorkspace ws;
    ws.ensure(kMaxBatch, s.in_features);

    double reuse_b1_med = 0.0;

    for (int batch : kBatches) {
      // Warmup + parity check.
      littlebit::cpu::int4_matmul_bn(weights.data(), input.data(),
                                     out_base.data(), s.in_features,
                                     s.out_features, batch, ws, threads);
      int4_matmul_reuse(weights.data(), input.data(), out_reuse.data(),
                        s.in_features, s.out_features, batch, ws, threads);
      const size_t n_out = static_cast<size_t>(batch) * s.out_features;
      std::vector<float> b_slice(out_base.begin(), out_base.begin() + n_out);
      std::vector<float> r_slice(out_reuse.begin(), out_reuse.begin() + n_out);
      char label[64];
      std::snprintf(label, sizeof(label), "%s_b%d", s.name, batch);
      check_parity(b_slice, r_slice, label);

      std::vector<double> base_times;
      std::vector<double> reuse_times;
      base_times.reserve(reps);
      reuse_times.reserve(reps);

      for (int r = 0; r < reps; ++r) {
        if (r % 2 == 0) {
          const double t0 = now_ms();
          littlebit::cpu::int4_matmul_bn(weights.data(), input.data(),
                                         out_base.data(), s.in_features,
                                         s.out_features, batch, ws, threads);
          base_times.push_back(now_ms() - t0);

          const double t1 = now_ms();
          int4_matmul_reuse(weights.data(), input.data(), out_reuse.data(),
                            s.in_features, s.out_features, batch, ws, threads);
          reuse_times.push_back(now_ms() - t1);
        } else {
          const double t1 = now_ms();
          int4_matmul_reuse(weights.data(), input.data(), out_reuse.data(),
                            s.in_features, s.out_features, batch, ws, threads);
          reuse_times.push_back(now_ms() - t1);

          const double t0 = now_ms();
          littlebit::cpu::int4_matmul_bn(weights.data(), input.data(),
                                         out_base.data(), s.in_features,
                                         s.out_features, batch, ws, threads);
          base_times.push_back(now_ms() - t0);
        }
      }

      const double base_med = median(base_times);
      const double base_min = min_val(base_times);
      const double reuse_med = median(reuse_times);
      const double reuse_min = min_val(reuse_times);
      if (batch == 1) reuse_b1_med = reuse_med;
      const double ms_per_tok = reuse_med / static_cast<double>(batch);
      const double eff = (batch * reuse_b1_med) / reuse_med;
      const double speedup = base_med / reuse_med;

      std::printf("%s,%d,%d,%.2f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2fx,%.2fx\n",
                  s.name, s.in_features, s.out_features, weight_mib, batch,
                  base_med, base_min, reuse_med, reuse_min, ms_per_tok, eff,
                  speedup);
      std::fflush(stdout);
    }
  }
}

struct LayerTimings {
  double total_ms = 0.0;
  double matmul_ms = 0.0;
  double other_ms = 0.0;
};

template <typename MatmulFn>
LayerTimings run_multiseq_layer_step(const LayerDims& dims,
                                     const LayerWeights& weights,
                                     std::vector<KVCache>& caches,
                                     const std::vector<int>& positions,
                                     float* hidden, int batch,
                                     const float* inv_freq,
                                     MatmulWorkspace& ws,
                                     LayerBuffers& buffers, float* probs,
                                     int threads, MatmulFn matmul_fn) {
  const int H = dims.hidden;
  const int QD = dims.q_dim();
  const int KD = dims.kv_dim();
  const int I = dims.inter;
  constexpr float kEps = 1e-6f;

  buffers.ensure(dims, batch);

  double matmul_ms = 0.0;
  const double t_start = now_ms();

  for (int t = 0; t < batch; ++t) {
    littlebit::cpu::rms_norm(hidden + static_cast<size_t>(t) * H,
                             weights.input_norm,
                             buffers.normed.data() + static_cast<size_t>(t) * H,
                             H, kEps);
  }

  {
    const double tm = now_ms();
    matmul_fn(weights.q_proj, buffers.normed.data(), buffers.q.data(), H, QD,
              batch, ws, threads);
    matmul_fn(weights.k_proj, buffers.normed.data(), buffers.k.data(), H, KD,
              batch, ws, threads);
    matmul_fn(weights.v_proj, buffers.normed.data(), buffers.v.data(), H, KD,
              batch, ws, threads);
    matmul_ms += now_ms() - tm;
  }

  // Independent KV cache per sequence (simulates continuous-batching decode).
  for (int t = 0; t < batch; ++t) {
    float* qt = buffers.q.data() + static_cast<size_t>(t) * QD;
    float* kt = buffers.k.data() + static_cast<size_t>(t) * KD;
    float* vt = buffers.v.data() + static_cast<size_t>(t) * KD;
    const int pos = positions[t];

    for (int i = 0; i < QD; ++i) qt[i] += weights.q_bias[i];
    for (int i = 0; i < KD; ++i) {
      kt[i] += weights.k_bias[i];
      vt[i] += weights.v_bias[i];
    }

    littlebit::cpu::apply_rope(qt, dims.q_heads, dims.head_dim, pos, inv_freq);
    littlebit::cpu::apply_rope(kt, dims.kv_heads, dims.head_dim, pos, inv_freq);

    for (int kh = 0; kh < dims.kv_heads; ++kh) {
      caches[t].append(kh, pos, kt + static_cast<size_t>(kh) * dims.head_dim,
                       vt + static_cast<size_t>(kh) * dims.head_dim);
    }

    littlebit::cpu::attention_single(
        caches[t], qt, buffers.attn.data() + static_cast<size_t>(t) * QD, pos,
        dims.q_heads, dims.kv_heads, dims.head_dim, probs);
  }

  {
    const double tm = now_ms();
    matmul_fn(weights.o_proj, buffers.attn.data(), buffers.o.data(), H, H,
              batch, ws, threads);
    matmul_ms += now_ms() - tm;
  }
  for (int i = 0; i < batch * H; ++i) hidden[i] += buffers.o[i];

  for (int t = 0; t < batch; ++t) {
    littlebit::cpu::rms_norm(hidden + static_cast<size_t>(t) * H,
                             weights.post_norm,
                             buffers.normed.data() + static_cast<size_t>(t) * H,
                             H, kEps);
  }

  {
    const double tm = now_ms();
    matmul_fn(weights.gate_proj, buffers.normed.data(), buffers.gate.data(), H,
              I, batch, ws, threads);
    matmul_fn(weights.up_proj, buffers.normed.data(), buffers.up.data(), H, I,
              batch, ws, threads);
    matmul_ms += now_ms() - tm;
  }
  littlebit::cpu::silu_mul_inplace(buffers.gate.data(), buffers.up.data(),
                                   batch * I);
  {
    const double tm = now_ms();
    matmul_fn(weights.down_proj, buffers.gate.data(), buffers.mlp.data(), I, H,
              batch, ws, threads);
    matmul_ms += now_ms() - tm;
  }
  for (int i = 0; i < batch * H; ++i) hidden[i] += buffers.mlp[i];

  const double total_ms = now_ms() - t_start;
  return {total_ms, matmul_ms, total_ms - matmul_ms};
}

void run_layer_sweep(int threads, int reps, int kv_pos) {
  LayerDims dims;
  dims.hidden = 3584;
  dims.inter = 18944;
  dims.q_heads = 28;
  dims.kv_heads = 4;
  dims.head_dim = 128;
  constexpr int kMaxPos = 512;
  constexpr int kMaxBatch = 16;
  constexpr int kBatches[] = {1, 2, 4, 8, 16};

  std::mt19937 rng(2026121301);
  auto alloc_blocks = [&](int in_f, int out_f) {
    std::vector<Block> w(static_cast<size_t>(out_f) * (in_f / kQuantBlockSize));
    fill_random_blocks(w, rng);
    return w;
  };
  std::vector<Block> q_w = alloc_blocks(dims.hidden, dims.q_dim());
  std::vector<Block> k_w = alloc_blocks(dims.hidden, dims.kv_dim());
  std::vector<Block> v_w = alloc_blocks(dims.hidden, dims.kv_dim());
  std::vector<Block> o_w = alloc_blocks(dims.hidden, dims.hidden);
  std::vector<Block> gate_w = alloc_blocks(dims.hidden, dims.inter);
  std::vector<Block> up_w = alloc_blocks(dims.hidden, dims.inter);
  std::vector<Block> down_w = alloc_blocks(dims.inter, dims.hidden);

  std::vector<float> input_norm(dims.hidden, 1.0f);
  std::vector<float> post_norm(dims.hidden, 1.0f);
  std::vector<float> q_bias(dims.q_dim(), 0.0f);
  std::vector<float> k_bias(dims.kv_dim(), 0.0f);
  std::vector<float> v_bias(dims.kv_dim(), 0.0f);
  fill_random_floats(q_bias, rng, -0.05f, 0.05f);
  fill_random_floats(k_bias, rng, -0.05f, 0.05f);
  fill_random_floats(v_bias, rng, -0.05f, 0.05f);

  LayerWeights weights;
  weights.q_proj = q_w.data();
  weights.k_proj = k_w.data();
  weights.v_proj = v_w.data();
  weights.o_proj = o_w.data();
  weights.gate_proj = gate_w.data();
  weights.up_proj = up_w.data();
  weights.down_proj = down_w.data();
  weights.input_norm = input_norm.data();
  weights.post_norm = post_norm.data();
  weights.q_bias = q_bias.data();
  weights.k_bias = k_bias.data();
  weights.v_bias = v_bias.data();

  const double layer_mib =
      static_cast<double>((q_w.size() + k_w.size() + v_w.size() + o_w.size() +
                           gate_w.size() + up_w.size() + down_w.size()) *
                          sizeof(Block)) /
      1048576.0;

  std::vector<float> inv_freq =
      littlebit::cpu::build_inv_freq(1000000.0f, dims.head_dim);
  std::vector<KVCache> caches;
  caches.reserve(kMaxBatch);
  for (int t = 0; t < kMaxBatch; ++t) {
    caches.emplace_back(dims.kv_heads, kMaxPos, dims.head_dim);
    fill_random_floats(caches.back().k, rng, -0.2f, 0.2f);
    fill_random_floats(caches.back().v, rng, -0.2f, 0.2f);
  }
  std::vector<int> positions(kMaxBatch, kv_pos);
  std::vector<float> hidden_init(static_cast<size_t>(kMaxBatch) * dims.hidden);
  fill_random_floats(hidden_init, rng, -0.5f, 0.5f);

  MatmulWorkspace ws;
  ws.ensure(kMaxBatch, dims.inter);
  LayerBuffers buffers;
  buffers.ensure(dims, kMaxBatch);
  std::vector<float> probs(kMaxPos, 0.0f);

  std::printf(
      "\n=== 7B SINGLE-LAYER MULTI-SEQ DECODE SWEEP (weight_mib=%.2f kv_pos=%d "
      "threads=%d reps=%d) ===\n",
      layer_mib, kv_pos, threads, reps);
  std::printf(
      "batch,base_total_ms,reuse_total_ms,reuse_matmul_ms,reuse_other_ms,"
      "reuse_ms_per_tok,reuse_eff_vs_b1,proj_28L_agg_tok_s,proj_28L_per_seq_"
      "tok_s\n");

  double reuse_b1_total = 0.0;

  for (int batch : kBatches) {
    const size_t n_hid = static_cast<size_t>(batch) * dims.hidden;
    std::vector<float> h_base(hidden_init.begin(), hidden_init.begin() + n_hid);
    std::vector<float> h_reuse(h_base);

    // Warmup + parity check.
    run_multiseq_layer_step(dims, weights, caches, positions, h_base.data(),
                            batch, inv_freq.data(), ws, buffers, probs.data(),
                            threads, littlebit::cpu::int4_matmul_bn);
    run_multiseq_layer_step(dims, weights, caches, positions, h_reuse.data(),
                            batch, inv_freq.data(), ws, buffers, probs.data(),
                            threads, int4_matmul_reuse);
    char label[64];
    std::snprintf(label, sizeof(label), "layer_b%d", batch);
    check_parity(h_base, h_reuse, label);

    std::vector<double> base_total, reuse_total, reuse_mm, reuse_other;
    base_total.reserve(reps);
    reuse_total.reserve(reps);
    reuse_mm.reserve(reps);
    reuse_other.reserve(reps);

    for (int r = 0; r < reps; ++r) {
      std::memcpy(h_base.data(), hidden_init.data(), n_hid * sizeof(float));
      std::memcpy(h_reuse.data(), hidden_init.data(), n_hid * sizeof(float));
      if (r % 2 == 0) {
        auto tb = run_multiseq_layer_step(
            dims, weights, caches, positions, h_base.data(), batch,
            inv_freq.data(), ws, buffers, probs.data(), threads,
            littlebit::cpu::int4_matmul_bn);
        auto tr = run_multiseq_layer_step(
            dims, weights, caches, positions, h_reuse.data(), batch,
            inv_freq.data(), ws, buffers, probs.data(), threads,
            int4_matmul_reuse);
        base_total.push_back(tb.total_ms);
        reuse_total.push_back(tr.total_ms);
        reuse_mm.push_back(tr.matmul_ms);
        reuse_other.push_back(tr.other_ms);
      } else {
        auto tr = run_multiseq_layer_step(
            dims, weights, caches, positions, h_reuse.data(), batch,
            inv_freq.data(), ws, buffers, probs.data(), threads,
            int4_matmul_reuse);
        auto tb = run_multiseq_layer_step(
            dims, weights, caches, positions, h_base.data(), batch,
            inv_freq.data(), ws, buffers, probs.data(), threads,
            littlebit::cpu::int4_matmul_bn);
        base_total.push_back(tb.total_ms);
        reuse_total.push_back(tr.total_ms);
        reuse_mm.push_back(tr.matmul_ms);
        reuse_other.push_back(tr.other_ms);
      }
    }

    const double b_med = median(base_total);
    const double r_med = median(reuse_total);
    const double r_mm = median(reuse_mm);
    const double r_oth = median(reuse_other);
    if (batch == 1) reuse_b1_total = r_med;
    const double ms_per_tok = r_med / static_cast<double>(batch);
    const double eff = (batch * reuse_b1_total) / r_med;
    // Single-layer projection only (excludes embeddings, LM head, network).
    const double proj_28l_agg = (1000.0 * batch) / (r_med * 28.0);
    const double proj_28l_seq = 1000.0 / (r_med * 28.0);

    std::printf("%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2fx,%.3f,%.3f\n", batch, b_med,
                r_med, r_mm, r_oth, ms_per_tok, eff, proj_28l_agg,
                proj_28l_seq);
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int threads = 4;
  int reps = 7;
  int kv_pos = 128;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      threads = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
      reps = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--kv-pos") == 0 && i + 1 < argc) {
      kv_pos = std::atoi(argv[++i]);
    }
  }

#ifdef LITTLEBIT_BENCH_HAVE_NEON
  std::printf("KERNEL neon_reuse_enabled=1 threads=%d reps=%d kv_pos=%d\n",
              threads, reps, kv_pos);
#else
  std::printf("KERNEL neon_reuse_enabled=0 (non-NEON host) threads=%d reps=%d "
              "kv_pos=%d\n",
              threads, reps, kv_pos);
#endif

  run_parity_suite(threads);
  run_matmul_sweep(threads, reps);
  run_layer_sweep(threads, reps, kv_pos);
  std::printf("\nDONE\n");
  return 0;
}

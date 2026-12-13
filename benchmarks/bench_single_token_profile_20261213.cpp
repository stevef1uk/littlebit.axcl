// Single-token (batch=1) INT4 kernel & per-operation profiler for Pi 5.
// Measures:
//   1. Hardware sequential DRAM read bandwidth ceiling (1, 2, 4 threads).
//   2. Current int4_matmul_bn (batch=1) vs 4-row vectorized NEON matvec
//      (shared activation loads + vpaddq_s32 + vfmaq_f32 + prefetch) on 7B
//      and 14B projection shapes, with strict numerical parity checks.
//   3. Complete per-op breakdown of one 7B and one 14B decode token
//      (rms_norm, q/k/v_proj, rope+kv, attention, o_proj, gate/up/down_proj,
//       silu_mul, lm_head) at kv_pos = 128 and 512.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "backends/arm_cpu/matmul.h"
#include "backends/arm_cpu/ops.h"
#include "backends/arm_cpu/transformer.h"
#include "common/quantization/quant_block.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_PROF_NEON 1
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
  if (v.empty()) return 0.0;
  const size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void fill_blocks(std::vector<Block>& w, std::mt19937& rng) {
  for (Block& b : w) {
    b.scale = 0.001f + static_cast<float>(rng() % 1000) * 0.00001f;
    for (uint8_t& q : b.q) q = static_cast<uint8_t>(rng());
  }
}

void fill_floats(std::vector<float>& v, std::mt19937& rng, float lo = -0.5f,
                 float hi = 0.5f) {
  std::uniform_real_distribution<float> d(lo, hi);
  for (float& x : v) x = d(rng);
}

// Pure sequential read bandwidth ceiling over `bytes` using NEON vld1q_u8.
void bench_dram_ceiling(size_t mib, int reps) {
  const size_t bytes = mib * 1024ull * 1024ull;
  std::vector<uint8_t> buf(bytes, 1);
  std::printf("\n=== DRAM READ BANDWIDTH CEILING (%zu MiB) ===\n", mib);
  for (int threads : {1, 2, 4}) {
    std::vector<double> times;
    volatile uint64_t sink = 0;
    for (int r = 0; r < reps + 1; ++r) {
      const double t0 = now_ms();
      uint64_t total = 0;
#pragma omp parallel reduction(+ : total) num_threads(threads)
      {
#ifdef LITTLEBIT_PROF_NEON
        uint64x2_t acc0 = vdupq_n_u64(0);
        uint64x2_t acc1 = vdupq_n_u64(0);
        uint64x2_t acc2 = vdupq_n_u64(0);
        uint64x2_t acc3 = vdupq_n_u64(0);
        const size_t n64 = bytes / 64;
#pragma omp for schedule(static)
        for (size_t i = 0; i < n64; ++i) {
          const uint8_t* p = buf.data() + i * 64;
          acc0 = vaddq_u64(acc0, vreinterpretq_u64_u8(vld1q_u8(p)));
          acc1 = vaddq_u64(acc1, vreinterpretq_u64_u8(vld1q_u8(p + 16)));
          acc2 = vaddq_u64(acc2, vreinterpretq_u64_u8(vld1q_u8(p + 32)));
          acc3 = vaddq_u64(acc3, vreinterpretq_u64_u8(vld1q_u8(p + 48)));
        }
        uint64x2_t s = vaddq_u64(vaddq_u64(acc0, acc1), vaddq_u64(acc2, acc3));
        total += vgetq_lane_u64(s, 0) + vgetq_lane_u64(s, 1);
#else
        const size_t n8 = bytes / 8;
        const uint64_t* p = reinterpret_cast<const uint64_t*>(buf.data());
#pragma omp for schedule(static)
        for (size_t i = 0; i < n8; ++i) total += p[i];
#endif
      }
      sink += total;
      const double dt = now_ms() - t0;
      if (r > 0) times.push_back(dt);
    }
    const double med = median(times);
    const double gbps = (static_cast<double>(bytes) / 1e9) / (med / 1e3);
    std::printf("DRAM_READ threads=%d med_ms=%.3f bw_gbps=%.2f\n", threads, med,
                gbps);
  }
}

// Experimental 4-row vectorized NEON INT4 matvec (batch=1):
// - Shares xlo/xhi/xscale loads across 4 output rows.
// - Replaces 4x vaddvq_s32 + scalar FMA with vpaddq_s32 + vcvtq_f32_s32 +
//   vfmaq_f32 across the 4 rows.
// - Prefetches next weight blocks.
void int4_matvec_neon_4row(const Block* weights, const float* input,
                           float* output, int in_features, int out_features,
                           MatmulWorkspace& ws, int threads) {
#ifdef LITTLEBIT_PROF_NEON
  const int blocks = in_features / kQuantBlockSize;
  ws.ensure(1, in_features);
  quantize_row_int8(input, ws.qx.data(), ws.act_scales.data(), in_features);

  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);
  const int8_t* xq = ws.qx.data();
  const float* xs = ws.act_scales.data();

  const int out4 = out_features & ~3;
#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out4; o += 4) {
    const Block* w0 = weights + static_cast<size_t>(o + 0) * blocks;
    const Block* w1 = weights + static_cast<size_t>(o + 1) * blocks;
    const Block* w2 = weights + static_cast<size_t>(o + 2) * blocks;
    const Block* w3 = weights + static_cast<size_t>(o + 3) * blocks;

    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < blocks; ++b) {
      if (b + 4 < blocks) {
        __builtin_prefetch(&w0[b + 4], 0, 0);
        __builtin_prefetch(&w1[b + 4], 0, 0);
        __builtin_prefetch(&w2[b + 4], 0, 0);
        __builtin_prefetch(&w3[b + 4], 0, 0);
      }
      const int8_t* xb = xq + static_cast<size_t>(b) * kQuantBlockSize;
      const int8x16_t xlo = vld1q_s8(xb);
      const int8x16_t xhi = vld1q_s8(xb + 16);

      const uint8x16_t p0 = vld1q_u8(w0[b].q);
      const uint8x16_t p1 = vld1q_u8(w1[b].q);
      const uint8x16_t p2 = vld1q_u8(w2[b].q);
      const uint8x16_t p3 = vld1q_u8(w3[b].q);

      int32x4_t d0 = vdotq_s32(vdupq_n_s32(0),
                               vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask)), off), xlo);
      d0 = vdotq_s32(d0, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), off), xhi);

      int32x4_t d1 = vdotq_s32(vdupq_n_s32(0),
                               vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask)), off), xlo);
      d1 = vdotq_s32(d1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), off), xhi);

      int32x4_t d2 = vdotq_s32(vdupq_n_s32(0),
                               vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask)), off), xlo);
      d2 = vdotq_s32(d2, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), off), xhi);

      int32x4_t d3 = vdotq_s32(vdupq_n_s32(0),
                               vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask)), off), xlo);
      d3 = vdotq_s32(d3, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), off), xhi);

      // Pairwise horizontal sum of 4 rows into one int32x4_t.
      int32x4_t s01 = vpaddq_s32(d0, d1);
      int32x4_t s23 = vpaddq_s32(d2, d3);
      int32x4_t sums = vpaddq_s32(s01, s23);

      const float sc[4] = {w0[b].scale, w1[b].scale, w2[b].scale, w3[b].scale};
      float32x4_t wsc = vld1q_f32(sc);
      float32x4_t scale = vmulq_n_f32(wsc, xs[b]);
      acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), scale);
    }
    vst1q_f32(output + o, acc);
  }
  for (int o = out4; o < out_features; ++o) {
    littlebit::cpu::int4_matmul_bn(weights + static_cast<size_t>(o) * blocks,
                                   input, output + o, in_features, 1, 1, ws, 1);
  }
#else
  littlebit::cpu::int4_matmul_bn(weights, input, output, in_features,
                                 out_features, 1, ws, threads);
#endif
}

void bench_matvec_shapes(int reps) {
  struct Shape {
    const char* name;
    int in_f;
    int out_f;
  };
  const Shape shapes[] = {
      {"7b_q_o", 3584, 3584},
      {"7b_gate_up", 3584, 18944},
      {"7b_down", 18944, 3584},
      {"7b_lm_head", 3584, 152064},
      {"14b_q_o", 5120, 5120},
      {"14b_gate_up", 5120, 13824},
      {"14b_down", 13824, 5120},
      {"14b_lm_head", 5120, 152064},
  };

  std::printf("\n=== BATCH=1 MATVEC KERNEL COMPARISON (threads=4 reps=%d) ===\n", reps);
  std::printf("shape,weight_mib,base_ms,base_gbps,neon4row_ms,neon4row_gbps,speedup,max_abs\n");

  for (const auto& s : shapes) {
    const int blocks = s.in_f / kQuantBlockSize;
    std::mt19937 rng(20261213 + s.in_f + s.out_f);
    std::vector<Block> w(static_cast<size_t>(s.out_f) * blocks);
    fill_blocks(w, rng);
    const double bytes = static_cast<double>(w.size() * sizeof(Block));
    std::vector<float> in(s.in_f);
    fill_floats(in, rng);
    std::vector<float> out_b(s.out_f), out_4(s.out_f);
    MatmulWorkspace ws;
    ws.ensure(1, s.in_f);

    // Warmup + parity check.
    littlebit::cpu::int4_matmul_bn(w.data(), in.data(), out_b.data(), s.in_f,
                                   s.out_f, 1, ws, 4);
    int4_matvec_neon_4row(w.data(), in.data(), out_4.data(), s.in_f, s.out_f,
                          ws, 4);
    float max_abs = 0.0f;
    for (int i = 0; i < s.out_f; ++i) {
      max_abs = std::max(max_abs, std::abs(out_b[i] - out_4[i]));
    }
    if (max_abs > 1e-4f) {
      std::fprintf(stderr, "PARITY FAIL %s max_abs=%.9g\n", s.name, max_abs);
      std::exit(1);
    }

    std::vector<double> tb, t4;
    for (int r = 0; r < reps; ++r) {
      if (r % 2 == 0) {
        double t0 = now_ms();
        littlebit::cpu::int4_matmul_bn(w.data(), in.data(), out_b.data(), s.in_f,
                                       s.out_f, 1, ws, 4);
        tb.push_back(now_ms() - t0);
        t0 = now_ms();
        int4_matvec_neon_4row(w.data(), in.data(), out_4.data(), s.in_f, s.out_f,
                              ws, 4);
        t4.push_back(now_ms() - t0);
      } else {
        double t0 = now_ms();
        int4_matvec_neon_4row(w.data(), in.data(), out_4.data(), s.in_f, s.out_f,
                              ws, 4);
        t4.push_back(now_ms() - t0);
        t0 = now_ms();
        littlebit::cpu::int4_matmul_bn(w.data(), in.data(), out_b.data(), s.in_f,
                                       s.out_f, 1, ws, 4);
        tb.push_back(now_ms() - t0);
      }
    }
    const double mb = median(tb);
    const double m4 = median(t4);
    std::printf("%s,%.2f,%.3f,%.2f,%.3f,%.2f,%.2fx,%.2e\n", s.name,
                bytes / 1048576.0, mb, (bytes / 1e9) / (mb / 1e3), m4,
                (bytes / 1e9) / (m4 / 1e3), mb / m4, max_abs);
    std::fflush(stdout);
  }
}

void profile_layer(const char* label, LayerDims dims, int total_layers,
                   int kv_pos, int reps) {
  std::mt19937 rng(20261213 + dims.hidden + kv_pos);
  auto mk = [&](int in_f, int out_f) {
    std::vector<Block> w(static_cast<size_t>(out_f) * (in_f / kQuantBlockSize));
    fill_blocks(w, rng);
    return w;
  };
  auto q_w = mk(dims.hidden, dims.q_dim());
  auto k_w = mk(dims.hidden, dims.kv_dim());
  auto v_w = mk(dims.hidden, dims.kv_dim());
  auto o_w = mk(dims.hidden, dims.hidden);
  auto gate_w = mk(dims.hidden, dims.inter);
  auto up_w = mk(dims.hidden, dims.inter);
  auto down_w = mk(dims.inter, dims.hidden);

  std::vector<float> in_n(dims.hidden, 1.0f), post_n(dims.hidden, 1.0f);
  std::vector<float> qb(dims.q_dim(), 0.01f), kb(dims.kv_dim(), 0.01f),
      vb(dims.kv_dim(), 0.01f);
  std::vector<float> hidden(dims.hidden);
  fill_floats(hidden, rng);
  std::vector<float> inv_freq =
      littlebit::cpu::build_inv_freq(1000000.0f, dims.head_dim);
  KVCache cache(dims.kv_heads, 1024, dims.head_dim);
  fill_floats(cache.k, rng, -0.2f, 0.2f);
  fill_floats(cache.v, rng, -0.2f, 0.2f);

  MatmulWorkspace ws;
  ws.ensure(1, std::max(dims.inter, dims.hidden));
  LayerBuffers buf;
  buf.ensure(dims, 1);
  std::vector<float> probs(1024, 0.0f);

  std::vector<double> t_norm, t_qkv, t_rope_kv, t_attn, t_o, t_gate_up, t_silu,
      t_down, t_total;
  const int H = dims.hidden, QD = dims.q_dim(), KD = dims.kv_dim(), I = dims.inter;

  for (int r = 0; r < reps + 1; ++r) {
    double s0 = now_ms();
    double t0 = s0;
    littlebit::cpu::rms_norm(hidden.data(), in_n.data(), buf.normed.data(), H);
    double n1 = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::int4_matmul_bn(q_w.data(), buf.normed.data(), buf.q.data(), H, QD, 1, ws, 4);
    littlebit::cpu::int4_matmul_bn(k_w.data(), buf.normed.data(), buf.k.data(), H, KD, 1, ws, 4);
    littlebit::cpu::int4_matmul_bn(v_w.data(), buf.normed.data(), buf.v.data(), H, KD, 1, ws, 4);
    double qkv = now_ms() - t0;

    t0 = now_ms();
    for (int i = 0; i < QD; ++i) buf.q[i] += qb[i];
    for (int i = 0; i < KD; ++i) { buf.k[i] += kb[i]; buf.v[i] += vb[i]; }
    littlebit::cpu::apply_rope(buf.q.data(), dims.q_heads, dims.head_dim, kv_pos, inv_freq.data());
    littlebit::cpu::apply_rope(buf.k.data(), dims.kv_heads, dims.head_dim, kv_pos, inv_freq.data());
    for (int kh = 0; kh < dims.kv_heads; ++kh) {
      cache.append(kh, kv_pos, buf.k.data() + kh * dims.head_dim,
                   buf.v.data() + kh * dims.head_dim);
    }
    double rkv = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::attention_single(cache, buf.q.data(), buf.attn.data(), kv_pos,
                                     dims.q_heads, dims.kv_heads, dims.head_dim, probs.data());
    double attn = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::int4_matmul_bn(o_w.data(), buf.attn.data(), buf.o.data(), H, H, 1, ws, 4);
    for (int i = 0; i < H; ++i) hidden[i] += buf.o[i];
    double op = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::rms_norm(hidden.data(), post_n.data(), buf.normed.data(), H);
    double n2 = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::int4_matmul_bn(gate_w.data(), buf.normed.data(), buf.gate.data(), H, I, 1, ws, 4);
    littlebit::cpu::int4_matmul_bn(up_w.data(), buf.normed.data(), buf.up.data(), H, I, 1, ws, 4);
    double gu = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::silu_mul_inplace(buf.gate.data(), buf.up.data(), I);
    double sl = now_ms() - t0;

    t0 = now_ms();
    littlebit::cpu::int4_matmul_bn(down_w.data(), buf.gate.data(), buf.mlp.data(), I, H, 1, ws, 4);
    for (int i = 0; i < H; ++i) hidden[i] += buf.mlp[i];
    double dn = now_ms() - t0;

    double tot = now_ms() - s0;
    if (r > 0) {
      t_norm.push_back(n1 + n2);
      t_qkv.push_back(qkv);
      t_rope_kv.push_back(rkv);
      t_attn.push_back(attn);
      t_o.push_back(op);
      t_gate_up.push_back(gu);
      t_silu.push_back(sl);
      t_down.push_back(dn);
      t_total.push_back(tot);
    }
  }

  const double mtot = median(t_total);
  std::printf(
      "LAYER_PROF %s kv_pos=%d total=%.3fms | norms=%.3f qkv=%.3f rope_kv=%.3f "
      "attn=%.3f o=%.3f gate_up=%.3f silu=%.3f down=%.3f | proj_%dL_ms=%.1f "
      "(%.2f tok/s excl head)\n",
      label, kv_pos, mtot, median(t_norm), median(t_qkv), median(t_rope_kv),
      median(t_attn), median(t_o), median(t_gate_up), median(t_silu),
      median(t_down), total_layers, mtot * total_layers,
      1000.0 / (mtot * total_layers));
}

}  // namespace

int main() {
  bench_dram_ceiling(48, 7);
  bench_matvec_shapes(7);
  std::printf("\n=== SINGLE-TOKEN PER-OP LAYER BREAKDOWN (threads=4) ===\n");
  profile_layer("7B", {3584, 18944, 28, 4, 128}, 28, 128, 7);
  profile_layer("7B", {3584, 18944, 28, 4, 128}, 28, 512, 7);
  profile_layer("14B", {5120, 13824, 40, 8, 128}, 48, 128, 7);
  profile_layer("14B", {5120, 13824, 40, 8, 128}, 48, 512, 7);
  std::printf("\nDONE\n");
  return 0;
}

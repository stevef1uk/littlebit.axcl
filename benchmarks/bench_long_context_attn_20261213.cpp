// Standalone microbenchmark: single-layer attention scaling at 512, 2K, 4K, 8K
// context on Raspberry Pi 5 (Cortex-A76, 4 threads) for 7B TP-4 and 14B TP-4.
// Compares:
//   1) Current scalar single-threaded FP32 attention_single (ops.cpp)
//   2) NEON + OpenMP FP32 attention (vfmaq_f32 + parallel over query heads)
//   3) NEON + OpenMP FP16 KV-cache attention (vcvt_f32_f16 + parallel over heads)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "backends/arm_cpu/ops.h"

#if defined(__aarch64__) && !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_ATTN_NEON 1
#endif

namespace {

using littlebit::cpu::KVCache;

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

#ifdef LITTLEBIT_ATTN_NEON
inline float dot_f32_neon(const float* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  for (int i = 0; i < n; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

inline void axpy_f32_neon(float* out, const float* v, float w, int n) {
  const float32x4_t vw = vdupq_n_f32(w);
  for (int i = 0; i < n; i += 16) {
    vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vld1q_f32(v + i), vw));
    vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4), vld1q_f32(v + i + 4), vw));
    vst1q_f32(out + i + 8, vfmaq_f32(vld1q_f32(out + i + 8), vld1q_f32(v + i + 8), vw));
    vst1q_f32(out + i + 12, vfmaq_f32(vld1q_f32(out + i + 12), vld1q_f32(v + i + 12), vw));
  }
}

inline float dot_f16_f32_neon(const __fp16* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  for (int i = 0; i < n; i += 16) {
    float16x8_t h0 = vld1q_f16(a + i);
    float16x8_t h1 = vld1q_f16(a + i + 8);
    s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(h0)), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vcvt_f32_f16(vget_high_f16(h0)), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vcvt_f32_f16(vget_low_f16(h1)), vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vcvt_f32_f16(vget_high_f16(h1)), vld1q_f32(b + i + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

inline void axpy_f16_neon(float* out, const __fp16* v, float w, int n) {
  const float32x4_t vw = vdupq_n_f32(w);
  for (int i = 0; i < n; i += 16) {
    float16x8_t h0 = vld1q_f16(v + i);
    float16x8_t h1 = vld1q_f16(v + i + 8);
    vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vcvt_f32_f16(vget_low_f16(h0)), vw));
    vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4), vcvt_f32_f16(vget_high_f16(h0)), vw));
    vst1q_f32(out + i + 8, vfmaq_f32(vld1q_f32(out + i + 8), vcvt_f32_f16(vget_low_f16(h1)), vw));
    vst1q_f32(out + i + 12, vfmaq_f32(vld1q_f32(out + i + 12), vcvt_f32_f16(vget_high_f16(h1)), vw));
  }
}
#endif

void attention_neon_f32(const KVCache& cache, const float* q, float* out,
                        int pos_t, int q_heads, int kv_heads, int head_dim,
                        std::vector<float>& probs_all, int threads) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int len = pos_t + 1;
  const int q_per_kv = q_heads / kv_heads;
  const size_t stride = static_cast<size_t>(cache.max_pos);
  if (probs_all.size() < static_cast<size_t>(q_heads) * stride) {
    probs_all.resize(static_cast<size_t>(q_heads) * stride);
  }

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int qh = 0; qh < q_heads; ++qh) {
    const int kh = qh / q_per_kv;
    const float* qh_ptr = q + static_cast<size_t>(qh) * head_dim;
    float* probs = probs_all.data() + static_cast<size_t>(qh) * stride;

    float max_s = -INFINITY;
    for (int p = 0; p < len; ++p) {
      const float* kp = cache.key(kh, p);
#ifdef LITTLEBIT_ATTN_NEON
      const float acc = dot_f32_neon(kp, qh_ptr, head_dim);
#else
      float acc = 0.0f;
      for (int d = 0; d < head_dim; ++d) acc += kp[d] * qh_ptr[d];
#endif
      const float s = acc * scale;
      probs[p] = s;
      if (s > max_s) max_s = s;
    }

    float sum_e = 0.0f;
    for (int p = 0; p < len; ++p) {
      const float e = std::exp(probs[p] - max_s);
      probs[p] = e;
      sum_e += e;
    }
    const float inv_sum = 1.0f / sum_e;

    float* oh_ptr = out + static_cast<size_t>(qh) * head_dim;
    std::fill(oh_ptr, oh_ptr + head_dim, 0.0f);
    for (int p = 0; p < len; ++p) {
      const float w = probs[p] * inv_sum;
      const float* vp = cache.value(kh, p);
#ifdef LITTLEBIT_ATTN_NEON
      axpy_f32_neon(oh_ptr, vp, w, head_dim);
#else
      for (int d = 0; d < head_dim; ++d) oh_ptr[d] += w * vp[d];
#endif
    }
  }
}

#ifdef LITTLEBIT_ATTN_NEON
struct KVCacheF16 {
  int kv_heads = 0, max_pos = 0, head_dim = 0;
  std::vector<__fp16> k, v;
  KVCacheF16(int kh, int mp, int hd)
      : kv_heads(kh), max_pos(mp), head_dim(hd),
        k(static_cast<size_t>(kh) * mp * hd),
        v(static_cast<size_t>(kh) * mp * hd) {}
  const __fp16* key(int kh, int p) const {
    return k.data() + (static_cast<size_t>(kh) * max_pos + p) * head_dim;
  }
  const __fp16* value(int kh, int p) const {
    return v.data() + (static_cast<size_t>(kh) * max_pos + p) * head_dim;
  }
};

void attention_neon_f16(const KVCacheF16& cache, const float* q, float* out,
                        int pos_t, int q_heads, int kv_heads, int head_dim,
                        std::vector<float>& probs_all, int threads) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int len = pos_t + 1;
  const int q_per_kv = q_heads / kv_heads;
  const size_t stride = static_cast<size_t>(cache.max_pos);
  if (probs_all.size() < static_cast<size_t>(q_heads) * stride) {
    probs_all.resize(static_cast<size_t>(q_heads) * stride);
  }

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int qh = 0; qh < q_heads; ++qh) {
    const int kh = qh / q_per_kv;
    const float* qh_ptr = q + static_cast<size_t>(qh) * head_dim;
    float* probs = probs_all.data() + static_cast<size_t>(qh) * stride;

    float max_s = -INFINITY;
    for (int p = 0; p < len; ++p) {
      const float s = dot_f16_f32_neon(cache.key(kh, p), qh_ptr, head_dim) * scale;
      probs[p] = s;
      if (s > max_s) max_s = s;
    }

    float sum_e = 0.0f;
    for (int p = 0; p < len; ++p) {
      const float e = std::exp(probs[p] - max_s);
      probs[p] = e;
      sum_e += e;
    }
    const float inv_sum = 1.0f / sum_e;

    float* oh_ptr = out + static_cast<size_t>(qh) * head_dim;
    std::fill(oh_ptr, oh_ptr + head_dim, 0.0f);
    for (int p = 0; p < len; ++p) {
      axpy_f16_neon(oh_ptr, cache.value(kh, p), probs[p] * inv_sum, head_dim);
    }
  }
}
#endif

void bench_config(const char* name, int q_heads, int kv_heads, int layers) {
  constexpr int kMaxPos = 8192;
  constexpr int kHD = 128;
  constexpr int kThreads = 4;
  constexpr int kReps = 9;

  std::mt19937 rng(20261213 + q_heads);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  KVCache c32(kv_heads, kMaxPos, kHD);
  for (float& x : c32.k) x = dist(rng);
  for (float& x : c32.v) x = dist(rng);

#ifdef LITTLEBIT_ATTN_NEON
  KVCacheF16 c16(kv_heads, kMaxPos, kHD);
  for (size_t i = 0; i < c32.k.size(); ++i) {
    c16.k[i] = static_cast<__fp16>(c32.k[i]);
    c16.v[i] = static_cast<__fp16>(c32.v[i]);
  }
#endif

  std::vector<float> q(static_cast<size_t>(q_heads) * kHD);
  for (float& x : q) x = dist(rng);
  std::vector<float> o_sc(q.size()), o_n32(q.size()), o_n16(q.size());
  std::vector<float> probs_sc(kMaxPos), probs_all;

  std::printf("\n=== %s (q_heads=%d kv_heads=%d layers=%d threads=%d) ===\n",
              name, q_heads, kv_heads, layers, kThreads);
  std::printf("kv_pos,scalar_ms,neon_f32_ms,neon_f16_ms,speedup_f32,speedup_f16,"
              "f32_max_abs,f16_max_abs,proj_all_layers_f16_ms\n");

  for (int pos : {511, 2047, 4095, 8191}) {
    // Warmup + parity.
    littlebit::cpu::attention_single(c32, q.data(), o_sc.data(), pos, q_heads, kv_heads, kHD, probs_sc.data());
    attention_neon_f32(c32, q.data(), o_n32.data(), pos, q_heads, kv_heads, kHD, probs_all, kThreads);
#ifdef LITTLEBIT_ATTN_NEON
    attention_neon_f16(c16, q.data(), o_n16.data(), pos, q_heads, kv_heads, kHD, probs_all, kThreads);
#endif
    float err32 = 0.0f, err16 = 0.0f;
    for (size_t i = 0; i < q.size(); ++i) {
      err32 = std::max(err32, std::abs(o_sc[i] - o_n32[i]));
      err16 = std::max(err16, std::abs(o_sc[i] - o_n16[i]));
    }

    std::vector<double> t_sc, t_32, t_16;
    for (int r = 0; r < kReps; ++r) {
      double t0 = now_ms();
      littlebit::cpu::attention_single(c32, q.data(), o_sc.data(), pos, q_heads, kv_heads, kHD, probs_sc.data());
      t_sc.push_back(now_ms() - t0);

      t0 = now_ms();
      attention_neon_f32(c32, q.data(), o_n32.data(), pos, q_heads, kv_heads, kHD, probs_all, kThreads);
      t_32.push_back(now_ms() - t0);

#ifdef LITTLEBIT_ATTN_NEON
      t0 = now_ms();
      attention_neon_f16(c16, q.data(), o_n16.data(), pos, q_heads, kv_heads, kHD, probs_all, kThreads);
      t_16.push_back(now_ms() - t0);
#endif
    }

    const double m_sc = median(t_sc);
    const double m_32 = median(t_32);
    const double m_16 = t_16.empty() ? m_32 : median(t_16);
    std::printf("%d,%.3f,%.3f,%.3f,%.2fx,%.2fx,%.2e,%.2e,%.1f\n",
                pos + 1, m_sc, m_32, m_16, m_sc / m_32, m_sc / m_16,
                err32, err16, m_16 * layers);
    std::fflush(stdout);
  }
}

}  // namespace

int main() {
  bench_config("7B_TP4_local", 7, 1, 28);
  bench_config("14B_TP4_local", 10, 2, 48);
  return 0;
}

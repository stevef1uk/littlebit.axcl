// Experiment 4: TP-4 Attention & KV-Cache Optimization Engine (isolated).
// Compares three KV-cache & attention implementations at 512, 2K, 4K, 8K contexts:
//   --kv-mode f16_base : existing FP16 KV + per-query-head NEON attention (correctness baseline)
//   --kv-mode f16_gqa  : FP16 KV + Flash-Decoding (split-KV across 4 threads) + GQA K/V reuse
//   --kv-mode q8_gqa   : INT8 symmetric KV + Flash-Decoding + GQA reuse + NEON SDOT (vdotq_s32)
//
// Supports both real request execution (--requests FILE) and fast context-depth
// decode profiling (--bench-ctx N --gen-tokens M) to measure exact per-token
// attention_ms, total decode_ms, and tok/s at 512 / 2048 / 4096 / 8192.

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__aarch64__) && !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_KVOPT_NEON 1
#endif

#include "backends/arm_cpu/layer_weights.h"
#include "backends/arm_cpu/model.h"
#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "backends/arm_cpu/ops.h"
#include "common/distributed/socket.h"
#include "common/quantization/quant_block.h"

namespace {

using littlebit::common::Block;
using littlebit::common::MatmulWorkspace;
using littlebit::cpu::MappedFile;
using littlebit::cpu::ModelConfig;
using littlebit::cpu::SeqTokenRef;
using littlebit::cpu::int4_matmul_reuse;
using littlebit::cpu::load_f32_vector;
using littlebit::cpu::model_config_from_name;
using littlebit::cpu::quantized_weight_bytes;
using littlebit::distributed::HostPort;
using littlebit::distributed::UniqueFd;
using littlebit::distributed::accept_tcp;
using littlebit::distributed::connect_tcp;
using littlebit::distributed::listen_tcp;
using littlebit::distributed::recv_all;
using littlebit::distributed::send_all;
using littlebit::distributed::set_timeouts;

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline float bf16_to_f32(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void set_low_latency(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  set_timeouts(fd, 120000, 120000);
}

class ButterflyComm {
 public:
  ButterflyComm(int rank, int world, const std::vector<HostPort>& peers,
                int base_port)
      : rank_(rank), world_(world) {
    const int steps = (world == 1) ? 0 : (world == 2 ? 1 : 2);
    fds_.resize(static_cast<size_t>(steps));
    for (int s = 0; s < steps; ++s) {
      const int peer = rank ^ (1 << s);
      const unsigned short port =
          static_cast<unsigned short>(base_port + s * 16 + std::min(rank, peer));
      if (rank < peer) {
        UniqueFd lfd(listen_tcp("0.0.0.0", port, 4));
        fds_[static_cast<size_t>(s)].reset(accept_tcp(lfd.get()));
      } else {
        fds_[static_cast<size_t>(s)].reset(
            connect_tcp(peers[static_cast<size_t>(peer)].host, port, 120, 100));
      }
      set_low_latency(fds_[static_cast<size_t>(s)].get());
    }
  }

  void all_reduce_sum_f32(float* buf, size_t n, std::vector<float>& scratch) {
    if (world_ == 1) return;
    scratch.resize(n);
    const size_t bytes = n * sizeof(float);
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, buf, bytes);
      recv_all(fd, scratch.data(), bytes);
      for (size_t i = 0; i < n; ++i) buf[i] += scratch[i];
    }
  }

  void broadcast_from_0(void* data, size_t bytes) {
    if (world_ == 1 || bytes == 0) return;
    const int steps = static_cast<int>(fds_.size());
    for (int s = 0; s < steps; ++s) {
      const int mask = (1 << s) - 1;
      if ((rank_ & ~((1 << (s + 1)) - 1)) != 0) continue;
      const int fd = fds_[static_cast<size_t>(s)].get();
      if ((rank_ & (1 << s)) == 0) {
        if ((rank_ & mask) == rank_) send_all(fd, data, bytes);
      } else {
        recv_all(fd, data, bytes);
      }
    }
  }

  void all_reduce_argmax_batch(std::vector<float>& vals,
                               std::vector<int32_t>& ids) {
    if (world_ == 1) return;
    const size_t k = vals.size();
    struct Pair { float v; int32_t id; };
    std::vector<Pair> loc(k), rem(k);
    for (size_t i = 0; i < k; ++i) loc[i] = {vals[i], ids[i]};
    const size_t bytes = k * sizeof(Pair);
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, loc.data(), bytes);
      recv_all(fd, rem.data(), bytes);
      for (size_t i = 0; i < k; ++i) {
        if (rem[i].v > loc[i].v ||
            (rem[i].v == loc[i].v && rem[i].id < loc[i].id)) {
          loc[i] = rem[i];
        }
      }
    }
    for (size_t i = 0; i < k; ++i) {
      vals[i] = loc[i].v;
      ids[i] = loc[i].id;
    }
  }

 private:
  int rank_ = 0, world_ = 1;
  std::vector<UniqueFd> fds_;
};

#ifdef LITTLEBIT_KVOPT_NEON
inline float dot_f16_f32_neon(const __fp16* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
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

inline float quantize_vec_i8(const float* src, int8_t* dst, int n) {
  float32x4_t vmax = vdupq_n_f32(0.0f);
  for (int i = 0; i < n; i += 4) {
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
  }
  const float amax = vmaxvq_f32(vmax);
  if (amax < 1e-12f) {
    std::memset(dst, 0, static_cast<size_t>(n));
    return 0.0f;
  }
  const float scale = amax / 127.0f;
  const float inv = 127.0f / amax;
  const float32x4_t vinv = vdupq_n_f32(inv);
  for (int i = 0; i < n; i += 8) {
    int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i), vinv));
    int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv));
    int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
    vst1_s8(dst + i, vqmovn_s16(q16));
  }
  return scale;
}
#endif

enum class KvMode { kF16Base, kF16Gqa, kQ8Gqa };

struct OptKVCache {
  int kv_heads = 0;
  int max_pos = 0;
  int head_dim = 0;
  KvMode mode = KvMode::kF16Base;
#ifdef LITTLEBIT_KVOPT_NEON
  std::vector<__fp16> k16, v16;
  std::vector<int8_t> k8, v8;
  std::vector<float> ks8, vs8;
#endif
  std::vector<float> k32, v32;

  OptKVCache(int kh, int mp, int hd, KvMode m)
      : kv_heads(kh), max_pos(mp), head_dim(hd), mode(m) {
    const size_t total = static_cast<size_t>(kh) * mp * hd;
#ifdef LITTLEBIT_KVOPT_NEON
    if (mode == KvMode::kQ8Gqa) {
      k8.assign(total, 0);
      v8.assign(total, 0);
      ks8.assign(static_cast<size_t>(kh) * mp, 0.0f);
      vs8.assign(static_cast<size_t>(kh) * mp, 0.0f);
      return;
    }
    k16.assign(total, static_cast<__fp16>(0.0f));
    v16.assign(total, static_cast<__fp16>(0.0f));
#else
    k32.assign(total, 0.0f);
    v32.assign(total, 0.0f);
#endif
  }

  void reset() {
#ifdef LITTLEBIT_KVOPT_NEON
    if (mode == KvMode::kQ8Gqa) {
      std::fill(k8.begin(), k8.end(), 0);
      std::fill(v8.begin(), v8.end(), 0);
      std::fill(ks8.begin(), ks8.end(), 0.0f);
      std::fill(vs8.begin(), vs8.end(), 0.0f);
      return;
    }
    std::fill(k16.begin(), k16.end(), static_cast<__fp16>(0.0f));
    std::fill(v16.begin(), v16.end(), static_cast<__fp16>(0.0f));
#else
    std::fill(k32.begin(), k32.end(), 0.0f);
    std::fill(v32.begin(), v32.end(), 0.0f);
#endif
  }

  void append(int kh, int pos, const float* k_src, const float* v_src) {
    const size_t idx = static_cast<size_t>(kh) * max_pos + pos;
    const size_t off = idx * head_dim;
#ifdef LITTLEBIT_KVOPT_NEON
    if (mode == KvMode::kQ8Gqa) {
      ks8[idx] = quantize_vec_i8(k_src, k8.data() + off, head_dim);
      vs8[idx] = quantize_vec_i8(v_src, v8.data() + off, head_dim);
      return;
    }
    __fp16* kd = k16.data() + off;
    __fp16* vd = v16.data() + off;
    for (int i = 0; i < head_dim; i += 4) {
      vst1_f16(kd + i, vcvt_f16_f32(vld1q_f32(k_src + i)));
      vst1_f16(vd + i, vcvt_f16_f32(vld1q_f32(v_src + i)));
    }
#else
    std::memcpy(k32.data() + off, k_src, static_cast<size_t>(head_dim) * sizeof(float));
    std::memcpy(v32.data() + off, v_src, static_cast<size_t>(head_dim) * sizeof(float));
#endif
  }

  void attention(const float* q, float* out, int pos_t, int q_heads,
                 std::vector<float>& probs_all, int threads) const {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int len = pos_t + 1;
    const int G = q_heads / kv_heads;

#ifdef LITTLEBIT_KVOPT_NEON
    if (mode == KvMode::kF16Base) {
      const size_t stride = static_cast<size_t>(max_pos);
      if (probs_all.size() < static_cast<size_t>(q_heads) * stride) {
        probs_all.resize(static_cast<size_t>(q_heads) * stride);
      }
#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
      for (int qh = 0; qh < q_heads; ++qh) {
        const int kh = qh / G;
        const float* qh_ptr = q + static_cast<size_t>(qh) * head_dim;
        float* probs = probs_all.data() + static_cast<size_t>(qh) * stride;
        float* oh_ptr = out + static_cast<size_t>(qh) * head_dim;
        std::fill(oh_ptr, oh_ptr + head_dim, 0.0f);
        const __fp16* k_base = k16.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        const __fp16* v_base = v16.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        float max_s = -INFINITY;
        for (int p = 0; p < len; ++p) {
          const float s = dot_f16_f32_neon(k_base + static_cast<size_t>(p) * head_dim, qh_ptr, head_dim) * scale;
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
        for (int p = 0; p < len; ++p) {
          axpy_f16_neon(oh_ptr, v_base + static_cast<size_t>(p) * head_dim, probs[p] * inv_sum, head_dim);
        }
      }
      return;
    }

    // Flash-Decoding (split-KV across threads) + GQA K/V reuse across all G query heads!
    // Works for both kF16Gqa and kQ8Gqa.
    const int n_splits = (len >= 256 && threads > 1) ? std::min(threads, 4) : 1;
    // Partial buffers: [kv_heads][n_splits][G] for max_s, sum_e, and [head_dim] out
    const int total_tasks = kv_heads * n_splits;
    std::vector<float> p_max(static_cast<size_t>(total_tasks) * G, -INFINITY);
    std::vector<float> p_sum(static_cast<size_t>(total_tasks) * G, 0.0f);
    std::vector<float> p_out(static_cast<size_t>(total_tasks) * G * head_dim, 0.0f);

    // Pre-quantize Q for Q8 mode.
    std::vector<int8_t> q_i8;
    std::vector<float> q_s8;
    if (mode == KvMode::kQ8Gqa) {
      q_i8.resize(static_cast<size_t>(q_heads) * head_dim);
      q_s8.resize(static_cast<size_t>(q_heads));
      for (int qh = 0; qh < q_heads; ++qh) {
        q_s8[qh] = quantize_vec_i8(q + static_cast<size_t>(qh) * head_dim,
                                   q_i8.data() + static_cast<size_t>(qh) * head_dim,
                                   head_dim) * scale;
      }
    }

#pragma omp parallel for schedule(static) if (threads > 1 && total_tasks > 1) num_threads(threads)
    for (int task = 0; task < total_tasks; ++task) {
      const int kh = task / n_splits;
      const int sp = task % n_splits;
      const int p_begin = (len * sp) / n_splits;
      const int p_end = (len * (sp + 1)) / n_splits;
      if (p_begin >= p_end) continue;

      float* lmax = p_max.data() + static_cast<size_t>(task) * G;
      float* lsum = p_sum.data() + static_cast<size_t>(task) * G;
      float* lout = p_out.data() + static_cast<size_t>(task) * G * head_dim;

      const int qh0 = kh * G;
      if (mode == KvMode::kF16Gqa) {
        const __fp16* k_base = k16.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        const __fp16* v_base = v16.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        float k_f32[128];
        float v_f32[128];
        for (int p = p_begin; p < p_end; ++p) {
          const __fp16* kp = k_base + static_cast<size_t>(p) * head_dim;
          const __fp16* vp = v_base + static_cast<size_t>(p) * head_dim;
          // Convert K once from FP16 -> FP32 into L1 stack buffer; reuse across all G query heads!
          for (int d = 0; d < head_dim; d += 8) {
            float16x8_t hk = vld1q_f16(kp + d);
            vst1q_f32(k_f32 + d, vcvt_f32_f16(vget_low_f16(hk)));
            vst1q_f32(k_f32 + d + 4, vcvt_f32_f16(vget_high_f16(hk)));
          }
          // Convert V once from FP16 -> FP32 into L1 stack buffer; reuse across all G query heads!
          for (int d = 0; d < head_dim; d += 8) {
            float16x8_t hv = vld1q_f16(vp + d);
            vst1q_f32(v_f32 + d, vcvt_f32_f16(vget_low_f16(hv)));
            vst1q_f32(v_f32 + d + 4, vcvt_f32_f16(vget_high_f16(hv)));
          }
          for (int g = 0; g < G; ++g) {
            const float* qptr = q + static_cast<size_t>(qh0 + g) * head_dim;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (int d = 0; d < head_dim; d += 16) {
              s0 = vfmaq_f32(s0, vld1q_f32(k_f32 + d), vld1q_f32(qptr + d));
              s1 = vfmaq_f32(s1, vld1q_f32(k_f32 + d + 4), vld1q_f32(qptr + d + 4));
              s2 = vfmaq_f32(s2, vld1q_f32(k_f32 + d + 8), vld1q_f32(qptr + d + 8));
              s3 = vfmaq_f32(s3, vld1q_f32(k_f32 + d + 12), vld1q_f32(qptr + d + 12));
            }
            const float score = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * scale;
            const float old_m = lmax[g];
            float* og = lout + static_cast<size_t>(g) * head_dim;
            if (score > old_m) {
              const float rescale = (old_m > -1e30f) ? std::exp(old_m - score) : 0.0f;
              lsum[g] = lsum[g] * rescale + 1.0f;
              lmax[g] = score;
              const float32x4_t vr = vdupq_n_f32(rescale);
              for (int d = 0; d < head_dim; d += 8) {
                vst1q_f32(og + d, vaddq_f32(vmulq_f32(vld1q_f32(og + d), vr), vld1q_f32(v_f32 + d)));
                vst1q_f32(og + d + 4, vaddq_f32(vmulq_f32(vld1q_f32(og + d + 4), vr), vld1q_f32(v_f32 + d + 4)));
              }
            } else {
              const float w = std::exp(score - old_m);
              lsum[g] += w;
              const float32x4_t vw = vdupq_n_f32(w);
              for (int d = 0; d < head_dim; d += 8) {
                vst1q_f32(og + d, vfmaq_f32(vld1q_f32(og + d), vld1q_f32(v_f32 + d), vw));
                vst1q_f32(og + d + 4, vfmaq_f32(vld1q_f32(og + d + 4), vld1q_f32(v_f32 + d + 4), vw));
              }
            }
          }
        }
      } else {
        // kQ8Gqa: INT8 K (SDOT) + INT8 V (dequant once per pos, reuse across G query heads)
        const int8_t* k_base = k8.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        const int8_t* v_base = v8.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        const float* ks_base = ks8.data() + static_cast<size_t>(kh) * max_pos;
        const float* vs_base = vs8.data() + static_cast<size_t>(kh) * max_pos;
        const int32x4_t zero = vdupq_n_s32(0);
        float v_f32[128];

        for (int p = p_begin; p < p_end; ++p) {
          const int8_t* kp = k_base + static_cast<size_t>(p) * head_dim;
          const int8_t* vp = v_base + static_cast<size_t>(p) * head_dim;
          const float ks = ks_base[p];
          const float vs = vs_base[p];
          const float32x4_t vvs = vdupq_n_f32(vs);

          // Dequantize V[p] once into L1 stack buffer
          for (int d = 0; d < head_dim; d += 8) {
            int16x8_t v16 = vmovl_s8(vld1_s8(vp + d));
            vst1q_f32(v_f32 + d, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))), vvs));
            vst1q_f32(v_f32 + d + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))), vvs));
          }

          for (int g = 0; g < G; ++g) {
            const int8_t* qptr = q_i8.data() + static_cast<size_t>(qh0 + g) * head_dim;
            int32x4_t d0 = zero, d1 = zero;
            for (int d = 0; d < head_dim; d += 32) {
              d0 = vdotq_s32(d0, vld1q_s8(kp + d), vld1q_s8(qptr + d));
              d1 = vdotq_s32(d1, vld1q_s8(kp + d + 16), vld1q_s8(qptr + d + 16));
            }
            const float score = static_cast<float>(vaddvq_s32(vaddq_s32(d0, d1))) * ks * q_s8[qh0 + g];
            const float old_m = lmax[g];
            float* og = lout + static_cast<size_t>(g) * head_dim;
            if (score > old_m) {
              const float rescale = (old_m > -1e30f) ? std::exp(old_m - score) : 0.0f;
              lsum[g] = lsum[g] * rescale + 1.0f;
              lmax[g] = score;
              const float32x4_t vr = vdupq_n_f32(rescale);
              for (int d = 0; d < head_dim; d += 8) {
                vst1q_f32(og + d, vaddq_f32(vmulq_f32(vld1q_f32(og + d), vr), vld1q_f32(v_f32 + d)));
                vst1q_f32(og + d + 4, vaddq_f32(vmulq_f32(vld1q_f32(og + d + 4), vr), vld1q_f32(v_f32 + d + 4)));
              }
            } else {
              const float w = std::exp(score - old_m);
              lsum[g] += w;
              const float32x4_t vw = vdupq_n_f32(w);
              for (int d = 0; d < head_dim; d += 8) {
                vst1q_f32(og + d, vfmaq_f32(vld1q_f32(og + d), vld1q_f32(v_f32 + d), vw));
                vst1q_f32(og + d + 4, vfmaq_f32(vld1q_f32(og + d + 4), vld1q_f32(v_f32 + d + 4), vw));
              }
            }
          }
        }
      }
    }

    // Merge splits per (kh, g).
    for (int kh = 0; kh < kv_heads; ++kh) {
      for (int g = 0; g < G; ++g) {
        float gmax = -INFINITY;
        for (int sp = 0; sp < n_splits; ++sp) {
          const int task = kh * n_splits + sp;
          gmax = std::max(gmax, p_max[static_cast<size_t>(task) * G + g]);
        }
        float* oh = out + static_cast<size_t>(kh * G + g) * head_dim;
        std::fill(oh, oh + head_dim, 0.0f);
        float gsum = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
          const int task = kh * n_splits + sp;
          const float lm = p_max[static_cast<size_t>(task) * G + g];
          const float ls = p_sum[static_cast<size_t>(task) * G + g];
          if (ls == 0.0f) continue;
          const float w = std::exp(lm - gmax);
          gsum += ls * w;
          const float* lo = p_out.data() + (static_cast<size_t>(task) * G + g) * head_dim;
          const float32x4_t vw = vdupq_n_f32(w);
          for (int d = 0; d < head_dim; d += 4) {
            vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(lo + d), vw));
          }
        }
        const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (int d = 0; d < head_dim; d += 4) {
          vst1q_f32(oh + d, vmulq_f32(vld1q_f32(oh + d), vinv));
        }
      }
    }
#endif
  }
};

struct TpLayerWeights {
  MappedFile q_proj, k_proj, v_proj, o_proj;
  MappedFile gate_proj, up_proj, down_proj;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;

  TpLayerWeights(const std::string& dir, const ModelConfig& cfg, int world) {
    const int H = cfg.hidden;
    const int qd_l = cfg.q_dim() / world;
    const int kd_l = cfg.kv_dim() / world;
    const int i_l = cfg.inter / world;

    q_proj = MappedFile(dir + "/q_proj.bin", quantized_weight_bytes(qd_l, H));
    k_proj = MappedFile(dir + "/k_proj.bin", quantized_weight_bytes(kd_l, H));
    v_proj = MappedFile(dir + "/v_proj.bin", quantized_weight_bytes(kd_l, H));
    o_proj = MappedFile(dir + "/o_proj.bin", quantized_weight_bytes(H, qd_l));
    gate_proj = MappedFile(dir + "/gate_proj.bin", quantized_weight_bytes(i_l, H));
    up_proj = MappedFile(dir + "/up_proj.bin", quantized_weight_bytes(i_l, H));
    down_proj = MappedFile(dir + "/down_proj.bin", quantized_weight_bytes(H, i_l));

    input_norm = load_f32_vector(dir + "/input_layernorm_weight.bin", H);
    post_norm = load_f32_vector(dir + "/post_attention_layernorm_weight.bin", H);
    q_bias = load_f32_vector(dir + "/self_attn_q_proj_bias.bin", qd_l);
    k_bias = load_f32_vector(dir + "/self_attn_k_proj_bias.bin", kd_l);
    v_bias = load_f32_vector(dir + "/self_attn_v_proj_bias.bin", kd_l);
  }
};

class TpModel {
 public:
  TpModel(const ModelConfig& cfg, int rank, int world,
          const std::string& shard_dir, int threads, KvMode kv_mode,
          ButterflyComm& comm)
      : cfg_(cfg), rank_(rank), world_(world), threads_(threads), comm_(comm) {
    qd_l_ = cfg_.q_dim() / world_;
    kd_l_ = cfg_.kv_dim() / world_;
    qh_l_ = cfg_.q_heads / world_;
    kvh_l_ = cfg_.kv_heads / world_;
    i_l_ = cfg_.inter / world_;
    v_l_ = cfg_.vocab / world_;

    if (rank_ == 0) {
      embed_ = MappedFile(
          shard_dir + "/embed_tokens_bf16.bin",
          static_cast<size_t>(cfg_.vocab) * cfg_.hidden * sizeof(uint16_t));
    }
    final_norm_ = load_f32_vector(shard_dir + "/norm_fp32.bin", cfg_.hidden);
    lm_head_ = MappedFile(shard_dir + "/lm_head_int4.bin",
                          quantized_weight_bytes(v_l_, cfg_.hidden));

    layers_.reserve(static_cast<size_t>(cfg_.layers));
    caches_.reserve(static_cast<size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
      layers_.push_back(std::make_unique<TpLayerWeights>(
          shard_dir + "/layer_" + std::to_string(l), cfg_, world_));
      caches_.emplace_back(kvh_l_, cfg_.max_pos, cfg_.head_dim, kv_mode);
    }

    inv_freq_.resize(static_cast<size_t>(cfg_.head_dim / 2));
    for (int i = 0; i < cfg_.head_dim / 2; ++i) {
      inv_freq_[static_cast<size_t>(i)] =
          1.0f / std::pow(cfg_.rope_theta,
                          static_cast<float>(2 * i) / cfg_.head_dim);
    }
  }

  void reset() {
    for (auto& c : caches_) c.reset();
  }

  // Fill KV cache with realistic deterministic entries up to `fill_len` for fast context-depth decode benchmarks.
  void synthetic_fill_kv(int fill_len) {
    std::vector<float> k(static_cast<size_t>(cfg_.head_dim));
    std::vector<float> v(static_cast<size_t>(cfg_.head_dim));
    for (int l = 0; l < cfg_.layers; ++l) {
      for (int p = 0; p < fill_len; ++p) {
        for (int kh = 0; kh < kvh_l_; ++kh) {
          for (int d = 0; d < cfg_.head_dim; ++d) {
            const float x = static_cast<float>(((l * 31 + p * 17 + kh * 7 + d) % 97) - 48) * 0.02f;
            k[static_cast<size_t>(d)] = x;
            v[static_cast<size_t>(d)] = x * 0.5f;
          }
          caches_[static_cast<size_t>(l)].append(kh, p, k.data(), v.data());
        }
      }
    }
  }

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<int>& positions,
                                const std::vector<uint32_t>& head_rows,
                                double* out_attn_ms, double* out_comm_ms) {
    const int batch = static_cast<int>(token_ids.size());
    const int H = cfg_.hidden;
    double step_attn_ms = 0.0, step_comm_ms = 0.0;

    hidden_.resize(static_cast<size_t>(batch) * H);
    if (rank_ == 0) {
      for (int t = 0; t < batch; ++t) {
        const uint16_t* row = embed_.as<uint16_t>() +
            static_cast<size_t>(token_ids[static_cast<size_t>(t)]) * H;
        float* dst = hidden_.data() + static_cast<size_t>(t) * H;
        for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(row[i]);
      }
    }
    {
      const auto tc0 = Clock::now();
      comm_.broadcast_from_0(hidden_.data(), hidden_.size() * sizeof(float));
      step_comm_ms += elapsed_ms(tc0);
    }

    normed_.resize(static_cast<size_t>(batch) * H);
    q_.resize(static_cast<size_t>(batch) * qd_l_);
    k_.resize(static_cast<size_t>(batch) * kd_l_);
    v_.resize(static_cast<size_t>(batch) * kd_l_);
    attn_.resize(static_cast<size_t>(batch) * qd_l_);
    partial_.resize(static_cast<size_t>(batch) * H);
    gate_.resize(static_cast<size_t>(batch) * i_l_);
    up_.resize(static_cast<size_t>(batch) * i_l_);

    for (int l = 0; l < cfg_.layers; ++l) {
      const TpLayerWeights& w = *layers_[static_cast<size_t>(l)];
      OptKVCache& cache = caches_[static_cast<size_t>(l)];

      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::rms_norm(hidden_.data() + static_cast<size_t>(t) * H,
                                 w.input_norm.data(),
                                 normed_.data() + static_cast<size_t>(t) * H, H,
                                 cfg_.rms_eps);
      }

      int4_matmul_reuse(w.q_proj.as<Block>(), normed_.data(), q_.data(), H, qd_l_, batch, ws_, threads_);
      int4_matmul_reuse(w.k_proj.as<Block>(), normed_.data(), k_.data(), H, kd_l_, batch, ws_, threads_);
      int4_matmul_reuse(w.v_proj.as<Block>(), normed_.data(), v_.data(), H, kd_l_, batch, ws_, threads_);

      const auto ta0 = Clock::now();
      for (int t = 0; t < batch; ++t) {
        const int pos = positions[static_cast<size_t>(t)];
        float* qt = q_.data() + static_cast<size_t>(t) * qd_l_;
        float* kt = k_.data() + static_cast<size_t>(t) * kd_l_;
        float* vt = v_.data() + static_cast<size_t>(t) * kd_l_;
        for (int i = 0; i < qd_l_; ++i) qt[i] += w.q_bias[static_cast<size_t>(i)];
        for (int i = 0; i < kd_l_; ++i) {
          kt[i] += w.k_bias[static_cast<size_t>(i)];
          vt[i] += w.v_bias[static_cast<size_t>(i)];
        }
        littlebit::cpu::apply_rope(qt, qh_l_, cfg_.head_dim, pos, inv_freq_.data());
        littlebit::cpu::apply_rope(kt, kvh_l_, cfg_.head_dim, pos, inv_freq_.data());
        for (int kh = 0; kh < kvh_l_; ++kh) {
          cache.append(kh, pos, kt + static_cast<size_t>(kh) * cfg_.head_dim,
                       vt + static_cast<size_t>(kh) * cfg_.head_dim);
        }
        cache.attention(qt, attn_.data() + static_cast<size_t>(t) * qd_l_, pos,
                        qh_l_, probs_all_, threads_);
      }
      step_attn_ms += elapsed_ms(ta0);

      int4_matmul_reuse(w.o_proj.as<Block>(), attn_.data(), partial_.data(), qd_l_, H, batch, ws_, threads_);
      {
        const auto tc0 = Clock::now();
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
        step_comm_ms += elapsed_ms(tc0);
      }
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];

      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::rms_norm(hidden_.data() + static_cast<size_t>(t) * H,
                                 w.post_norm.data(),
                                 normed_.data() + static_cast<size_t>(t) * H, H,
                                 cfg_.rms_eps);
      }
      int4_matmul_reuse(w.gate_proj.as<Block>(), normed_.data(), gate_.data(), H, i_l_, batch, ws_, threads_);
      int4_matmul_reuse(w.up_proj.as<Block>(), normed_.data(), up_.data(), H, i_l_, batch, ws_, threads_);
      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::silu_mul_inplace(gate_.data() + static_cast<size_t>(t) * i_l_,
                                         up_.data() + static_cast<size_t>(t) * i_l_, i_l_);
      }
      int4_matmul_reuse(w.down_proj.as<Block>(), gate_.data(), partial_.data(), i_l_, H, batch, ws_, threads_);
      {
        const auto tc0 = Clock::now();
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
        step_comm_ms += elapsed_ms(tc0);
      }
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];
    }

    const int hc = static_cast<int>(head_rows.size());
    if (hc == 0) {
      if (out_attn_ms) *out_attn_ms = step_attn_ms;
      if (out_comm_ms) *out_comm_ms = step_comm_ms;
      return {};
    }

    head_in_.resize(static_cast<size_t>(hc) * H);
    for (int i = 0; i < hc; ++i) {
      littlebit::cpu::rms_norm(
          hidden_.data() + static_cast<size_t>(head_rows[static_cast<size_t>(i)]) * H,
          final_norm_.data(), head_in_.data() + static_cast<size_t>(i) * H, H,
          cfg_.rms_eps);
    }
    lm_logits_.resize(static_cast<size_t>(hc) * v_l_);
    int4_matmul_reuse(lm_head_.as<Block>(), head_in_.data(), lm_logits_.data(),
                      H, v_l_, hc, ws_, threads_);

    std::vector<float> best_vals(static_cast<size_t>(hc), -INFINITY);
    std::vector<int32_t> best_ids(static_cast<size_t>(hc), 0);
    for (int r = 0; r < hc; ++r) {
      const float* row = lm_logits_.data() + static_cast<size_t>(r) * v_l_;
      float bv = -INFINITY;
      int32_t bid = rank_ * v_l_;
      for (int id = 0; id < v_l_; ++id) {
        if (row[id] > bv) { bv = row[id]; bid = rank_ * v_l_ + id; }
      }
      best_vals[static_cast<size_t>(r)] = bv;
      best_ids[static_cast<size_t>(r)] = bid;
    }
    {
      const auto tc0 = Clock::now();
      comm_.all_reduce_argmax_batch(best_vals, best_ids);
      step_comm_ms += elapsed_ms(tc0);
    }
    if (out_attn_ms) *out_attn_ms = step_attn_ms;
    if (out_comm_ms) *out_comm_ms = step_comm_ms;
    return std::vector<int>(best_ids.begin(), best_ids.end());
  }

 private:
  ModelConfig cfg_;
  int rank_, world_, threads_;
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_l_;
  ButterflyComm& comm_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<OptKVCache> caches_;

  MatmulWorkspace ws_;
  std::vector<float> hidden_, normed_, q_, k_, v_, attn_, partial_, gate_, up_;
  std::vector<float> head_in_, lm_logits_, probs_all_, ar_scratch_;
};

struct ReqItem {
  int id = 0, max_tokens = 32, eos = 151645;
  std::vector<int> prompt;
};

std::vector<ReqItem> load_reqs(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open requests file: " + path);
  std::vector<ReqItem> out;
  std::string line;
  while (std::getline(in, line)) {
    const size_t f = line.find_first_not_of(" \t\r\n");
    if (f == std::string::npos || line[f] == '#') continue;
    std::istringstream iss(line);
    ReqItem r;
    double arrive_ms = 0.0;
    if (!(iss >> r.id >> arrive_ms >> r.max_tokens >> r.eos)) continue;
    int t = 0;
    while (iss >> t) r.prompt.push_back(t);
    if (!r.prompt.empty()) out.push_back(std::move(r));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  int rank = 0, world = 4, base_port = 19700, max_pos = 8192;
  int prefill_chunk = 8, threads = 4, bench_ctx = 0, gen_tokens = 24;
  std::string shard_dir, model_cfg = "qwen2_5_coder_7b", req_file, kv_mode_s = "f16_base";
  std::vector<HostPort> peers;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--world" && i + 1 < argc) world = std::stoi(argv[++i]);
    else if (a == "--peers" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) if (!tok.empty()) peers.push_back(HostPort{tok, 0});
    } else if (a == "--base-port" && i + 1 < argc) base_port = std::stoi(argv[++i]);
    else if (a == "--shard-dir" && i + 1 < argc) shard_dir = argv[++i];
    else if (a == "--model-config" && i + 1 < argc) model_cfg = argv[++i];
    else if (a == "--requests" && i + 1 < argc) req_file = argv[++i];
    else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (a == "--kv-mode" && i + 1 < argc) kv_mode_s = argv[++i];
    else if (a == "--bench-ctx" && i + 1 < argc) bench_ctx = std::stoi(argv[++i]);
    else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
  }

  KvMode kv_mode = KvMode::kF16Base;
  if (kv_mode_s == "f16_gqa") kv_mode = KvMode::kF16Gqa;
  else if (kv_mode_s == "q8_gqa") kv_mode = KvMode::kQ8Gqa;

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port);
    TpModel model(cfg, rank, world, shard_dir, threads, kv_mode, comm);

    if (bench_ctx > 0) {
      model.reset();
      model.synthetic_fill_kv(bench_ctx);
      int pos = bench_ctx;
      int tok = 262;
      // Warmup 2 steps
      for (int w = 0; w < 2; ++w) {
        double a = 0, c = 0;
        auto o = model.forward_step({tok}, {pos++}, {0}, &a, &c);
        tok = o[0];
      }
      std::vector<double> step_ms, attn_ms, comm_ms;
      for (int g = 0; g < gen_tokens; ++g) {
        const auto t0 = Clock::now();
        double a = 0, c = 0;
        auto o = model.forward_step({tok}, {pos++}, {0}, &a, &c);
        step_ms.push_back(elapsed_ms(t0));
        attn_ms.push_back(a);
        comm_ms.push_back(c);
        tok = o[0];
      }
      if (rank == 0) {
        std::sort(step_ms.begin(), step_ms.end());
        std::sort(attn_ms.begin(), attn_ms.end());
        std::sort(comm_ms.begin(), comm_ms.end());
        const double sm = step_ms[step_ms.size() / 2];
        const double am = attn_ms[attn_ms.size() / 2];
        const double cm = comm_ms[comm_ms.size() / 2];
        std::printf("KV_BENCH mode=%s ctx=%d gen=%d med_step_ms=%.2f med_attn_ms=%.2f med_comm_ms=%.2f decode_tok_s=%.3f attn_pct=%.1f\n",
                    kv_mode_s.c_str(), bench_ctx, gen_tokens, sm, am, cm, 1000.0 / sm, 100.0 * am / sm);
      }
    }

    if (!req_file.empty()) {
      std::vector<ReqItem> reqs;
      if (rank == 0) reqs = load_reqs(req_file);
      uint32_t n_reqs = static_cast<uint32_t>(reqs.size());
      comm.broadcast_from_0(&n_reqs, sizeof(n_reqs));
      if (rank != 0) reqs.resize(n_reqs);
      for (uint32_t i = 0; i < n_reqs; ++i) {
        int32_t meta[4] = {reqs[i].id, reqs[i].max_tokens, reqs[i].eos, static_cast<int32_t>(reqs[i].prompt.size())};
        comm.broadcast_from_0(meta, sizeof(meta));
        if (rank != 0) {
          reqs[i].id = meta[0]; reqs[i].max_tokens = meta[1]; reqs[i].eos = meta[2];
          reqs[i].prompt.resize(static_cast<size_t>(meta[3]));
        }
        comm.broadcast_from_0(reqs[i].prompt.data(), reqs[i].prompt.size() * sizeof(int));
      }
      for (const ReqItem& req : reqs) {
        model.reset();
        const auto r0 = Clock::now();
        int pos = 0, pending = -1;
        for (int idx = 0; idx < static_cast<int>(req.prompt.size()); idx += prefill_chunk) {
          const int take = std::min(prefill_chunk, static_cast<int>(req.prompt.size()) - idx);
          std::vector<int> bt(static_cast<size_t>(take)), bp(static_cast<size_t>(take));
          for (int k = 0; k < take; ++k) { bt[k] = req.prompt[idx + k]; bp[k] = pos++; }
          std::vector<uint32_t> hr;
          if (idx + take == static_cast<int>(req.prompt.size())) hr.push_back(static_cast<uint32_t>(take - 1));
          double a = 0, c = 0;
          auto out = model.forward_step(bt, bp, hr, &a, &c);
          if (!out.empty()) pending = out[0];
        }
        const double ttft_ms = elapsed_ms(r0);
        const auto d0 = Clock::now();
        std::vector<int> gen;
        if (pending >= 0) gen.push_back(pending);
        double attn_sum = 0.0;
        int steps = 0;
        while (static_cast<int>(gen.size()) < req.max_tokens &&
               !(req.eos >= 0 && pending == req.eos) && pos < max_pos) {
          double a = 0, c = 0;
          auto out = model.forward_step({pending}, {pos++}, {0}, &a, &c);
          attn_sum += a; ++steps;
          pending = out[0]; gen.push_back(pending);
        }
        const double dec_ms = elapsed_ms(d0);
        if (rank == 0) {
          std::printf("KV_REQ id=%d mode=%s gen=%zu ttft_ms=%.2f decode_tok_s=%.3f avg_attn_ms=%.2f tokens=",
                      req.id, kv_mode_s.c_str(), gen.size(), ttft_ms,
                      (dec_ms > 0 ? 1000.0 * steps / dec_ms : 0.0),
                      attn_sum / std::max(1, steps));
          for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", (i == 0 ? "" : ","), gen[i]);
          std::printf("\n");
        }
      }
    }

    long rss_kib = 0;
    {
      std::ifstream sf("/proc/self/status");
      std::string ln;
      while (std::getline(sf, ln)) if (ln.rfind("VmRSS:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &rss_kib);
    }
    std::printf("RANK_MEM rank=%d rss_mib=%.1f\n", rank, rss_kib / 1024.0);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-engine-kvopt rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

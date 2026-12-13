// Long-context (4K / 8K) 4-way Tensor Parallelism engine with NEON+OpenMP
// attention and FP16 KV-cache (--kv-dtype f16|f32).
// Preserves distributed/tp/tp_engine_20261213.cpp untouched.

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
#define LITTLEBIT_LONGCTX_NEON 1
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

#ifdef LITTLEBIT_LONGCTX_NEON
inline float dot_f32_neon(const float* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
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
#endif

// Dual-precision KV cache (FP16 or FP32) with NEON+OpenMP GQA attention.
struct FlexKVCache {
  int kv_heads = 0;
  int max_pos = 0;
  int head_dim = 0;
  bool use_f16 = false;
  std::vector<float> k32, v32;
#ifdef LITTLEBIT_LONGCTX_NEON
  std::vector<__fp16> k16, v16;
#endif

  FlexKVCache(int kh, int mp, int hd, bool f16)
      : kv_heads(kh), max_pos(mp), head_dim(hd), use_f16(f16) {
    const size_t total = static_cast<size_t>(kh) * mp * hd;
#ifdef LITTLEBIT_LONGCTX_NEON
    if (use_f16) {
      k16.assign(total, static_cast<__fp16>(0.0f));
      v16.assign(total, static_cast<__fp16>(0.0f));
      return;
    }
#endif
    use_f16 = false;
    k32.assign(total, 0.0f);
    v32.assign(total, 0.0f);
  }

  void reset() {
#ifdef LITTLEBIT_LONGCTX_NEON
    if (use_f16) {
      std::fill(k16.begin(), k16.end(), static_cast<__fp16>(0.0f));
      std::fill(v16.begin(), v16.end(), static_cast<__fp16>(0.0f));
      return;
    }
#endif
    std::fill(k32.begin(), k32.end(), 0.0f);
    std::fill(v32.begin(), v32.end(), 0.0f);
  }

  void append(int kh, int pos, const float* k_src, const float* v_src) {
    const size_t off = (static_cast<size_t>(kh) * max_pos + pos) * head_dim;
#ifdef LITTLEBIT_LONGCTX_NEON
    if (use_f16) {
      __fp16* kd = k16.data() + off;
      __fp16* vd = v16.data() + off;
      for (int i = 0; i < head_dim; i += 4) {
        vst1_f16(kd + i, vcvt_f16_f32(vld1q_f32(k_src + i)));
        vst1_f16(vd + i, vcvt_f16_f32(vld1q_f32(v_src + i)));
      }
      return;
    }
#endif
    std::memcpy(k32.data() + off, k_src, static_cast<size_t>(head_dim) * sizeof(float));
    std::memcpy(v32.data() + off, v_src, static_cast<size_t>(head_dim) * sizeof(float));
  }

  void attention(const float* q, float* out, int pos_t, int q_heads,
                 std::vector<float>& probs_all, int threads) const {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int len = pos_t + 1;
    const int q_per_kv = q_heads / kv_heads;
    const size_t stride = static_cast<size_t>(max_pos);
    if (probs_all.size() < static_cast<size_t>(q_heads) * stride) {
      probs_all.resize(static_cast<size_t>(q_heads) * stride);
    }

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
    for (int qh = 0; qh < q_heads; ++qh) {
      const int kh = qh / q_per_kv;
      const float* qh_ptr = q + static_cast<size_t>(qh) * head_dim;
      float* probs = probs_all.data() + static_cast<size_t>(qh) * stride;
      float* oh_ptr = out + static_cast<size_t>(qh) * head_dim;
      std::fill(oh_ptr, oh_ptr + head_dim, 0.0f);

      float max_s = -INFINITY;
#ifdef LITTLEBIT_LONGCTX_NEON
      if (use_f16) {
        const __fp16* k_base = k16.data() + static_cast<size_t>(kh) * max_pos * head_dim;
        const __fp16* v_base = v16.data() + static_cast<size_t>(kh) * max_pos * head_dim;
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
        continue;
      }
#endif
      const float* k_base = k32.data() + static_cast<size_t>(kh) * max_pos * head_dim;
      const float* v_base = v32.data() + static_cast<size_t>(kh) * max_pos * head_dim;
      for (int p = 0; p < len; ++p) {
        const float* kp = k_base + static_cast<size_t>(p) * head_dim;
#ifdef LITTLEBIT_LONGCTX_NEON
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
      for (int p = 0; p < len; ++p) {
        const float* vp = v_base + static_cast<size_t>(p) * head_dim;
#ifdef LITTLEBIT_LONGCTX_NEON
        axpy_f32_neon(oh_ptr, vp, probs[p] * inv_sum, head_dim);
#else
        const float w = probs[p] * inv_sum;
        for (int d = 0; d < head_dim; ++d) oh_ptr[d] += w * vp[d];
#endif
      }
    }
  }
};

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

  void all_reduce_sum_f32(float* buf, size_t n, std::vector<float>& scratch,
                          bool sequential = false) {
    if (world_ == 1) return;
    const size_t bytes = n * sizeof(float);
    if (!sequential || world_ != 4) {
      scratch.resize(n);
      for (size_t s = 0; s < fds_.size(); ++s) {
        const int fd = fds_[s].get();
        send_all(fd, buf, bytes);
        recv_all(fd, scratch.data(), bytes);
        for (size_t i = 0; i < n; ++i) buf[i] += scratch[i];
      }
      return;
    }
    // Strict left-to-right (((p0 + p1) + p2) + p3) on rank 0, then broadcast.
    std::vector<float> p1, p2, p3;
    if (rank_ == 1) {
      send_all(fds_[0].get(), buf, bytes);
    } else if (rank_ == 0) {
      p1.resize(n);
      recv_all(fds_[0].get(), p1.data(), bytes);
    } else if (rank_ == 3) {
      send_all(fds_[0].get(), buf, bytes);
    } else if (rank_ == 2) {
      p3.resize(n);
      recv_all(fds_[0].get(), p3.data(), bytes);
    }
    if (rank_ == 2) {
      send_all(fds_[1].get(), buf, bytes);
      send_all(fds_[1].get(), p3.data(), bytes);
    } else if (rank_ == 0) {
      p2.resize(n);
      p3.resize(n);
      recv_all(fds_[1].get(), p2.data(), bytes);
      recv_all(fds_[1].get(), p3.data(), bytes);
      for (size_t i = 0; i < n; ++i) {
        buf[i] = (((buf[i] + p1[i]) + p2[i]) + p3[i]);
      }
    }
    broadcast_from_0(buf, bytes);
  }

  struct TopPair { float val; int32_t id; };

  std::vector<TopPair> all_reduce_topk(std::vector<TopPair> local, int k) {
    if (world_ == 1) return local;
    std::vector<TopPair> remote(static_cast<size_t>(k));
    const size_t bytes = static_cast<size_t>(k) * sizeof(TopPair);
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, local.data(), bytes);
      recv_all(fd, remote.data(), bytes);
      std::vector<TopPair> merged;
      merged.reserve(static_cast<size_t>(2 * k));
      merged.insert(merged.end(), local.begin(), local.end());
      merged.insert(merged.end(), remote.begin(), remote.end());
      std::sort(merged.begin(), merged.end(), [](const TopPair& a, const TopPair& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
      });
      merged.resize(static_cast<size_t>(k));
      local = std::move(merged);
    }
    return local;
  }

  void broadcast_from_0(void* buf, size_t bytes) {
    if (world_ == 1 || bytes == 0) return;
    if (rank_ == 0) send_all(fds_[0].get(), buf, bytes);
    else if (rank_ == 1) recv_all(fds_[0].get(), buf, bytes);
    if (world_ == 4) {
      if (rank_ == 0 || rank_ == 1) send_all(fds_[1].get(), buf, bytes);
      else recv_all(fds_[1].get(), buf, bytes);
    }
  }

  void all_reduce_argmax_batch(std::vector<float>& vals,
                               std::vector<int32_t>& ids) {
    if (world_ == 1) return;
    struct Pair { float val; int32_t id; };
    const size_t count = vals.size();
    std::vector<Pair> local(count), remote(count);
    for (size_t i = 0; i < count; ++i) local[i] = {vals[i], ids[i]};
    const size_t bytes = count * sizeof(Pair);
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, local.data(), bytes);
      recv_all(fd, remote.data(), bytes);
      for (size_t i = 0; i < count; ++i) {
        if (remote[i].val > local[i].val ||
            (remote[i].val == local[i].val && remote[i].id < local[i].id)) {
          local[i] = remote[i];
        }
      }
    }
    for (size_t i = 0; i < count; ++i) {
      vals[i] = local[i].val;
      ids[i] = local[i].id;
    }
  }

 private:
  int rank_ = 0, world_ = 1;
  std::vector<UniqueFd> fds_;
};

struct TpLayerWeights {
  MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;

  TpLayerWeights(const ModelConfig& c, int world, const std::string& dir) {
    const int H = c.hidden, qd_l = c.q_dim() / world, kd_l = c.kv_dim() / world, i_l = c.inter / world;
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

class LongCtxTpModel {
 public:
  LongCtxTpModel(const ModelConfig& cfg, int rank, int world,
                 const std::string& shard_dir, int max_slots, bool use_f16_kv,
                 int threads, ButterflyComm& comm)
      : cfg_(cfg), rank_(rank), world_(world), max_slots_(max_slots),
        threads_(std::max(1, threads)), comm_(comm) {
    qd_l_ = cfg_.q_dim() / world_;
    kd_l_ = cfg_.kv_dim() / world_;
    qh_l_ = cfg_.q_heads / world_;
    kvh_l_ = cfg_.kv_heads / world_;
    i_l_ = cfg_.inter / world_;
    v_l_ = cfg_.vocab / world_;

    if (rank_ == 0) {
      embed_ = MappedFile(shard_dir + "/embed_tokens_bf16.bin",
                          static_cast<size_t>(cfg_.vocab) * cfg_.hidden * 2);
    }
    final_norm_ = load_f32_vector(shard_dir + "/norm_fp32.bin", cfg_.hidden);
    lm_head_ = MappedFile(shard_dir + "/lm_head_int4.bin",
                          quantized_weight_bytes(v_l_, cfg_.hidden));

    layers_.reserve(static_cast<size_t>(cfg_.layers));
    caches_.resize(static_cast<size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
      layers_.push_back(std::make_unique<TpLayerWeights>(
          cfg_, world_, shard_dir + "/layer_" + std::to_string(l)));
      caches_[static_cast<size_t>(l)].reserve(static_cast<size_t>(max_slots_));
      for (int s = 0; s < max_slots_; ++s) {
        caches_[static_cast<size_t>(l)].emplace_back(
            kvh_l_, cfg_.max_pos, cfg_.head_dim, use_f16_kv);
      }
    }
    inv_freq_ = littlebit::cpu::build_inv_freq(cfg_.rope_theta, cfg_.head_dim);
  }

  void reset_slot(int slot) {
    for (auto& per_layer : caches_) per_layer[static_cast<size_t>(slot)].reset();
  }

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<SeqTokenRef>& refs,
                                const std::vector<uint32_t>& head_rows,
                                double* out_attn_ms = nullptr,
                                double* out_comm_ms = nullptr,
                                bool sequential_reduce = false,
                                std::vector<ButterflyComm::TopPair>* out_top5 = nullptr) {
    const int batch = static_cast<int>(refs.size());
    const int H = cfg_.hidden;
    double step_attn = 0.0, step_comm = 0.0;

    hidden_.resize(static_cast<size_t>(batch) * H);
    if (rank_ == 0) {
      for (int t = 0; t < batch; ++t) {
        const uint16_t* row =
            embed_.as<uint16_t>() +
            static_cast<size_t>(token_ids[static_cast<size_t>(t)]) * H;
        float* dst = hidden_.data() + static_cast<size_t>(t) * H;
        for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(row[i]);
      }
    }
    {
      const auto tc0 = Clock::now();
      comm_.broadcast_from_0(hidden_.data(), hidden_.size() * sizeof(float));
      step_comm += elapsed_ms(tc0);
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
      auto& layer_caches = caches_[static_cast<size_t>(l)];

#pragma omp parallel for schedule(static) if (threads_ > 1 && batch > 1) num_threads(threads_)
      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::rms_norm(hidden_.data() + static_cast<size_t>(t) * H,
                                 w.input_norm.data(),
                                 normed_.data() + static_cast<size_t>(t) * H, H,
                                 cfg_.rms_eps);
      }

      int4_matmul_reuse(w.q_proj.as<Block>(), normed_.data(), q_.data(), H, qd_l_, batch, ws_, threads_);
      int4_matmul_reuse(w.k_proj.as<Block>(), normed_.data(), k_.data(), H, kd_l_, batch, ws_, threads_);
      int4_matmul_reuse(w.v_proj.as<Block>(), normed_.data(), v_.data(), H, kd_l_, batch, ws_, threads_);

      {
        const auto ta0 = Clock::now();
        for (int t = 0; t < batch; ++t) {
          FlexKVCache& cache = layer_caches[static_cast<size_t>(refs[t].slot)];
          const int pos = refs[t].pos;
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
          cache.attention(qt, attn_.data() + static_cast<size_t>(t) * qd_l_,
                          pos, qh_l_, probs_all_, threads_);
        }
        step_attn += elapsed_ms(ta0);
      }

      int4_matmul_reuse(w.o_proj.as<Block>(), attn_.data(), partial_.data(), qd_l_, H, batch, ws_, threads_);
      {
        const auto tc0 = Clock::now();
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_, sequential_reduce);
        step_comm += elapsed_ms(tc0);
      }
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];

#pragma omp parallel for schedule(static) if (threads_ > 1 && batch > 1) num_threads(threads_)
      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::rms_norm(hidden_.data() + static_cast<size_t>(t) * H,
                                 w.post_norm.data(),
                                 normed_.data() + static_cast<size_t>(t) * H, H,
                                 cfg_.rms_eps);
      }

      int4_matmul_reuse(w.gate_proj.as<Block>(), normed_.data(), gate_.data(), H, i_l_, batch, ws_, threads_);
      int4_matmul_reuse(w.up_proj.as<Block>(), normed_.data(), up_.data(), H, i_l_, batch, ws_, threads_);
#pragma omp parallel for schedule(static) if (threads_ > 1 && batch > 1) num_threads(threads_)
      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::silu_mul_inplace(gate_.data() + static_cast<size_t>(t) * i_l_,
                                         up_.data() + static_cast<size_t>(t) * i_l_, i_l_);
      }
      int4_matmul_reuse(w.down_proj.as<Block>(), gate_.data(), partial_.data(), i_l_, H, batch, ws_, threads_);
      {
        const auto tc0 = Clock::now();
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_, sequential_reduce);
        step_comm += elapsed_ms(tc0);
      }
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];
    }

    const int hc = static_cast<int>(head_rows.size());
    if (hc == 0) {
      if (out_attn_ms) *out_attn_ms = step_attn;
      if (out_comm_ms) *out_comm_ms = step_comm;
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
      step_comm += elapsed_ms(tc0);
    }
    if (out_top5 && hc > 0) {
      const float* row = lm_logits_.data();
      std::vector<ButterflyComm::TopPair> local_top(5, {-INFINITY, -1});
      for (int id = 0; id < v_l_; ++id) {
        const float v = row[id];
        if (v > local_top[4].val) {
          local_top[4] = {v, rank_ * v_l_ + id};
          for (int j = 4; j > 0 && local_top[j].val > local_top[j - 1].val; --j) {
            std::swap(local_top[j], local_top[j - 1]);
          }
        }
      }
      *out_top5 = comm_.all_reduce_topk(local_top, 5);
    }
    if (out_attn_ms) *out_attn_ms = step_attn;
    if (out_comm_ms) *out_comm_ms = step_comm;
    return std::vector<int>(best_ids.begin(), best_ids.end());
  }

 private:
  ModelConfig cfg_;
  int rank_, world_, max_slots_, threads_;
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_l_;
  ButterflyComm& comm_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<std::vector<FlexKVCache>> caches_;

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
  int rank = 0, world = 4, base_port = 19900, max_pos = 4096, max_slots = 1;
  int prefill_chunk = 16, threads = 4, inspect_step = 10;
  bool use_f16_kv = false, sequential_reduce = false;
  std::string shard_dir, model_cfg = "qwen2_5_coder_7b", req_file;
  std::vector<HostPort> peers;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--world" && i + 1 < argc) world = std::stoi(argv[++i]);
    else if (a == "--peers" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) peers.push_back(HostPort{tok, 0});
      }
    } else if (a == "--base-port" && i + 1 < argc) base_port = std::stoi(argv[++i]);
    else if (a == "--shard-dir" && i + 1 < argc) shard_dir = argv[++i];
    else if (a == "--model-config" && i + 1 < argc) model_cfg = argv[++i];
    else if (a == "--requests" && i + 1 < argc) req_file = argv[++i];
    else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
    else if (a == "--max-slots" && i + 1 < argc) max_slots = std::stoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--kv-dtype" && i + 1 < argc) use_f16_kv = (std::string(argv[++i]) == "f16");
    else if (a == "--reduce-order" && i + 1 < argc) sequential_reduce = (std::string(argv[++i]) == "sequential");
    else if (a == "--inspect-step" && i + 1 < argc) inspect_step = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port);
    LongCtxTpModel model(cfg, rank, world, shard_dir, max_slots, use_f16_kv,
                         threads, comm);

    std::vector<ReqItem> reqs;
    if (rank == 0) reqs = load_reqs(req_file);
    uint32_t n_reqs = static_cast<uint32_t>(reqs.size());
    comm.broadcast_from_0(&n_reqs, sizeof(n_reqs));
    if (rank != 0) reqs.resize(n_reqs);
    for (uint32_t i = 0; i < n_reqs; ++i) {
      int32_t meta[4] = {reqs[i].id, reqs[i].max_tokens, reqs[i].eos,
                         static_cast<int32_t>(reqs[i].prompt.size())};
      comm.broadcast_from_0(meta, sizeof(meta));
      if (rank != 0) {
        reqs[i].id = meta[0];
        reqs[i].max_tokens = meta[1];
        reqs[i].eos = meta[2];
        reqs[i].prompt.resize(static_cast<size_t>(meta[3]));
      }
      comm.broadcast_from_0(reqs[i].prompt.data(), reqs[i].prompt.size() * sizeof(int));
    }

    for (const auto& req : reqs) {
      model.reset_slot(0);
      const auto t0 = Clock::now();
      double prefill_attn_ms = 0.0, prefill_comm_ms = 0.0;
      double decode_attn_ms = 0.0, decode_comm_ms = 0.0;
      int pos = 0;
      const int plen = static_cast<int>(req.prompt.size());
      std::vector<int> gen;

      // Chunked prefill.
      while (pos < plen) {
        const int take = std::min(prefill_chunk, plen - pos);
        std::vector<int> b_toks(req.prompt.begin() + pos, req.prompt.begin() + pos + take);
        std::vector<SeqTokenRef> b_refs;
        for (int k = 0; k < take; ++k) b_refs.push_back({0, pos + k});
        std::vector<uint32_t> head_rows;
        if (pos + take == plen) head_rows.push_back(static_cast<uint32_t>(take - 1));
        double sa = 0.0, sc = 0.0;
        std::vector<ButterflyComm::TopPair> top5;
        auto out = model.forward_step(b_toks, b_refs, head_rows, &sa, &sc,
                                      sequential_reduce,
                                      (inspect_step == 0 && !head_rows.empty()) ? &top5 : nullptr);
        prefill_attn_ms += sa;
        prefill_comm_ms += sc;
        pos += take;
        if (!out.empty()) gen.push_back(out[0]);
      }
      const double ttft_ms = elapsed_ms(t0);
      double last_ms = ttft_ms;
      std::vector<double> itls;

      // Decode.
      for (int step = 1; step < req.max_tokens && pos < max_pos; ++step) {
        if (req.eos >= 0 && gen.back() == req.eos) break;
        double sa = 0.0, sc = 0.0;
        std::vector<ButterflyComm::TopPair> top5;
        const bool want_top5 = (step >= inspect_step - 1 && step <= inspect_step + 1);
        auto out = model.forward_step({gen.back()}, {{0, pos++}}, {0}, &sa, &sc,
                                      sequential_reduce, want_top5 ? &top5 : nullptr);
        if (rank == 0 && want_top5 && top5.size() >= 2) {
          std::printf("TOP5 step=%d reduce=%s margin=%.6f",
                      step, sequential_reduce ? "sequential" : "butterfly",
                      top5[0].val - top5[1].val);
          for (size_t k = 0; k < top5.size(); ++k) {
            std::printf(" t%zu=%d:%.6f", k + 1, top5[k].id, top5[k].val);
          }
          std::printf("\n");
          std::fflush(stdout);
        }
        decode_attn_ms += sa;
        decode_comm_ms += sc;
        const double now = elapsed_ms(t0);
        itls.push_back(now - last_ms);
        last_ms = now;
        gen.push_back(out[0]);
      }

      if (rank == 0) {
        double tpot_mean = 0.0, tpot_med = 0.0, tpot_p95 = 0.0, dec_tps = 0.0;
        if (!itls.empty()) {
          auto s = itls;
          std::sort(s.begin(), s.end());
          const size_t n = s.size();
          tpot_med = (n % 2 == 1) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
          tpot_p95 = s[static_cast<size_t>(std::min<double>(n - 1, std::ceil(0.95 * (n - 1))))];
          tpot_mean = (last_ms - ttft_ms) / static_cast<double>(n);
          dec_tps = 1000.0 / tpot_mean;
        }
        std::printf(
            "LONGCTX_REQ id=%d kv=%s max_pos=%d prompt_len=%d gen_len=%zu "
            "prefill_tok_s=%.2f ttft_ms=%.1f tpot_med_ms=%.1f tpot_p95_ms=%.1f "
            "decode_tok_s=%.3f complete_ms=%.1f prefill_attn_s=%.2f "
            "decode_attn_ms_per_tok=%.1f tokens=",
            req.id, use_f16_kv ? "f16" : "f32", max_pos, plen, gen.size(),
            (ttft_ms > 0 ? plen / (ttft_ms / 1000.0) : 0.0), ttft_ms, tpot_med,
            tpot_p95, dec_tps, last_ms, prefill_attn_ms / 1000.0,
            (itls.empty() ? 0.0 : decode_attn_ms / static_cast<double>(itls.size())));
        for (size_t i = 0; i < gen.size(); ++i) {
          std::printf("%s%d", (i == 0 ? "" : ","), gen[i]);
        }
        std::printf("\n");
        std::fflush(stdout);
      }
    }

    long rss_kib = 0, hwm_kib = 0;
    std::ifstream sf("/proc/self/status");
    std::string ln;
    while (std::getline(sf, ln)) {
      if (ln.rfind("VmRSS:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &rss_kib);
      if (ln.rfind("VmHWM:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &hwm_kib);
    }
    std::printf("RANK_MEM rank=%d rss_mib=%.1f hwm_mib=%.1f\n", rank,
                rss_kib / 1024.0, hwm_kib / 1024.0);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-longctx rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

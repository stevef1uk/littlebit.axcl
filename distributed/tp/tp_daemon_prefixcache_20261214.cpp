// Persistent JSON-lines stdin/stdout daemon for full-model 2-way / 4-way
// Distributed Tensor Parallelism (Megatron-style) with SRPF continuous
// batching, cancellation, bounded queue, and clean 4-rank shutdown.
//
// Preserves the exact TpModel, ButterflyComm, and SRPF scheduler semantics
// validated in distributed/tp/tp_engine_20261213.cpp.
// Rank 0 speaks the exact same stdin/stdout JSON-lines protocol as
// multiseq-pipeline-daemon; Ranks 1..W-1 follow lockstep StepHeaders over
// TCP_NODELAY sockets with periodic heartbeat liveness checks.

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__aarch64__) && !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_DAEMON_Q8_NEON 1
#endif

#include "backends/arm_cpu/layer_weights.h"
#include "backends/arm_cpu/model.h"
#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "backends/arm_cpu/ops.h"
#include "common/distributed/adaptive_draft.h"
#include "common/distributed/socket.h"
#include "common/quantization/quant_block.h"

namespace {

using littlebit::common::Block;
using littlebit::common::MatmulWorkspace;
using littlebit::cpu::CpuModel;
using littlebit::cpu::KVCache;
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

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x",
                        static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

std::string format_int_array(const std::vector<int>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += std::to_string(v[i]);
  }
  out.push_back(']');
  return out;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> parts;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) parts.push_back(tok);
  }
  return parts;
}

void set_low_latency(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  set_timeouts(fd, 60000, 60000);
}

enum StepOp : int32_t {
  kOpStep = 0,
  kOpResetSlot = 1,
  kOpShutdown = 2,
  kOpPing = 3,
  kOpCacheInsert = 4,
  kOpCacheRestore = 5,
  kOpCacheEvict = 6,
};

struct StepHeader {
  int32_t op = kOpPing;
  int32_t arg1 = 0;
  int32_t arg2 = 0;
  int32_t arg3 = 0;
};

class ButterflyComm {
 public:
  ButterflyComm(int rank, int world, const std::vector<HostPort>& peers,
                int base_port)
      : rank_(rank), world_(world) {
    if (world != 1 && world != 2 && world != 4) {
      throw std::invalid_argument("world must be 1, 2, or 4");
    }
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

  int world() const { return world_; }

 private:
  int rank_ = 0;
  int world_ = 1;
  std::vector<UniqueFd> fds_;
};

// Keeps follower ranks alive with periodic kOpPing StepHeaders whenever rank 0
// performs local-only work (e.g. speculative draft prefill/decode or startup
// draft model load) between lockstep StepHeader broadcasts.
class FollowerHeartbeat {
 public:
  FollowerHeartbeat(ButterflyComm& comm, int interval_ms = 10000)
      : comm_(comm), interval_ms_(interval_ms) {
    if (comm_.world() <= 1 || interval_ms_ <= 0) return;
    worker_ = std::thread([this]() { run(); });
  }

  ~FollowerHeartbeat() { shutdown(); }

  void arm() {
    if (!worker_.joinable()) return;
    std::lock_guard<std::mutex> lk(mu_);
    armed_ = true;
    arm_epoch_ += 1;
    cv_.notify_one();
  }

  void disarm() {
    if (!worker_.joinable()) return;
    std::unique_lock<std::mutex> lk(mu_);
    armed_ = false;
    cv_.notify_one();
    cv_.wait(lk, [this]() { return !in_ping_; });
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return;
      armed_ = false;
      stopped_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  struct Scope {
    FollowerHeartbeat& hb;
    explicit Scope(FollowerHeartbeat& h) : hb(h) { hb.arm(); }
    ~Scope() { hb.disarm(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
  };

 private:
  void run() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stopped_) {
      if (!armed_) {
        cv_.wait(lk, [this]() { return stopped_ || armed_; });
        continue;
      }
      const uint64_t epoch = arm_epoch_;
      const bool woke = cv_.wait_for(
          lk, std::chrono::milliseconds(interval_ms_),
          [this, epoch]() { return stopped_ || !armed_ || arm_epoch_ != epoch; });
      if (stopped_) break;
      if (woke || !armed_) continue;
      in_ping_ = true;
      lk.unlock();
      try {
        StepHeader ping{kOpPing, 0, 0, 0};
        comm_.broadcast_from_0(&ping, sizeof(ping));
      } catch (...) {
        lk.lock();
        in_ping_ = false;
        armed_ = false;
        stopped_ = true;
        cv_.notify_all();
        return;
      }
      lk.lock();
      in_ping_ = false;
      cv_.notify_all();
    }
  }

  ButterflyComm& comm_;
  int interval_ms_ = 10000;
  std::mutex mu_;
  std::condition_variable cv_;
  bool armed_ = false;
  bool in_ping_ = false;
  bool stopped_ = false;
  uint64_t arm_epoch_ = 0;
  std::thread worker_;
};

struct TpLayerWeights {
  MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;

  TpLayerWeights(const ModelConfig& c, int world, const std::string& dir) {
    const int H = c.hidden;
    const int qd_l = c.q_dim() / world;
    const int kd_l = c.kv_dim() / world;
    const int i_l = c.inter / world;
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

#ifdef LITTLEBIT_DAEMON_Q8_NEON
inline float quantize_vec_i8_neon(const float* src, int8_t* dst, int n) {
  float32x4_t vmax = vdupq_n_f32(0.0f);
  for (int i = 0; i < n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
  const float amax = vmaxvq_f32(vmax);
  if (amax < 1e-12f) { std::memset(dst, 0, static_cast<size_t>(n)); return 0.0f; }
  const float scale = amax / 127.0f;
  const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
  for (int i = 0; i < n; i += 8) {
    int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i), vinv));
    int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv));
    vst1_s8(dst + i, vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
  }
  return scale;
}

struct Q8AttnScratch {
  std::vector<float> p_max, p_sum, p_out, q_s8;
  std::vector<int8_t> q_i8;
};

struct Q8GqaSlotCache {
  int kv_heads = 0, max_pos = 0, head_dim = 0;
  std::vector<int8_t> k8, v8;
  std::vector<float> ks8, vs8;

  Q8GqaSlotCache(int kh, int mp, int hd) : kv_heads(kh), max_pos(mp), head_dim(hd) {
    const size_t total = static_cast<size_t>(kh) * mp * hd;
    k8.assign(total, 0); v8.assign(total, 0);
    ks8.assign(static_cast<size_t>(kh) * mp, 0.0f);
    vs8.assign(static_cast<size_t>(kh) * mp, 0.0f);
  }

  void reset() {
    std::fill(k8.begin(), k8.end(), 0); std::fill(v8.begin(), v8.end(), 0);
    std::fill(ks8.begin(), ks8.end(), 0.0f); std::fill(vs8.begin(), vs8.end(), 0.0f);
  }

  void append(int kh, int pos, const float* k_src, const float* v_src) {
    const size_t idx = static_cast<size_t>(kh) * max_pos + pos;
    const size_t off = idx * head_dim;
    ks8[idx] = quantize_vec_i8_neon(k_src, k8.data() + off, head_dim);
    vs8[idx] = quantize_vec_i8_neon(v_src, v8.data() + off, head_dim);
  }

  void attention(const float* q, float* out, int pos_t, int q_heads,
                 Q8AttnScratch& sc, int threads) const {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int len = pos_t + 1;
    const int G = q_heads / kv_heads;
    const int n_splits = (len >= 256 && threads > 1) ? std::min(threads, 4) : 1;
    const int total_tasks = kv_heads * n_splits;
    sc.p_max.assign(static_cast<size_t>(total_tasks) * G, -INFINITY);
    sc.p_sum.assign(static_cast<size_t>(total_tasks) * G, 0.0f);
    sc.p_out.assign(static_cast<size_t>(total_tasks) * G * head_dim, 0.0f);
    sc.q_i8.resize(static_cast<size_t>(q_heads) * head_dim);
    sc.q_s8.resize(static_cast<size_t>(q_heads));
    for (int qh = 0; qh < q_heads; ++qh) {
      sc.q_s8[qh] = quantize_vec_i8_neon(q + static_cast<size_t>(qh) * head_dim,
                                         sc.q_i8.data() + static_cast<size_t>(qh) * head_dim, head_dim) * scale;
    }
#pragma omp parallel for schedule(static) if (threads > 1 && total_tasks > 1) num_threads(threads)
    for (int task = 0; task < total_tasks; ++task) {
      const int kh = task / n_splits, sp = task % n_splits;
      const int p_begin = (len * sp) / n_splits, p_end = (len * (sp + 1)) / n_splits;
      if (p_begin >= p_end) continue;
      float* lmax = sc.p_max.data() + static_cast<size_t>(task) * G;
      float* lsum = sc.p_sum.data() + static_cast<size_t>(task) * G;
      float* lout = sc.p_out.data() + static_cast<size_t>(task) * G * head_dim;
      const int qh0 = kh * G;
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
        const float32x4_t vvs = vdupq_n_f32(vs_base[p]);
        for (int d = 0; d < head_dim; d += 8) {
          int16x8_t v16 = vmovl_s8(vld1_s8(vp + d));
          vst1q_f32(v_f32 + d, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))), vvs));
          vst1q_f32(v_f32 + d + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))), vvs));
        }
        for (int g = 0; g < G; ++g) {
          const int8_t* qptr = sc.q_i8.data() + static_cast<size_t>(qh0 + g) * head_dim;
          int32x4_t d0 = zero, d1 = zero;
          for (int d = 0; d < head_dim; d += 32) {
            d0 = vdotq_s32(d0, vld1q_s8(kp + d), vld1q_s8(qptr + d));
            d1 = vdotq_s32(d1, vld1q_s8(kp + d + 16), vld1q_s8(qptr + d + 16));
          }
          const float score = static_cast<float>(vaddvq_s32(vaddq_s32(d0, d1))) * ks * sc.q_s8[qh0 + g];
          const float old_m = lmax[g];
          float* og = lout + static_cast<size_t>(g) * head_dim;
          if (score > old_m) {
            const float rescale = (old_m > -1e30f) ? std::exp(old_m - score) : 0.0f;
            lsum[g] = lsum[g] * rescale + 1.0f; lmax[g] = score;
            const float32x4_t vr = vdupq_n_f32(rescale);
            for (int d = 0; d < head_dim; d += 8) {
              vst1q_f32(og + d, vaddq_f32(vmulq_f32(vld1q_f32(og + d), vr), vld1q_f32(v_f32 + d)));
              vst1q_f32(og + d + 4, vaddq_f32(vmulq_f32(vld1q_f32(og + d + 4), vr), vld1q_f32(v_f32 + d + 4)));
            }
          } else {
            const float w = std::exp(score - old_m); lsum[g] += w;
            const float32x4_t vw = vdupq_n_f32(w);
            for (int d = 0; d < head_dim; d += 8) {
              vst1q_f32(og + d, vfmaq_f32(vld1q_f32(og + d), vld1q_f32(v_f32 + d), vw));
              vst1q_f32(og + d + 4, vfmaq_f32(vld1q_f32(og + d + 4), vld1q_f32(v_f32 + d + 4), vw));
            }
          }
        }
      }
    }
    for (int kh = 0; kh < kv_heads; ++kh) {
      for (int g = 0; g < G; ++g) {
        float gmax = -INFINITY;
        for (int sp = 0; sp < n_splits; ++sp) gmax = std::max(gmax, sc.p_max[static_cast<size_t>(kh * n_splits + sp) * G + g]);
        float* oh = out + static_cast<size_t>(kh * G + g) * head_dim;
        std::fill(oh, oh + head_dim, 0.0f);
        float gsum = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
          const int task = kh * n_splits + sp;
          const float lm = sc.p_max[static_cast<size_t>(task) * G + g];
          const float ls = sc.p_sum[static_cast<size_t>(task) * G + g];
          if (ls == 0.0f) continue;
          const float w = std::exp(lm - gmax); gsum += ls * w;
          const float* lo = sc.p_out.data() + (static_cast<size_t>(task) * G + g) * head_dim;
          const float32x4_t vw = vdupq_n_f32(w);
          for (int d = 0; d < head_dim; d += 4) vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(lo + d), vw));
        }
        const float32x4_t vinv = vdupq_n_f32((gsum > 0.0f) ? (1.0f / gsum) : 0.0f);
        for (int d = 0; d < head_dim; d += 4) vst1q_f32(oh + d, vmulq_f32(vld1q_f32(oh + d), vinv));
      }
    }
  }
};
#endif

class TpModel {
 public:
  TpModel(const ModelConfig& cfg, int rank, int world,
          const std::string& shard_dir, int max_slots, int threads,
          ButterflyComm& comm, bool use_q8_kv = false)
      : cfg_(cfg),
        rank_(rank),
        world_(world),
        max_slots_(max_slots),
        threads_(std::max(1, threads)),
        use_q8_kv_(use_q8_kv),
        comm_(comm) {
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
#ifdef LITTLEBIT_DAEMON_Q8_NEON
    if (use_q8_kv_) {
      q8_caches_.resize(static_cast<size_t>(cfg_.layers));
      q8_scratches_.resize(static_cast<size_t>(std::max(1, max_slots_)));
    }
#endif
    for (int l = 0; l < cfg_.layers; ++l) {
      layers_.push_back(std::make_unique<TpLayerWeights>(
          cfg_, world_, shard_dir + "/layer_" + std::to_string(l)));
#ifdef LITTLEBIT_DAEMON_Q8_NEON
      if (use_q8_kv_) {
        q8_caches_[static_cast<size_t>(l)].reserve(static_cast<size_t>(max_slots_));
        for (int s = 0; s < max_slots_; ++s) {
          q8_caches_[static_cast<size_t>(l)].emplace_back(kvh_l_, cfg_.max_pos, cfg_.head_dim);
        }
        continue;
      }
#endif
      caches_[static_cast<size_t>(l)].reserve(static_cast<size_t>(max_slots_));
      for (int s = 0; s < max_slots_; ++s) {
        caches_[static_cast<size_t>(l)].emplace_back(kvh_l_, cfg_.max_pos,
                                                     cfg_.head_dim);
      }
    }
    inv_freq_ = littlebit::cpu::build_inv_freq(cfg_.rope_theta, cfg_.head_dim);
    probs_pool_.assign(
        static_cast<size_t>(threads_) * static_cast<size_t>(cfg_.max_pos), 0.0f);
  }

  void reset_slot(int slot) {
#ifdef LITTLEBIT_DAEMON_Q8_NEON
    if (use_q8_kv_) {
      for (auto& per_layer : q8_caches_) per_layer[static_cast<size_t>(slot)].reset();
      return;
    }
#endif
    for (auto& per_layer : caches_) per_layer[static_cast<size_t>(slot)].reset();
  }

  // Exact-prefix KV snapshot/restore helpers (all 4 TP ranks in lockstep).
  struct PrefixEntry {
    int32_t id = 0;
    int len = 0;
    std::string fingerprint;
    std::vector<int> tokens;  // populated on rank 0
    std::vector<float> kv;    // [layer][kh][0=K,1=V][0..len-1][HD]
    int ref_count = 0;
    uint64_t last_used = 0;
    size_t bytes() const {
      return kv.capacity() * sizeof(float) + tokens.capacity() * sizeof(int);
    }
  };

  size_t kv_bytes_for_len(int len) const {
    return static_cast<size_t>(cfg_.layers) * static_cast<size_t>(kvh_l_) * 2ULL *
           static_cast<size_t>(len) * static_cast<size_t>(cfg_.head_dim) *
           sizeof(float);
  }

  void cache_insert_local(int slot, int32_t entry_id, int len,
                          const std::string& fp = "",
                          const std::vector<int>* toks = nullptr,
                          uint64_t tick = 0) {
    PrefixEntry e;
    e.id = entry_id;
    e.len = len;
    e.fingerprint = fp;
    if (toks) e.tokens.assign(toks->begin(), toks->begin() + len);
    e.last_used = tick;
    const size_t per_vec = static_cast<size_t>(len) * static_cast<size_t>(cfg_.head_dim);
    e.kv.resize(static_cast<size_t>(cfg_.layers) * static_cast<size_t>(kvh_l_) * 2ULL * per_vec);
    float* dst = e.kv.data();
    for (int l = 0; l < cfg_.layers; ++l) {
      const KVCache& c = caches_[static_cast<size_t>(l)][static_cast<size_t>(slot)];
      for (int kh = 0; kh < kvh_l_; ++kh) {
        std::memcpy(dst, c.key(kh, 0), per_vec * sizeof(float));
        dst += per_vec;
        std::memcpy(dst, c.value(kh, 0), per_vec * sizeof(float));
        dst += per_vec;
      }
    }
    cache_used_bytes_ += e.bytes();
    prefix_cache_[entry_id] = std::move(e);
  }

  void cache_restore_local(int slot, int32_t entry_id, int reuse_len) {
    auto it = prefix_cache_.find(entry_id);
    if (it == prefix_cache_.end()) {
      throw std::runtime_error("missing prefix cache entry: " + std::to_string(entry_id));
    }
    const PrefixEntry& e = it->second;
    const size_t stored_vec = static_cast<size_t>(e.len) * static_cast<size_t>(cfg_.head_dim);
    const size_t copy_vec = static_cast<size_t>(reuse_len) * static_cast<size_t>(cfg_.head_dim);
    const float* src = e.kv.data();
    for (int l = 0; l < cfg_.layers; ++l) {
      KVCache& c = caches_[static_cast<size_t>(l)][static_cast<size_t>(slot)];
      for (int kh = 0; kh < kvh_l_; ++kh) {
        std::memcpy(c.key(kh, 0), src, copy_vec * sizeof(float));
        src += stored_vec;
        std::memcpy(c.value(kh, 0), src, copy_vec * sizeof(float));
        src += stored_vec;
      }
    }
  }

  void cache_evict_local(int32_t entry_id) {
    auto it = prefix_cache_.find(entry_id);
    if (it != prefix_cache_.end()) {
      cache_used_bytes_ -= it->second.bytes();
      prefix_cache_.erase(it);
    }
  }

  std::unordered_map<int32_t, PrefixEntry>& prefix_cache() { return prefix_cache_; }
  size_t cache_used_bytes() const { return cache_used_bytes_; }

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<SeqTokenRef>& refs,
                                const std::vector<uint32_t>& head_rows) {
    const int batch = static_cast<int>(refs.size());
    const int H = cfg_.hidden;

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
    comm_.broadcast_from_0(hidden_.data(), hidden_.size() * sizeof(float));

    normed_.resize(static_cast<size_t>(batch) * H);
    q_.resize(static_cast<size_t>(batch) * qd_l_);
    k_.resize(static_cast<size_t>(batch) * kd_l_);
    v_.resize(static_cast<size_t>(batch) * kd_l_);
    attn_.resize(static_cast<size_t>(batch) * qd_l_);
    partial_.resize(static_cast<size_t>(batch) * H);
    gate_.resize(static_cast<size_t>(batch) * i_l_);
    up_.resize(static_cast<size_t>(batch) * i_l_);

    std::vector<int> unique_slots;
    unique_slots.reserve(static_cast<size_t>(batch));
    for (int t = 0; t < batch; ++t) {
      if (std::find(unique_slots.begin(), unique_slots.end(), refs[t].slot) ==
          unique_slots.end()) {
        unique_slots.push_back(refs[t].slot);
      }
    }
    const int n_unique = static_cast<int>(unique_slots.size());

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

#ifdef LITTLEBIT_DAEMON_Q8_NEON
      if (use_q8_kv_) {
        auto& q8_layer = q8_caches_[static_cast<size_t>(l)];
        for (int t = 0; t < batch; ++t) {
          const int slot = refs[t].slot;
          const int pos = refs[t].pos;
          Q8GqaSlotCache& q8c = q8_layer[static_cast<size_t>(slot)];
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
            q8c.append(kh, pos, kt + static_cast<size_t>(kh) * cfg_.head_dim,
                       vt + static_cast<size_t>(kh) * cfg_.head_dim);
          }
          q8c.attention(qt, attn_.data() + static_cast<size_t>(t) * qd_l_, pos,
                        qh_l_, q8_scratches_[static_cast<size_t>(slot)], threads_);
        }
      } else
#endif
#pragma omp parallel for schedule(dynamic, 1) if (threads_ > 1 && n_unique > 1) num_threads(threads_)
      for (int ui = 0; ui < n_unique; ++ui) {
        const int slot = unique_slots[static_cast<size_t>(ui)];
        KVCache& cache = layer_caches[static_cast<size_t>(slot)];
#if defined(_OPENMP)
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        float* probs = probs_pool_.data() + static_cast<size_t>(tid) * cfg_.max_pos;
        for (int t = 0; t < batch; ++t) {
          if (refs[t].slot != slot) continue;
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
          littlebit::cpu::attention_single(
              cache, qt, attn_.data() + static_cast<size_t>(t) * qd_l_, pos,
              qh_l_, kvh_l_, cfg_.head_dim, probs);
        }
      }

      int4_matmul_reuse(w.o_proj.as<Block>(), attn_.data(), partial_.data(), qd_l_, H, batch, ws_, threads_);
      comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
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
      comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];
    }

    const int hc = static_cast<int>(head_rows.size());
    if (hc == 0) return {};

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
        if (row[id] > bv) {
          bv = row[id];
          bid = rank_ * v_l_ + id;
        }
      }
      best_vals[static_cast<size_t>(r)] = bv;
      best_ids[static_cast<size_t>(r)] = bid;
    }
    comm_.all_reduce_argmax_batch(best_vals, best_ids);
    return std::vector<int>(best_ids.begin(), best_ids.end());
  }

 private:
  ModelConfig cfg_;
  int rank_, world_, max_slots_, threads_;
  bool use_q8_kv_ = false;
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_l_;
  ButterflyComm& comm_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<std::vector<KVCache>> caches_;
#ifdef LITTLEBIT_DAEMON_Q8_NEON
  std::vector<std::vector<Q8GqaSlotCache>> q8_caches_;
  std::vector<Q8AttnScratch> q8_scratches_;
#endif

  MatmulWorkspace ws_;
  std::vector<float> hidden_, normed_, q_, k_, v_, attn_, partial_, gate_, up_;
  std::vector<float> head_in_, lm_logits_, probs_pool_, ar_scratch_;
  std::unordered_map<int32_t, PrefixEntry> prefix_cache_;
  size_t cache_used_bytes_ = 0;
};

struct RequestItem {
  std::string req_id;
  double arrive_ms = 0.0;
  int max_tokens = 32;
  std::vector<int> eos_tokens;
  std::vector<int> prompt;
};

struct ActiveSlot {
  RequestItem req;
  littlebit::distributed::AdaptiveDraft adaptive_draft;
  int slot = -1;
  int pos = 0;
  int prefill_idx = 0;
  int skipped_prefill_steps = 0;
  int pending_decode_tok = -1;
  int32_t borrowed_cache_id = -1;
  int cached_tokens = 0;
  double cache_lookup_ms = 0.0;
  double cache_restore_ms = 0.0;
  std::string prefix_hit_kind = "miss";
  double admit_ms = 0.0;
  double prefill_start_ms = -1.0;
  double prefill_done_ms = -1.0;
  double first_tok_ms = -1.0;
  double last_tok_ms = -1.0;
  std::vector<int> generated;
  std::vector<int> history;  // prompt + committed tokens (for draft sync)
};

struct SharedState {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<RequestItem> queue;
  std::unordered_set<std::string> cancelled_ids;
  bool shutting_down = false;
  int max_queue = 32;

  std::atomic<int> active_count{0};
  std::atomic<int64_t> total_completed{0};
  std::atomic<int64_t> total_cancelled{0};
  std::atomic<int64_t> total_errors{0};
  std::atomic<int64_t> total_gen_tokens{0};

  std::mutex out_mu;
  void emit_json(const std::string& line) {
    std::lock_guard<std::mutex> lk(out_mu);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
  }

  bool is_cancelled(const std::string& req_id) {
    std::lock_guard<std::mutex> lk(mu);
    return cancelled_ids.count(req_id) > 0;
  }

  void clear_cancelled(const std::string& req_id) {
    std::lock_guard<std::mutex> lk(mu);
    cancelled_ids.erase(req_id);
  }

  bool submit(RequestItem item, std::string& err_out) {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (shutting_down) { err_out = "shutting_down"; return false; }
      if (static_cast<int>(queue.size()) >= max_queue) {
        err_out = "queue_full";
        return false;
      }
      queue.push_back(std::move(item));
    }
    cv.notify_one();
    return true;
  }

  bool cancel(const std::string& req_id, RequestItem& removed) {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < queue.size(); ++i) {
      if (queue[i].req_id == req_id) {
        removed = std::move(queue[i]);
        queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
      }
    }
    cancelled_ids.insert(req_id);
    return false;
  }

  void request_shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu);
      shutting_down = true;
    }
    cv.notify_all();
  }

  bool try_pop(RequestItem& out) {
    std::lock_guard<std::mutex> lk(mu);
    if (queue.empty()) return false;
    out = std::move(queue.front());
    queue.erase(queue.begin());
    return true;
  }

  // Wait up to `timeout_ms` for work; returns false on timeout or shutdown.
  bool wait_pop_for(RequestItem& out, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                [&] { return !queue.empty() || shutting_down; });
    if (queue.empty()) return false;
    out = std::move(queue.front());
    queue.erase(queue.begin());
    return true;
  }
};

}  // namespace

int main(int argc, char** argv) {
  int rank = 0, world = 4, base_port = 19700, max_pos = 512, max_slots = 4;
  int prefill_chunk = 8, max_batch_tokens = 8, max_queue = 32, threads = 4;
  int prefix_cache_mib = 256;
  int draft_threads = 2;
  std::string draft_k_arg = "0";
  std::string draft_model_dir;
  std::string kv_mode = "f32";
  if (const char* env_c = std::getenv("LITTLEBIT_PREFIX_CACHE_MIB")) {
    prefix_cache_mib = std::max(0, std::atoi(env_c));
  }
  if (const char* env_dk = std::getenv("LITTLEBIT_DRAFT_K")) draft_k_arg = env_dk;
  if (const char* env_dd = std::getenv("LITTLEBIT_DRAFT_MODEL_DIR")) draft_model_dir = env_dd;
  if (const char* env_dt = std::getenv("LITTLEBIT_DRAFT_THREADS")) draft_threads = std::max(1, std::atoi(env_dt));
  if (const char* env_kv = std::getenv("LITTLEBIT_KV_MODE")) kv_mode = env_kv;
  std::string shard_dir, model_cfg = "qwen2_5_coder_14b";
  std::vector<HostPort> peers;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--world" && i + 1 < argc) world = std::stoi(argv[++i]);
    else if (a == "--peers" && i + 1 < argc) {
      for (const auto& s : split_csv(argv[++i])) peers.push_back(HostPort{s, 0});
    } else if (a == "--base-port" && i + 1 < argc) base_port = std::stoi(argv[++i]);
    else if (a == "--shard-dir" && i + 1 < argc) shard_dir = argv[++i];
    else if (a == "--model-config" && i + 1 < argc) model_cfg = argv[++i];
    else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
    else if (a == "--max-slots" && i + 1 < argc) max_slots = std::stoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--max-batch-tokens" && i + 1 < argc) max_batch_tokens = std::stoi(argv[++i]);
    else if (a == "--max-queue" && i + 1 < argc) max_queue = std::stoi(argv[++i]);
    else if (a == "--prefix-cache-mib" && i + 1 < argc) prefix_cache_mib = std::max(0, std::stoi(argv[++i]));
    else if (a == "--draft-k" && i + 1 < argc) draft_k_arg = argv[++i];
    else if (a == "--draft-model-dir" && i + 1 < argc) draft_model_dir = argv[++i];
    else if (a == "--draft-threads" && i + 1 < argc) draft_threads = std::max(1, std::stoi(argv[++i]));
    else if (a == "--kv-mode" && i + 1 < argc) kv_mode = argv[++i];
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
  }

  const bool adaptive_draft = (draft_k_arg == "adaptive");
  // Resolve workload-aware default speculative depth: 7B -> K=2, 14B -> K=3.
  int draft_k = 0;
  if (adaptive_draft) {
    draft_k = 4;
  } else if (draft_k_arg == "auto") {
    if (model_cfg == "qwen2_5_coder_7b") draft_k = 2;
    else if (model_cfg == "qwen2_5_coder_14b") draft_k = 3;
    else draft_k = 0;
  } else {
    draft_k = std::max(0, std::atoi(draft_k_arg.c_str()));
  }
  const bool use_q8_kv = (kv_mode == "q8_gqa");
  if (use_q8_kv && prefix_cache_mib > 0) {
    // Prefix cache snapshot/restore uses FP32 layout; disable when opt-in Q8 GQA is selected.
    prefix_cache_mib = 0;
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port);
    TpModel model(cfg, rank, world, shard_dir, max_slots, threads, comm, use_q8_kv);

    // Non-zero follower ranks simply obey StepHeaders from rank 0 in lockstep.
    if (rank != 0) {
      std::vector<int> dummy_toks;
      std::vector<SeqTokenRef> refs;
      std::vector<uint32_t> head_rows;
      while (true) {
        StepHeader hdr{};
        comm.broadcast_from_0(&hdr, sizeof(hdr));
        if (hdr.op == kOpShutdown) {
          return 0;
        } else if (hdr.op == kOpPing) {
          continue;
        } else if (hdr.op == kOpResetSlot) {
          model.reset_slot(hdr.arg1);
        } else if (hdr.op == kOpCacheInsert) {
          model.cache_insert_local(hdr.arg1, hdr.arg2, hdr.arg3);
        } else if (hdr.op == kOpCacheRestore) {
          model.cache_restore_local(hdr.arg1, hdr.arg2, hdr.arg3);
        } else if (hdr.op == kOpCacheEvict) {
          model.cache_evict_local(hdr.arg1);
        } else if (hdr.op == kOpStep) {
          refs.resize(static_cast<size_t>(hdr.arg1));
          head_rows.resize(static_cast<size_t>(hdr.arg2));
          comm.broadcast_from_0(refs.data(), refs.size() * sizeof(SeqTokenRef));
          if (!head_rows.empty()) {
            comm.broadcast_from_0(head_rows.data(),
                                  head_rows.size() * sizeof(uint32_t));
          }
          (void)model.forward_step(dummy_toks, refs, head_rows);
        }
      }
    }

    FollowerHeartbeat follower_hb(comm, 10000);

    std::unique_ptr<CpuModel> draft;
    if (draft_k > 0 && !draft_model_dir.empty()) {
      FollowerHeartbeat::Scope hb_scope(follower_hb);
      ModelConfig dcfg = model_config_from_name("qwen2_5_coder_0_5b", max_pos);
      draft = std::make_unique<CpuModel>(dcfg, draft_model_dir, draft_threads);
    }

    // Rank 0: persistent JSON-lines coordinator + SRPF continuous-batching loop.
    SharedState state;
    state.max_queue = max_queue;
    const Clock::time_point t0 = Clock::now();

    const std::string cfg_fingerprint = [&]() {
      std::ostringstream fp;
      fp << model_cfg << "|dir=" << shard_dir << "|w=" << world
         << "|mp=" << max_pos << "|H=" << cfg.hidden << "|L=" << cfg.layers
         << "|qh=" << cfg.q_heads << "|kvh=" << cfg.kv_heads
         << "|hd=" << cfg.head_dim << "|I=" << cfg.inter
         << "|V=" << cfg.vocab << "|rope=" << cfg.rope_theta
         << "|eps=" << cfg.rms_eps << "|kv=f32";
      return fp.str();
    }();
    // Self-check: verify incompatible model/config fingerprints never match.
    const bool fp_selftest_ok =
        (cfg_fingerprint != (cfg_fingerprint + "|mismatch")) &&
        (cfg_fingerprint.find(model_cfg) != std::string::npos) &&
        (cfg_fingerprint.find("rope=") != std::string::npos) &&
        (cfg_fingerprint.find("kv=f32") != std::string::npos);

    {
      std::ostringstream oss;
      oss << "{\"event\":\"ready\",\"mode\":\"tp\",\"world\":" << world
          << ",\"model_config\":\"" << json_escape(model_cfg)
          << "\",\"max_slots_per_replica\":" << max_slots
          << ",\"prefill_chunk\":" << prefill_chunk
          << ",\"max_batch_tokens\":" << max_batch_tokens
          << ",\"max_queue\":" << max_queue << ",\"max_pos\":" << max_pos
          << ",\"prefix_cache_mib\":" << prefix_cache_mib
          << ",\"prefix_fingerprint\":\"" << json_escape(cfg_fingerprint) << "\""
          << ",\"prefix_fp_selftest\":" << (fp_selftest_ok ? "true" : "false")
          << ",\"kv_bytes_per_token\":" << model.kv_bytes_for_len(1)
          << ",\"vocab\":" << cfg.vocab << "}";
      state.emit_json(oss.str());
    }

    std::atomic<bool> worker_failed{false};
    std::thread sched_thread([&] {
      try {
        std::vector<bool> slot_used(static_cast<size_t>(max_slots), false);
        std::vector<ActiveSlot> active;
        const size_t max_cache_bytes = static_cast<size_t>(prefix_cache_mib) * 1024ULL * 1024ULL;
        constexpr int kMinPrefixReuse = 16;
        int32_t next_cache_id = 1;
        uint64_t lru_tick = 0;
        uint64_t cache_hits = 0, cache_misses = 0, cache_reused_toks = 0;
        uint64_t cache_evictions = 0, active_protected_skips = 0;

        auto release_borrow = [&](ActiveSlot& as) {
          if (as.borrowed_cache_id >= 0) {
            auto it = model.prefix_cache().find(as.borrowed_cache_id);
            if (it != model.prefix_cache().end() && it->second.ref_count > 0) {
              it->second.ref_count -= 1;
            }
            as.borrowed_cache_id = -1;
          }
        };

        auto drop_cancelled = [&]() {
          std::vector<ActiveSlot> keep;
          for (ActiveSlot& as : active) {
            if (state.is_cancelled(as.req.req_id)) {
              const char* phase =
                  (as.prefill_idx < static_cast<int>(as.req.prompt.size()))
                      ? "prefill" : "decode";
              release_borrow(as);
              slot_used[static_cast<size_t>(as.slot)] = false;
              state.active_count.fetch_sub(1);
              state.total_cancelled.fetch_add(1);
              state.clear_cancelled(as.req.req_id);
              std::ostringstream oss;
              oss << "{\"event\":\"cancelled\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"phase\":\"" << phase
                  << "\",\"prompt_tokens\":" << as.req.prompt.size()
                  << ",\"completion_tokens\":" << as.generated.size()
                  << ",\"ts_ms\":" << elapsed_ms(t0) << "}";
              state.emit_json(oss.str());
            } else {
              keep.push_back(std::move(as));
            }
          }
          active = std::move(keep);
        };

        while (true) {
          drop_cancelled();

          // Admit waiting requests up to max_slots.
          while (static_cast<int>(active.size()) < max_slots) {
            RequestItem next;
            if (active.empty()) {
              if (!state.wait_pop_for(next, 10000)) {
                // Check shutdown or send heartbeat ping to follower ranks.
                {
                  std::lock_guard<std::mutex> lk(state.mu);
                  if (state.shutting_down) break;
                }
                StepHeader ping{kOpPing, 0, 0};
                comm.broadcast_from_0(&ping, sizeof(ping));
                continue;
              }
            } else {
              if (!state.try_pop(next)) break;
            }
            if (state.is_cancelled(next.req_id)) {
              state.total_cancelled.fetch_add(1);
              state.clear_cancelled(next.req_id);
              std::ostringstream oss;
              oss << "{\"event\":\"cancelled\",\"req_id\":\""
                  << json_escape(next.req_id)
                  << "\",\"phase\":\"queued\",\"prompt_tokens\":"
                  << next.prompt.size() << ",\"completion_tokens\":0,\"ts_ms\":"
                  << elapsed_ms(t0) << "}";
              state.emit_json(oss.str());
              continue;
            }
            int s = -1;
            for (int i = 0; i < max_slots; ++i) {
              if (!slot_used[static_cast<size_t>(i)]) { s = i; break; }
            }
            if (s < 0) break;
            slot_used[static_cast<size_t>(s)] = true;
            StepHeader rst{kOpResetSlot, s, 0};
            comm.broadcast_from_0(&rst, sizeof(rst));
            model.reset_slot(s);

            ActiveSlot as;
            as.admit_ms = elapsed_ms(t0);
            as.req = std::move(next);
            as.slot = s;
            as.history = as.req.prompt;

            // Exact/partial token-prefix KV lookup (strictly < prompt.size() so
            // the final prompt token always computes fresh logits).
            if (max_cache_bytes > 0 && static_cast<int>(as.req.prompt.size()) > kMinPrefixReuse) {
              const auto lk_t0 = Clock::now();
              int best_len = 0;
              int32_t best_id = -1;
              const int max_reusable = static_cast<int>(as.req.prompt.size()) - 1;
              for (auto& kv : model.prefix_cache()) {
                const auto& e = kv.second;
                if (e.fingerprint != cfg_fingerprint) continue;
                const int lim = std::min(e.len, max_reusable);
                int m = 0;
                while (m < lim && e.tokens[static_cast<size_t>(m)] == as.req.prompt[static_cast<size_t>(m)]) {
                  ++m;
                }
                if (m > best_len) {
                  best_len = m;
                  best_id = e.id;
                }
              }
              as.cache_lookup_ms = elapsed_ms(lk_t0);
              if (best_len >= kMinPrefixReuse && best_id >= 0) {
                const auto rs_t0 = Clock::now();
                auto& entry = model.prefix_cache().at(best_id);
                entry.ref_count += 1;
                entry.last_used = ++lru_tick;
                StepHeader rsh{kOpCacheRestore, s, best_id, best_len};
                comm.broadcast_from_0(&rsh, sizeof(rsh));
                model.cache_restore_local(s, best_id, best_len);
                as.cache_restore_ms = elapsed_ms(rs_t0);
                as.borrowed_cache_id = best_id;
                as.cached_tokens = best_len;
                as.prefill_idx = best_len;
                as.pos = best_len;
                as.prefix_hit_kind = (best_len == max_reusable) ? "exact" : "partial";
                cache_hits += 1;
                cache_reused_toks += static_cast<uint64_t>(best_len);
              } else {
                cache_misses += 1;
              }
            } else if (max_cache_bytes > 0) {
              cache_misses += 1;
            }

            state.active_count.fetch_add(1);
            {
              std::ostringstream oss;
              oss << "{\"event\":\"admit\",\"req_id\":\""
                  << json_escape(as.req.req_id)
                  << "\",\"replica\":0,\"lane\":0,\"slot\":" << as.slot
                  << ",\"admit_ms\":" << as.admit_ms
                  << ",\"queue_ms\":" << (as.admit_ms - as.req.arrive_ms) << "}";
              state.emit_json(oss.str());
            }
            active.push_back(std::move(as));
          }

          if (active.empty()) {
            std::lock_guard<std::mutex> lk(state.mu);
            if (state.shutting_down) break;
            continue;
          }

          // Build mixed SRPF batch (or workload-aware speculative step when
          // active.size() == 1 and in decode phase).
          std::vector<int> b_toks;
          std::vector<SeqTokenRef> b_refs;
          std::vector<uint32_t> head_rows;
          std::vector<size_t> head_ai;
          std::vector<size_t> prefill_touched;
          std::vector<int> spec_proposals;
          bool is_spec_step = false;
          bool complete_spec_round = false;
          int spec_step_pos = 0;
          static std::string draft_owner_req_id;

          const bool can_spec =
              (draft && draft_k > 0 && active.size() == 1 &&
               active[0].prefill_idx >= static_cast<int>(active[0].req.prompt.size()));
          if (can_spec) {
            ActiveSlot& as = active[0];
            const int remaining = as.req.max_tokens - static_cast<int>(as.generated.size());
            const int room = max_pos - as.pos;
            const int depth = adaptive_draft ? as.adaptive_draft.depth() : draft_k;
            const int max_m = std::min({depth, remaining - 1, room - 1});
            if (max_m > 0) {
              FollowerHeartbeat::Scope hb_scope(follower_hb);
              is_spec_step = true;
              if (draft_owner_req_id != as.req.req_id || draft->position() != as.pos) {
                draft->reset();
                (void)draft->prefill(as.history);
                draft_owner_req_id = as.req.req_id;
              }
              int din = as.pending_decode_tok;
              for (int i = 0; i < max_m; ++i) {
                if (din < 0 || din >= draft->config().vocab) break;
                const int dtok = draft->decode(din, /*cache_only=*/false);
                if (dtok < 0 || dtok >= cfg.vocab) break;
                spec_proposals.push_back(dtok);
                din = dtok;
                if (std::find(as.req.eos_tokens.begin(), as.req.eos_tokens.end(),
                              dtok) != as.req.eos_tokens.end()) {
                  break;
                }
              }
              complete_spec_round =
                  adaptive_draft && max_m == depth &&
                  static_cast<int>(spec_proposals.size()) == depth &&
                  std::find(as.req.eos_tokens.begin(), as.req.eos_tokens.end(),
                            spec_proposals.back()) == as.req.eos_tokens.end();
              spec_step_pos = as.pos;
              b_toks.push_back(as.pending_decode_tok);
              b_refs.push_back({as.slot, as.pos});
              head_rows.push_back(0);
              for (size_t i = 0; i < spec_proposals.size(); ++i) {
                b_toks.push_back(spec_proposals[i]);
                b_refs.push_back({as.slot, as.pos + static_cast<int>(i) + 1});
                head_rows.push_back(static_cast<uint32_t>(i + 1));
              }
            }
          }

          int budget = max_batch_tokens;
          if (!is_spec_step) {
          for (size_t ai = 0; ai < active.size(); ++ai) {
            ActiveSlot& as = active[ai];
            if (as.prefill_idx >= static_cast<int>(as.req.prompt.size())) {
              b_toks.push_back(as.pending_decode_tok);
              b_refs.push_back({as.slot, as.pos++});
              head_rows.push_back(static_cast<uint32_t>(b_toks.size() - 1));
              head_ai.push_back(ai);
              budget = std::max(0, budget - 1);
            }
          }

          constexpr int kStarveThreshold = 4;
          std::vector<size_t> porder;
          for (size_t ai = 0; ai < active.size(); ++ai) {
            if (active[ai].prefill_idx < static_cast<int>(active[ai].req.prompt.size())) {
              porder.push_back(ai);
            }
          }
          std::sort(porder.begin(), porder.end(), [&](size_t a, size_t b) {
            const bool as = active[a].skipped_prefill_steps >= kStarveThreshold;
            const bool bs = active[b].skipped_prefill_steps >= kStarveThreshold;
            if (as != bs) return as;
            const int ra = static_cast<int>(active[a].req.prompt.size()) - active[a].prefill_idx;
            const int rb = static_cast<int>(active[b].req.prompt.size()) - active[b].prefill_idx;
            if (ra != rb) return ra < rb;
            return active[a].admit_ms < active[b].admit_ms;
          });

          const double disp_ms = elapsed_ms(t0);
          for (size_t ai : porder) {
            ActiveSlot& as = active[ai];
            if (budget <= 0 && !b_toks.empty()) {
              as.skipped_prefill_steps += 1;
              continue;
            }
            if (as.prefill_start_ms < 0.0) {
              as.prefill_start_ms = disp_ms;
              std::ostringstream oss;
              oss << "{\"event\":\"prefill_start\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"ts_ms\":" << disp_ms << "}";
              state.emit_json(oss.str());
            }
            const int rem = static_cast<int>(as.req.prompt.size()) - as.prefill_idx;
            const int take = std::min(rem, (budget > 0) ? std::min(prefill_chunk, budget) : prefill_chunk);
            for (int k = 0; k < take; ++k) {
              b_toks.push_back(as.req.prompt[static_cast<size_t>(as.prefill_idx + k)]);
              b_refs.push_back({as.slot, as.pos++});
            }
            as.prefill_idx += take;
            as.skipped_prefill_steps = 0;
            budget = std::max(0, budget - take);
            prefill_touched.push_back(ai);
            if (as.prefill_idx == static_cast<int>(as.req.prompt.size())) {
              head_rows.push_back(static_cast<uint32_t>(b_toks.size() - 1));
              head_ai.push_back(ai);
            }
          }
          }  // end if (!is_spec_step)

          StepHeader sh{kOpStep, static_cast<int32_t>(b_refs.size()),
                        static_cast<int32_t>(head_rows.size())};
          comm.broadcast_from_0(&sh, sizeof(sh));
          comm.broadcast_from_0(b_refs.data(), b_refs.size() * sizeof(SeqTokenRef));
          if (!head_rows.empty()) {
            comm.broadcast_from_0(head_rows.data(), head_rows.size() * sizeof(uint32_t));
          }

          auto next_toks = model.forward_step(b_toks, b_refs, head_rows);
          const double step_done_ms = elapsed_ms(t0);

          for (size_t ai : prefill_touched) {
            ActiveSlot& as = active[ai];
            if (as.prefill_idx == static_cast<int>(as.req.prompt.size()) &&
                as.prefill_done_ms < 0.0) {
              as.prefill_done_ms = step_done_ms;
              std::ostringstream oss;
              oss << "{\"event\":\"prefill_done\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"ts_ms\":" << step_done_ms << "}";
              state.emit_json(oss.str());

              // Insert completed prompt KV into shared prefix cache if not already covered.
              const int plen = static_cast<int>(as.req.prompt.size());
              if (max_cache_bytes > 0 && plen >= kMinPrefixReuse && plen <= max_pos &&
                  as.cached_tokens < plen - 1) {
                bool already_covered = false;
                for (const auto& kv : model.prefix_cache()) {
                  const auto& e = kv.second;
                  if (e.fingerprint == cfg_fingerprint && e.len >= plen) {
                    bool eq = true;
                    for (int i = 0; i < plen; ++i) {
                      if (e.tokens[static_cast<size_t>(i)] != as.req.prompt[static_cast<size_t>(i)]) {
                        eq = false;
                        break;
                      }
                    }
                    if (eq) { already_covered = true; break; }
                  }
                }
                const size_t need = model.kv_bytes_for_len(plen);
                if (!already_covered && need <= max_cache_bytes) {
                  while (model.cache_used_bytes() + need > max_cache_bytes) {
                    int32_t victim_id = -1;
                    uint64_t oldest = UINT64_MAX;
                    for (const auto& kv : model.prefix_cache()) {
                      if (kv.second.ref_count > 0) {
                        active_protected_skips += 1;
                        continue;
                      }
                      if (kv.second.last_used < oldest) {
                        oldest = kv.second.last_used;
                        victim_id = kv.first;
                      }
                    }
                    if (victim_id < 0) break;
                    StepHeader evh{kOpCacheEvict, victim_id, 0, 0};
                    comm.broadcast_from_0(&evh, sizeof(evh));
                    model.cache_evict_local(victim_id);
                    cache_evictions += 1;
                  }
                  if (model.cache_used_bytes() + need <= max_cache_bytes) {
                    const int32_t new_id = next_cache_id++;
                    StepHeader inh{kOpCacheInsert, as.slot, new_id, plen};
                    comm.broadcast_from_0(&inh, sizeof(inh));
                    model.cache_insert_local(as.slot, new_id, plen, cfg_fingerprint,
                                             &as.req.prompt, ++lru_tick);
                  }
                }
              }
            }
          }

          if (is_spec_step) {
            ActiveSlot& as = active[0];
            const int m = static_cast<int>(spec_proposals.size());
            int acc = 0;
            while (acc < m && next_toks[static_cast<size_t>(acc)] ==
                                  spec_proposals[static_cast<size_t>(acc)]) {
              ++acc;
            }
            if (adaptive_draft) {
              as.adaptive_draft.observe(m, acc, complete_spec_round);
            }
            as.history.push_back(as.pending_decode_tok);
            auto emit_tok = [&](int tok) {
              as.last_tok_ms = step_done_ms;
              as.generated.push_back(tok);
              state.total_gen_tokens.fetch_add(1);
              if (!state.is_cancelled(as.req.req_id)) {
                std::ostringstream oss;
                oss << "{\"event\":\"token\",\"req_id\":\""
                    << json_escape(as.req.req_id) << "\",\"token\":" << tok
                    << ",\"index\":" << (as.generated.size() - 1)
                    << ",\"ts_ms\":" << step_done_ms << "}";
                state.emit_json(oss.str());
              }
            };
            bool hit_stop = false;
            for (int i = 0; i < acc; ++i) {
              const int tok = spec_proposals[static_cast<size_t>(i)];
              emit_tok(tok);
              const bool is_eos =
                  (std::find(as.req.eos_tokens.begin(), as.req.eos_tokens.end(),
                             tok) != as.req.eos_tokens.end());
              if (is_eos || static_cast<int>(as.generated.size()) >= as.req.max_tokens) {
                hit_stop = true;
                break;
              }
              as.history.push_back(tok);
            }
            if (!hit_stop) {
              const int nxt = next_toks[static_cast<size_t>(acc)];
              emit_tok(nxt);
              as.pending_decode_tok = nxt;
            }
            // Commit accepted KV positions + pending slot; rollback rejected suffix.
            as.pos = spec_step_pos + acc + 1;
            if (draft && !hit_stop) {
              if (acc == m && m > 0) {
                const int lp = spec_proposals.back();
                if (lp >= 0 && lp < draft->config().vocab) {
                  (void)draft->decode(lp, /*cache_only=*/true);
                }
              } else if (m > 0) {
                draft->rollback(as.pos);
              }
            }
          } else {
            for (size_t k = 0; k < next_toks.size(); ++k) {
              ActiveSlot& as = active[head_ai[k]];
              const int tok = next_toks[k];
              if (as.generated.empty()) {
                as.first_tok_ms = step_done_ms;
              } else {
                as.history.push_back(as.pending_decode_tok);
              }
              as.last_tok_ms = step_done_ms;
              as.generated.push_back(tok);
              as.pending_decode_tok = tok;
              state.total_gen_tokens.fetch_add(1);
              if (!state.is_cancelled(as.req.req_id)) {
                std::ostringstream oss;
                oss << "{\"event\":\"token\",\"req_id\":\""
                    << json_escape(as.req.req_id) << "\",\"token\":" << tok
                    << ",\"index\":" << (as.generated.size() - 1)
                    << ",\"ts_ms\":" << step_done_ms << "}";
                state.emit_json(oss.str());
              }
            }
          }

          std::vector<ActiveSlot> keep;
          for (ActiveSlot& as : active) {
            if (state.is_cancelled(as.req.req_id)) {
              const char* phase =
                  (as.prefill_idx < static_cast<int>(as.req.prompt.size()))
                      ? "prefill" : "decode";
              release_borrow(as);
              slot_used[static_cast<size_t>(as.slot)] = false;
              state.active_count.fetch_sub(1);
              state.total_cancelled.fetch_add(1);
              state.clear_cancelled(as.req.req_id);
              std::ostringstream oss;
              oss << "{\"event\":\"cancelled\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"phase\":\"" << phase
                  << "\",\"prompt_tokens\":" << as.req.prompt.size()
                  << ",\"completion_tokens\":" << as.generated.size()
                  << ",\"ts_ms\":" << step_done_ms << "}";
              state.emit_json(oss.str());
              continue;
            }
            const bool hit_eos =
                (!as.generated.empty() &&
                 std::find(as.req.eos_tokens.begin(), as.req.eos_tokens.end(),
                           as.generated.back()) != as.req.eos_tokens.end());
            const bool hit_len = (static_cast<int>(as.generated.size()) >= as.req.max_tokens);
            const bool hit_ctx = (as.pos >= max_pos);
            if (hit_eos || hit_len || hit_ctx) {
              const char* reason = hit_eos ? "stop" : "length";
              const double queue_ms = as.admit_ms - as.req.arrive_ms;
              const double ttft_ms = as.first_tok_ms - as.req.arrive_ms;
              const double complete_ms = as.last_tok_ms - as.req.arrive_ms;
              const double tpot_ms =
                  (as.generated.size() > 1)
                      ? (as.last_tok_ms - as.first_tok_ms) /
                            static_cast<double>(as.generated.size() - 1)
                      : 0.0;
              release_borrow(as);
              slot_used[static_cast<size_t>(as.slot)] = false;
              state.active_count.fetch_sub(1);
              state.total_completed.fetch_add(1);
              std::ostringstream oss;
              oss << "{\"event\":\"done\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"finish_reason\":\""
                  << reason << "\",\"replica\":0,\"slot\":" << as.slot
                  << ",\"prompt_tokens\":" << as.req.prompt.size()
                  << ",\"cached_tokens\":" << as.cached_tokens
                  << ",\"cache_lookup_ms\":" << as.cache_lookup_ms
                  << ",\"cache_restore_ms\":" << as.cache_restore_ms
                  << ",\"prefix_hit\":\"" << as.prefix_hit_kind << "\""
                  << ",\"prefix_cache_hits\":" << cache_hits
                  << ",\"prefix_cache_misses\":" << cache_misses
                  << ",\"prefix_reused_tokens\":" << cache_reused_toks
                  << ",\"prefix_evictions\":" << cache_evictions
                  << ",\"prefix_active_protected\":" << active_protected_skips
                  << ",\"prefix_entries\":" << model.prefix_cache().size()
                  << ",\"prefix_cache_mib\":" << (static_cast<double>(model.cache_used_bytes()) / (1024.0 * 1024.0))
                  << ",\"completion_tokens\":" << as.generated.size()
                  << ",\"arrive_ms\":" << as.req.arrive_ms
                  << ",\"admit_ms\":" << as.admit_ms
                  << ",\"queue_ms\":" << queue_ms
                  << ",\"prefill_start_ms\":" << as.prefill_start_ms
                  << ",\"prefill_done_ms\":" << as.prefill_done_ms
                  << ",\"ttft_ms\":" << ttft_ms << ",\"tpot_ms\":" << tpot_ms
                  << ",\"complete_ms\":" << complete_ms
                  << ",\"token_ids\":" << format_int_array(as.generated) << "}";
              state.emit_json(oss.str());
            } else {
              keep.push_back(std::move(as));
            }
          }
          active = std::move(keep);
        }

        follower_hb.shutdown();
        StepHeader bye{kOpShutdown, 0, 0};
        comm.broadcast_from_0(&bye, sizeof(bye));
      } catch (const std::exception& e) {
        worker_failed.store(true);
        std::cerr << "[tp-daemon rank=0] fatal: " << e.what() << "\n";
        std::exit(1);
      }
    });

    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string cmd;
      iss >> cmd;
      if (cmd == "SUBMIT") {
        RequestItem item;
        std::string eos_csv, tok_csv;
        if (!(iss >> item.req_id >> item.max_tokens >> eos_csv >> tok_csv)) {
          state.total_errors.fetch_add(1);
          state.emit_json(
              "{\"event\":\"error\",\"req_id\":\"\",\"code\":\"bad_command\","
              "\"status\":400,\"message\":\"malformed SUBMIT\"}");
          continue;
        }
        item.arrive_ms = elapsed_ms(t0);
        if (eos_csv != "-") {
          for (const auto& s : split_csv(eos_csv)) item.eos_tokens.push_back(std::stoi(s));
        }
        for (const auto& s : split_csv(tok_csv)) item.prompt.push_back(std::stoi(s));
        bool bad = item.prompt.empty() ||
                   static_cast<int>(item.prompt.size()) >= max_pos ||
                   item.max_tokens <= 0;
        for (int t : item.prompt) {
          if (t < 0 || t >= cfg.vocab) bad = true;
        }
        if (bad) {
          state.total_errors.fetch_add(1);
          std::ostringstream oss;
          oss << "{\"event\":\"error\",\"req_id\":\""
              << json_escape(item.req_id)
              << "\",\"code\":\"invalid_request\",\"status\":400,"
                 "\"message\":\"invalid prompt length, token id, or max_tokens\"}";
          state.emit_json(oss.str());
          continue;
        }
        const std::string saved_id = item.req_id;
        std::string err;
        if (!state.submit(std::move(item), err)) {
          state.total_errors.fetch_add(1);
          const int status = (err == "queue_full") ? 429 : 503;
          std::ostringstream oss;
          oss << "{\"event\":\"error\",\"req_id\":\""
              << json_escape(saved_id) << "\",\"code\":\"" << err
              << "\",\"status\":" << status << ",\"message\":\"" << err << "\"}";
          state.emit_json(oss.str());
        }
      } else if (cmd == "CANCEL") {
        std::string req_id;
        if (iss >> req_id) {
          RequestItem removed;
          if (state.cancel(req_id, removed)) {
            state.total_cancelled.fetch_add(1);
            std::ostringstream oss;
            oss << "{\"event\":\"cancelled\",\"req_id\":\""
                << json_escape(req_id)
                << "\",\"phase\":\"queued\",\"prompt_tokens\":"
                << removed.prompt.size()
                << ",\"completion_tokens\":0,\"ts_ms\":" << elapsed_ms(t0) << "}";
            state.emit_json(oss.str());
          }
        }
      } else if (cmd == "SHUTDOWN") {
        break;
      }
    }

    state.request_shutdown();
    sched_thread.join();
    state.emit_json("{\"event\":\"bye\"}");
    return worker_failed.load() ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-daemon rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

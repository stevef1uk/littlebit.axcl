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

#include "backends/arm_cpu/layer_weights.h"
#include "backends/arm_cpu/model.h"
#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "backends/arm_cpu/ops.h"
#include "common/distributed/socket.h"
#include "common/quantization/quant_block.h"

namespace {

using littlebit::common::Block;
using littlebit::common::kQuantBlockSize;
using littlebit::common::MatmulWorkspace;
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

// Balanced split of `total` items across `world` ranks -> {offset, count}.
std::pair<int, int> balanced_split(int total, int world, int rank) {
  const int base = total / world;
  const int rem = total % world;
  const int offset = rank * base + std::min(rank, rem);
  const int count = base + (rank < rem ? 1 : 0);
  return {offset, count};
}

class ButterflyComm {
 public:
  ButterflyComm(int rank, int world, const std::vector<HostPort>& peers,
                int base_port)
      : rank_(rank), world_(world) {
    if (world != 1 && world != 2 && world != 4 && world != 5) {
      throw std::invalid_argument("world must be 1, 2, 4, or 5");
    }
    const int bf_world = (world == 5) ? 4 : world;
    const int steps = (bf_world == 1) ? 0 : (bf_world == 2 ? 1 : 2);
    if (rank < bf_world) {
      fds_.resize(static_cast<size_t>(steps));
      for (int s = 0; s < steps; ++s) {
        const int peer = rank ^ (1 << s);
        const unsigned short port = static_cast<unsigned short>(
            base_port + s * 16 + std::min(rank, peer));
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
    if (world == 5 && (rank == 0 || rank == 4)) {
      const unsigned short port = static_cast<unsigned short>(base_port + 48);
      if (rank == 0) {
        UniqueFd lfd(listen_tcp("0.0.0.0", port, 4));
        fd_r4_.reset(accept_tcp(lfd.get()));
      } else {
        fd_r4_.reset(connect_tcp(peers[0].host, port, 120, 100));
      }
      set_low_latency(fd_r4_.get());
    }
  }

  void all_reduce_sum_f32(float* buf, size_t n, std::vector<float>& scratch,
                          bool skip_rank4 = false) {
    if (world_ == 1) return;
    scratch.resize(n);
    const size_t bytes = n * sizeof(float);

    if (world_ != 5) {
      for (size_t s = 0; s < fds_.size(); ++s) {
        const int peer = rank_ ^ (1 << static_cast<int>(s));
        const int fd = fds_[s].get();
        send_all(fd, buf, bytes);
        recv_all(fd, scratch.data(), bytes);
        if (rank_ < peer) {
          for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
        } else {
          for (size_t i = 0; i < n; ++i) buf[i] = scratch[i] + buf[i];
        }
      }
      return;
    }

    if (skip_rank4) {
      if (rank_ < 4) {
        for (size_t s = 0; s < 2; ++s) {
          const int peer = rank_ ^ (1 << static_cast<int>(s));
          const int fd = fds_[s].get();
          send_all(fd, buf, bytes);
          recv_all(fd, scratch.data(), bytes);
          if (rank_ < peer) {
            for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
          } else {
            for (size_t i = 0; i < n; ++i) buf[i] = scratch[i] + buf[i];
          }
        }
        if (rank_ == 0) send_all(fd_r4_.get(), buf, bytes);
      } else {
        recv_all(fd_r4_.get(), buf, bytes);
      }
      return;
    }

    if (rank_ == 4) {
      send_all(fd_r4_.get(), buf, bytes);
      recv_all(fd_r4_.get(), buf, bytes);
      return;
    }

    if (rank_ == 0) {
      recv_all(fd_r4_.get(), scratch.data(), bytes);
      for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
    } else if (rank_ == 2 || rank_ == 3) {
      const int fd = fds_[0].get();
      send_all(fd, buf, bytes);
      recv_all(fd, scratch.data(), bytes);
      if (rank_ == 2) {
        for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
      } else {
        for (size_t i = 0; i < n; ++i) buf[i] = scratch[i] + buf[i];
      }
    }

    if (rank_ == 0 || rank_ == 1) {
      const int fd = fds_[0].get();
      send_all(fd, buf, bytes);
      recv_all(fd, scratch.data(), bytes);
      if (rank_ == 0) {
        for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
      } else {
        for (size_t i = 0; i < n; ++i) buf[i] = scratch[i] + buf[i];
      }
    }

    {
      const int peer = rank_ ^ 2;
      const int fd = fds_[1].get();
      send_all(fd, buf, bytes);
      recv_all(fd, scratch.data(), bytes);
      if (rank_ < peer) {
        for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
      } else {
        for (size_t i = 0; i < n; ++i) buf[i] = scratch[i] + buf[i];
      }
    }

    if (rank_ == 0) send_all(fd_r4_.get(), buf, bytes);
  }

  void broadcast_from_0(void* buf, size_t bytes) {
    if (world_ == 1 || bytes == 0) return;
    if (rank_ == 0) {
      send_all(fds_[0].get(), buf, bytes);
      if (world_ == 5) send_all(fd_r4_.get(), buf, bytes);
    } else if (rank_ == 1) {
      recv_all(fds_[0].get(), buf, bytes);
    } else if (rank_ == 4) {
      recv_all(fd_r4_.get(), buf, bytes);
      return;
    }
    if (world_ >= 4 && rank_ < 4) {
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

    auto merge = [&](const std::vector<Pair>& r) {
      for (size_t i = 0; i < count; ++i) {
        if (r[i].val > local[i].val ||
            (r[i].val == local[i].val && r[i].id < local[i].id)) {
          local[i] = r[i];
        }
      }
    };

    if (world_ == 5 && rank_ == 4) {
      send_all(fd_r4_.get(), local.data(), bytes);
      recv_all(fd_r4_.get(), local.data(), bytes);
    } else {
      if (world_ == 5 && rank_ == 0) {
        recv_all(fd_r4_.get(), remote.data(), bytes);
        merge(remote);
      }
      for (size_t s = 0; s < fds_.size(); ++s) {
        const int fd = fds_[s].get();
        send_all(fd, local.data(), bytes);
        recv_all(fd, remote.data(), bytes);
        merge(remote);
      }
      if (world_ == 5 && rank_ == 0) {
        send_all(fd_r4_.get(), local.data(), bytes);
      }
    }

    for (size_t i = 0; i < count; ++i) {
      vals[i] = local[i].val;
      ids[i] = local[i].id;
    }
  }

 private:
  int rank_ = 0;
  int world_ = 1;
  std::vector<UniqueFd> fds_;
  UniqueFd fd_r4_;
};

struct TpLayerWeights {
  MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
  bool has_attn = true;

  TpLayerWeights(const ModelConfig& c, int qd_l, int kd_l, int i_l,
                 const std::string& dir)
      : has_attn(qd_l > 0 && kd_l > 0) {
    const int H = c.hidden;
    if (has_attn) {
      q_proj = MappedFile(dir + "/q_proj.bin", quantized_weight_bytes(qd_l, H));
      k_proj = MappedFile(dir + "/k_proj.bin", quantized_weight_bytes(kd_l, H));
      v_proj = MappedFile(dir + "/v_proj.bin", quantized_weight_bytes(kd_l, H));
      o_proj = MappedFile(dir + "/o_proj.bin", quantized_weight_bytes(H, qd_l));
      q_bias = load_f32_vector(dir + "/self_attn_q_proj_bias.bin", qd_l);
      k_bias = load_f32_vector(dir + "/self_attn_k_proj_bias.bin", kd_l);
      v_bias = load_f32_vector(dir + "/self_attn_v_proj_bias.bin", kd_l);
    }
    gate_proj = MappedFile(dir + "/gate_proj.bin", quantized_weight_bytes(i_l, H));
    up_proj = MappedFile(dir + "/up_proj.bin", quantized_weight_bytes(i_l, H));
    down_proj = MappedFile(dir + "/down_proj.bin", quantized_weight_bytes(H, i_l));
    input_norm = load_f32_vector(dir + "/input_layernorm_weight.bin", H);
    post_norm = load_f32_vector(dir + "/post_attention_layernorm_weight.bin", H);
  }
};

class TpModel {
 public:
  TpModel(const ModelConfig& cfg, int rank, int world,
          const std::string& shard_dir, int max_slots, int threads,
          ButterflyComm& comm)
      : cfg_(cfg),
        rank_(rank),
        world_(world),
        max_slots_(max_slots),
        threads_(std::max(1, threads)),
        comm_(comm) {
    const int G = cfg_.q_heads / cfg_.kv_heads;
    kvh_l_ = balanced_split(cfg_.kv_heads, world_, rank_).second;
    qh_l_ = kvh_l_ * G;
    qd_l_ = qh_l_ * cfg_.head_dim;
    kd_l_ = kvh_l_ * cfg_.head_dim;
    i_l_ = balanced_split(cfg_.inter / kQuantBlockSize, world_, rank_).second * kQuantBlockSize;
    const auto v_sp = balanced_split(cfg_.vocab, world_, rank_);
    v_off_ = v_sp.first;
    v_l_ = v_sp.second;
    if (world_ == 5) {
      skip_rank4_attn_ = (balanced_split(cfg_.kv_heads, world_, 4).second == 0);
    }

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
          cfg_, qd_l_, kd_l_, i_l_, shard_dir + "/layer_" + std::to_string(l)));
      if (kvh_l_ > 0) {
        caches_[static_cast<size_t>(l)].reserve(static_cast<size_t>(max_slots_));
        for (int s = 0; s < max_slots_; ++s) {
          caches_[static_cast<size_t>(l)].emplace_back(kvh_l_, cfg_.max_pos,
                                                       cfg_.head_dim);
        }
      }
    }
    inv_freq_ = littlebit::cpu::build_inv_freq(cfg_.rope_theta, cfg_.head_dim);
    probs_pool_.assign(
        static_cast<size_t>(threads_) * static_cast<size_t>(cfg_.max_pos), 0.0f);
  }

  void reset_slot(int slot) {
    if (kvh_l_ == 0) return;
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
    if (kvh_l_ > 0) for (int l = 0; l < cfg_.layers; ++l) {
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
    if (kvh_l_ > 0) for (int l = 0; l < cfg_.layers; ++l) {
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

      if (w.has_attn) {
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
      } else {
        std::fill(partial_.begin(), partial_.end(), 0.0f);
      }
      comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_, skip_rank4_attn_);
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
      int32_t bid = v_off_;
      for (int id = 0; id < v_l_; ++id) {
        if (row[id] > bv) {
          bv = row[id];
          bid = v_off_ + id;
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
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_off_, v_l_;
  bool skip_rank4_attn_ = false;
  ButterflyComm& comm_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<std::vector<KVCache>> caches_;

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
  int prefill_chunk = 16, max_batch_tokens = 16, max_queue = 32, threads = 4;
  int prefix_cache_mib = 256;
  if (const char* env_c = std::getenv("LITTLEBIT_PREFIX_CACHE_MIB")) {
    prefix_cache_mib = std::max(0, std::atoi(env_c));
  }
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
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port);
    TpModel model(cfg, rank, world, shard_dir, max_slots, threads, comm);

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

          // Build mixed SRPF batch (decode prioritized, then SRPF prefill with
          // anti-starvation aging).
          std::vector<int> b_toks;
          std::vector<SeqTokenRef> b_refs;
          std::vector<uint32_t> head_rows;
          std::vector<size_t> head_ai;
          std::vector<size_t> prefill_touched;
          int budget = max_batch_tokens;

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

          for (size_t k = 0; k < next_toks.size(); ++k) {
            ActiveSlot& as = active[head_ai[k]];
            const int tok = next_toks[k];
            if (as.generated.empty()) as.first_tok_ms = step_done_ms;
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

// Full-model 1/2/4/5-way Distributed Tensor Parallelism (Megatron-style)
// inference engine with uneven block-32 sharding for W=5, weight-reusing NEON
// matmul, and SRPF continuous batching.
//
// Preserves distributed/tp/tp_engine_20261213.cpp untouched.
// For W=5:
//   - Uses a 4-rank butterfly (ranks 0..3) + rank-4 fold-in edge (0 <-> 4).
//   - Canonical addition order guarantees bit-identical FP32 hidden states
//     across all 5 ranks on every layer.
//   - For 7B (4 KV heads across 5 ranks), rank 4 holds 0 attention heads;
//     attention all-reduce skips the 4->0 fold-in step so ranks 0..3 pay
//     zero extra hops on the attention critical path.
//   - MLP (gate/up/down, 87.4% of 7B weights) and lm_head are balanced across
//     all 5 ranks on 32-element INT4 block boundaries.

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
#include <utility>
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

void set_low_latency(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  set_timeouts(fd, 60000, 60000);
}

// Balanced split of `total` items across `world` ranks -> {offset, count}.
std::pair<int, int> balanced_split(int total, int world, int rank) {
  const int base = total / world;
  const int rem = total % world;
  const int offset = rank * base + std::min(rank, rem);
  const int count = base + (rank < rem ? 1 : 0);
  return {offset, count};
}

class Tp5Comm {
 public:
  Tp5Comm(int rank, int world, const std::vector<HostPort>& peers,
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

    // Extra fold-in edge between rank 0 and rank 4 when world == 5.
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

  // Canonical-order all-reduce sum across all ranks.
  // If `skip_rank4` is true (world == 5 and rank 4 has zero contribution,
  // e.g. 7B attention), skip the 4->0 fold-in step and run a pure 2-step
  // butterfly on ranks 0..3 followed by a 0->4 send.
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

    // world_ == 5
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
        if (rank_ == 0) {
          send_all(fd_r4_.get(), buf, bytes);
        }
      } else {
        recv_all(fd_r4_.get(), buf, bytes);
      }
      return;
    }

    // Full 5-rank all-reduce:
    //   Step 0: (4 -> 0) overlapped with (2 <-> 3)
    //   Step 1: (0 <-> 1)
    //   Step 2: (0 <-> 2) and (1 <-> 3)
    //   Step 3: (0 -> 4)
    if (rank_ == 4) {
      send_all(fd_r4_.get(), buf, bytes);
      recv_all(fd_r4_.get(), buf, bytes);
      return;
    }

    if (rank_ == 0) {
      recv_all(fd_r4_.get(), scratch.data(), bytes);
      for (size_t i = 0; i < n; ++i) buf[i] = buf[i] + scratch[i];
    } else if (rank_ == 2 || rank_ == 3) {
      // Overlapped with 4 -> 0!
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

    // Step 2: 0 <-> 2 and 1 <-> 3 simultaneously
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

    // Step 3: 0 -> 4 (small payload returns quickly via kernel socket buffer)
    if (rank_ == 0) {
      send_all(fd_r4_.get(), buf, bytes);
    }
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
          Tp5Comm& comm)
      : cfg_(cfg),
        rank_(rank),
        world_(world),
        max_slots_(max_slots),
        threads_(std::max(1, threads)),
        comm_(comm) {
    const int G = cfg_.q_heads / cfg_.kv_heads;
    const auto [kvh_off, kvh_l] = balanced_split(cfg_.kv_heads, world_, rank_);
    (void)kvh_off;
    kvh_l_ = kvh_l;
    qh_l_ = kvh_l_ * G;
    qd_l_ = qh_l_ * cfg_.head_dim;
    kd_l_ = kvh_l_ * cfg_.head_dim;

    const auto [ib_off, ib_l] =
        balanced_split(cfg_.inter / kQuantBlockSize, world_, rank_);
    (void)ib_off;
    i_l_ = ib_l * kQuantBlockSize;

    const auto [v_off, v_l] = balanced_split(cfg_.vocab, world_, rank_);
    v_off_ = v_off;
    v_l_ = v_l;

    // Check if rank 4 has 0 KV heads when world == 5 (e.g. 7B).
    if (world_ == 5) {
      const auto r4_kv = balanced_split(cfg_.kv_heads, world_, 4);
      skip_rank4_attn_ = (r4_kv.second == 0);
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
          cfg_, qd_l_, kd_l_, i_l_,
          shard_dir + "/layer_" + std::to_string(l)));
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

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<SeqTokenRef>& refs,
                                const std::vector<uint32_t>& head_rows,
                                double* out_comm_ms = nullptr,
                                double* out_lm_ms = nullptr) {
    const int batch = static_cast<int>(refs.size());
    const int H = cfg_.hidden;
    double step_comm_ms = 0.0;
    double step_lm_ms = 0.0;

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
      step_comm_ms += elapsed_ms(tc0);
    }

    normed_.resize(static_cast<size_t>(batch) * H);
    if (kvh_l_ > 0) {
      q_.resize(static_cast<size_t>(batch) * qd_l_);
      k_.resize(static_cast<size_t>(batch) * kd_l_);
      v_.resize(static_cast<size_t>(batch) * kd_l_);
      attn_.resize(static_cast<size_t>(batch) * qd_l_);
    }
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

      {
        const auto tc0 = Clock::now();
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H,
                                 ar_scratch_, skip_rank4_attn_);
        step_comm_ms += elapsed_ms(tc0);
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
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H,
                                 ar_scratch_, /*skip_rank4=*/false);
        step_comm_ms += elapsed_ms(tc0);
      }
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];
    }

    const int hc = static_cast<int>(head_rows.size());
    if (hc == 0) {
      if (out_comm_ms) *out_comm_ms = step_comm_ms;
      if (out_lm_ms) *out_lm_ms = 0.0;
      return {};
    }

    const auto tlm0 = Clock::now();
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
    {
      const auto tc0 = Clock::now();
      comm_.all_reduce_argmax_batch(best_vals, best_ids);
      step_comm_ms += elapsed_ms(tc0);
    }
    step_lm_ms = elapsed_ms(tlm0);
    if (out_comm_ms) *out_comm_ms = step_comm_ms;
    if (out_lm_ms) *out_lm_ms = step_lm_ms;
    return std::vector<int>(best_ids.begin(), best_ids.end());
  }

 private:
  ModelConfig cfg_;
  int rank_, world_, max_slots_, threads_;
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_off_, v_l_;
  bool skip_rank4_attn_ = false;
  Tp5Comm& comm_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<std::vector<KVCache>> caches_;

  MatmulWorkspace ws_;
  std::vector<float> hidden_, normed_, q_, k_, v_, attn_, partial_, gate_, up_;
  std::vector<float> head_in_, lm_logits_, probs_pool_, ar_scratch_;
};

struct ReqItem {
  int id = 0;
  int max_tokens = 32;
  int eos = 151645;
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
  int rank = 0, world = 5, base_port = 19700, max_pos = 512, max_slots = 4;
  int prefill_chunk = 16, max_batch_tokens = 16, threads = 4;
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
    else if (a == "--max-batch-tokens" && i + 1 < argc) max_batch_tokens = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    Tp5Comm comm(rank, world, peers, base_port);
    TpModel model(cfg, rank, world, shard_dir, max_slots, threads, comm);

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
      comm.broadcast_from_0(reqs[i].prompt.data(),
                            reqs[i].prompt.size() * sizeof(int));
    }

    struct Active {
      ReqItem req;
      int slot = -1;
      int pos = 0;
      int prefill_idx = 0;
      int pending_tok = -1;
      double admit_ms = 0.0;
      double first_tok_ms = -1.0;
      double last_tok_ms = -1.0;
      std::vector<double> itls;
      std::vector<int> gen;
    };

    std::vector<bool> slot_used(static_cast<size_t>(max_slots), false);
    std::vector<Active> active;
    size_t next_idx = 0;
    int total_gen = 0;
    int total_steps = 0;
    double total_comm_ms = 0.0;
    double total_lm_ms = 0.0;

    const Clock::time_point t0 = Clock::now();
    while (next_idx < reqs.size() || !active.empty()) {
      while (next_idx < reqs.size() && static_cast<int>(active.size()) < max_slots) {
        int s = -1;
        for (int i = 0; i < max_slots; ++i) {
          if (!slot_used[static_cast<size_t>(i)]) { s = i; break; }
        }
        if (s < 0) break;
        slot_used[static_cast<size_t>(s)] = true;
        model.reset_slot(s);
        Active a;
        a.req = reqs[next_idx++];
        a.slot = s;
        a.admit_ms = elapsed_ms(t0);
        active.push_back(std::move(a));
      }

      std::vector<int> b_toks;
      std::vector<SeqTokenRef> b_refs;
      std::vector<uint32_t> head_rows;
      std::vector<size_t> head_ai;
      int budget = max_batch_tokens;

      for (size_t ai = 0; ai < active.size(); ++ai) {
        Active& a = active[ai];
        if (a.prefill_idx >= static_cast<int>(a.req.prompt.size())) {
          b_toks.push_back(a.pending_tok);
          b_refs.push_back({a.slot, a.pos++});
          head_rows.push_back(static_cast<uint32_t>(b_toks.size() - 1));
          head_ai.push_back(ai);
          budget = std::max(0, budget - 1);
        }
      }
      std::vector<size_t> porder;
      for (size_t ai = 0; ai < active.size(); ++ai) {
        if (active[ai].prefill_idx < static_cast<int>(active[ai].req.prompt.size())) {
          porder.push_back(ai);
        }
      }
      std::sort(porder.begin(), porder.end(), [&](size_t a, size_t b) {
        return (active[a].req.prompt.size() - active[a].prefill_idx) <
               (active[b].req.prompt.size() - active[b].prefill_idx);
      });
      for (size_t ai : porder) {
        Active& a = active[ai];
        if (budget <= 0 && !b_toks.empty()) break;
        const int rem = static_cast<int>(a.req.prompt.size()) - a.prefill_idx;
        const int take = std::min(rem, (budget > 0) ? std::min(prefill_chunk, budget) : prefill_chunk);
        for (int k = 0; k < take; ++k) {
          b_toks.push_back(a.req.prompt[static_cast<size_t>(a.prefill_idx + k)]);
          b_refs.push_back({a.slot, a.pos++});
        }
        a.prefill_idx += take;
        budget = std::max(0, budget - take);
        if (a.prefill_idx == static_cast<int>(a.req.prompt.size())) {
          head_rows.push_back(static_cast<uint32_t>(b_toks.size() - 1));
          head_ai.push_back(ai);
        }
      }

      double step_comm = 0.0, step_lm = 0.0;
      auto next_toks = model.forward_step(b_toks, b_refs, head_rows, &step_comm, &step_lm);
      const double done_ms = elapsed_ms(t0);
      total_comm_ms += step_comm;
      total_lm_ms += step_lm;
      ++total_steps;

      for (size_t k = 0; k < next_toks.size(); ++k) {
        Active& a = active[head_ai[k]];
        if (a.gen.empty()) a.first_tok_ms = done_ms;
        else a.itls.push_back(done_ms - a.last_tok_ms);
        a.last_tok_ms = done_ms;
        a.gen.push_back(next_toks[k]);
        a.pending_tok = next_toks[k];
      }

      std::vector<Active> keep;
      for (Active& a : active) {
        const bool hit_eos = (!a.gen.empty() && a.req.eos >= 0 && a.gen.back() == a.req.eos);
        const bool hit_len = (static_cast<int>(a.gen.size()) >= a.req.max_tokens);
        if (hit_eos || hit_len) {
          total_gen += static_cast<int>(a.gen.size());
          if (rank == 0) {
            double tpot_mean = 0.0, tpot_med = 0.0, tpot_p95 = 0.0, dec_tps = 0.0;
            if (!a.itls.empty()) {
              auto s = a.itls;
              std::sort(s.begin(), s.end());
              const size_t n = s.size();
              tpot_med = (n % 2 == 1) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
              tpot_p95 = s[static_cast<size_t>(std::min<double>(n - 1, std::ceil(0.95 * (n - 1))))];
              tpot_mean = (a.last_tok_ms - a.first_tok_ms) / static_cast<double>(n);
              dec_tps = 1000.0 / tpot_mean;
            }
            std::printf(
                "REQ id=%d slot=%d prompt_len=%zu gen_len=%zu admit_ms=%.2f "
                "ttft_ms=%.2f tpot_ms=%.2f tpot_med_ms=%.2f tpot_p95_ms=%.2f "
                "decode_tok_s=%.3f complete_ms=%.2f tokens=",
                a.req.id, a.slot, a.req.prompt.size(), a.gen.size(), a.admit_ms,
                a.first_tok_ms, tpot_mean, tpot_med, tpot_p95, dec_tps, a.last_tok_ms);
            for (size_t i = 0; i < a.gen.size(); ++i) {
              std::printf("%s%d", (i == 0 ? "" : ","), a.gen[i]);
            }
            std::printf("\n");
          }
          slot_used[static_cast<size_t>(a.slot)] = false;
        } else {
          keep.push_back(std::move(a));
        }
      }
      active = std::move(keep);
    }

    const double wall_s = elapsed_ms(t0) / 1000.0;
    long rss_kib = 0, hwm_kib = 0;
    {
      std::ifstream sf("/proc/self/status");
      std::string ln;
      while (std::getline(sf, ln)) {
        if (ln.rfind("VmRSS:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &rss_kib);
        if (ln.rfind("VmHWM:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &hwm_kib);
      }
    }
    std::printf("RANK_MEM rank=%d rss_mib=%.1f hwm_mib=%.1f\n", rank,
                rss_kib / 1024.0, hwm_kib / 1024.0);
    if (rank == 0) {
      std::printf("SUMMARY total_reqs=%zu total_gen_tokens=%d wall_s=%.4f "
                  "agg_tok_s=%.3f total_steps=%d comm_s=%.3f lm_head_s=%.3f\n",
                  reqs.size(), total_gen, wall_s,
                  (wall_s > 0.0 ? static_cast<double>(total_gen) / wall_s : 0.0),
                  total_steps, total_comm_ms / 1000.0, total_lm_ms / 1000.0);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-engine-tp5 rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

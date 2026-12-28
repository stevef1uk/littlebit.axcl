// Experimental TP-4 Speculative Decoding Engine (isolated from production tp_engine_20261213.cpp).
// Supports:
//   --spec-mode none | ngram | draft05b
//   --draft-k 0 | 2 | 4 | 8
//   --ngram-n 3  (longest suffix match from min(4, ngram_n) down to 2)
//   --draft-model-dir DIR  (rank 0 only, e.g. models/cpu_draft_05b_int4)
//   --draft-threads N      (default 2)
//
// Preserves exact causal masking, INT4 weight-reusing verification (batch=K+1),
// KV rollback/commit, and bit-for-bit greedy token parity vs baseline (--spec-mode none).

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

#include "backends/arm_cpu/layer_weights.h"
#include "backends/arm_cpu/model.h"
#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "backends/arm_cpu/ops.h"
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
    struct Pair {
      float v;
      int32_t id;
    };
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
  int rank_ = 0;
  int world_ = 1;
  std::vector<UniqueFd> fds_;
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
          const std::string& shard_dir, int max_slots, int threads,
          ButterflyComm& comm)
      : cfg_(cfg),
        rank_(rank),
        world_(world),
        max_slots_(max_slots),
        threads_(threads),
        comm_(comm) {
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
    caches_.resize(static_cast<size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
      layers_.push_back(std::make_unique<TpLayerWeights>(
          shard_dir + "/layer_" + std::to_string(l), cfg_, world_));
      caches_[static_cast<size_t>(l)].reserve(static_cast<size_t>(max_slots_));
      for (int s = 0; s < max_slots_; ++s) {
        caches_[static_cast<size_t>(l)].emplace_back(kvh_l_, cfg_.max_pos,
                                                     cfg_.head_dim);
      }
    }

    inv_freq_.resize(static_cast<size_t>(cfg_.head_dim / 2));
    for (int i = 0; i < cfg_.head_dim / 2; ++i) {
      inv_freq_[static_cast<size_t>(i)] =
          1.0f / std::pow(cfg_.rope_theta,
                          static_cast<float>(2 * i) / cfg_.head_dim);
    }
    probs_pool_.assign(static_cast<size_t>(std::max(1, threads_)) * cfg_.max_pos,
                       0.0f);
  }

  void reset_slot(int slot) {
    for (int l = 0; l < cfg_.layers; ++l) {
      caches_[static_cast<size_t>(l)][static_cast<size_t>(slot)].reset();
    }
  }

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<SeqTokenRef>& refs,
                                const std::vector<uint32_t>& head_rows,
                                double* out_comm_ms, double* out_lm_ms) {
    const int batch = static_cast<int>(token_ids.size());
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
      {
        const auto tc0 = Clock::now();
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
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
        comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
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
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_l_;
  ButterflyComm& comm_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<std::vector<KVCache>> caches_;

  MatmulWorkspace ws_;
  std::vector<float> hidden_, normed_, q_, k_, v_, attn_, partial_, gate_, up_;
  std::vector<float> head_in_, lm_logits_, probs_pool_, ar_scratch_;
};

// Prompt-lookup / N-gram drafter: searches history from most recent match backwards
// for longest matching suffix of length in [min(max_n, ...), 2] and returns up to
// `max_k` continuation tokens.
std::vector<int> propose_ngram(const std::vector<int>& history, int max_k,
                               int max_n) {
  std::vector<int> out;
  if (max_k <= 0 || history.size() < 3) return out;
  const int hi_n = std::min<int>(max_n, static_cast<int>(history.size()) - 1);
  for (int n = hi_n; n >= 2; --n) {
    const int H = static_cast<int>(history.size());
    // Search backwards for most recent match of history[H-n .. H-1].
    for (int start = H - n - 1; start >= 0; --start) {
      bool match = true;
      for (int j = 0; j < n; ++j) {
        if (history[static_cast<size_t>(start + j)] !=
            history[static_cast<size_t>(H - n + j)]) {
          match = false;
          break;
        }
      }
      if (match) {
        const int avail = H - (start + n);
        const int take = std::min(max_k, avail);
        out.reserve(static_cast<size_t>(take));
        for (int k = 0; k < take; ++k) {
          out.push_back(history[static_cast<size_t>(start + n + k)]);
        }
        return out;
      }
    }
  }
  return out;
}

struct ReqItem {
  int id = 0;
  int max_tokens = 64;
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
  int rank = 0, world = 4, base_port = 19700, max_pos = 1024;
  int prefill_chunk = 8, threads = 4;
  int draft_k = 4, ngram_n = 4, draft_threads = 2;
  std::string shard_dir, model_cfg = "qwen2_5_coder_7b", req_file;
  std::string spec_mode = "none", draft_model_dir;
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
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (a == "--spec-mode" && i + 1 < argc) spec_mode = argv[++i];
    else if (a == "--draft-k" && i + 1 < argc) draft_k = std::stoi(argv[++i]);
    else if (a == "--ngram-n" && i + 1 < argc) ngram_n = std::stoi(argv[++i]);
    else if (a == "--draft-model-dir" && i + 1 < argc) draft_model_dir = argv[++i];
    else if (a == "--draft-threads" && i + 1 < argc) draft_threads = std::stoi(argv[++i]);
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port);
    TpModel model(cfg, rank, world, shard_dir, /*max_slots=*/1, threads, comm);

    std::unique_ptr<CpuModel> draft;
    if (rank == 0 && spec_mode == "draft05b") {
      if (draft_model_dir.empty()) {
        throw std::invalid_argument("--draft-model-dir required for draft05b");
      }
      ModelConfig dcfg = model_config_from_name("qwen2_5_coder_0_5b", max_pos);
      draft = std::make_unique<CpuModel>(dcfg, draft_model_dir, draft_threads);
    }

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

    int total_gen = 0;
    double total_comm_ms = 0.0;
    double total_lm_ms = 0.0;
    const Clock::time_point wall_t0 = Clock::now();

    for (const ReqItem& req : reqs) {
      model.reset_slot(0);
      if (draft) draft->reset();

      const Clock::time_point r0 = Clock::now();
      const int plen = static_cast<int>(req.prompt.size());
      int target_pos = 0;
      int first_tok = -1;
      double req_comm_ms = 0.0, req_lm_ms = 0.0;

      // 1. Target chunked prefill.
      for (int idx = 0; idx < plen; idx += prefill_chunk) {
        const int take = std::min(prefill_chunk, plen - idx);
        std::vector<int> b_toks(static_cast<size_t>(take));
        std::vector<SeqTokenRef> b_refs(static_cast<size_t>(take));
        for (int k = 0; k < take; ++k) {
          b_toks[static_cast<size_t>(k)] = req.prompt[static_cast<size_t>(idx + k)];
          b_refs[static_cast<size_t>(k)] = {0, target_pos++};
        }
        std::vector<uint32_t> head_rows;
        if (idx + take == plen) head_rows.push_back(static_cast<uint32_t>(take - 1));
        double sc = 0.0, sl = 0.0;
        auto out = model.forward_step(b_toks, b_refs, head_rows, &sc, &sl);
        req_comm_ms += sc;
        req_lm_ms += sl;
        if (!out.empty()) first_tok = out[0];
      }

      // 2. Draft prefill (rank 0 only, if draft05b).
      double draft_prefill_ms = 0.0;
      if (draft) {
        const auto dp0 = Clock::now();
        (void)draft->prefill(req.prompt);
        draft_prefill_ms = elapsed_ms(dp0);
      }

      const double ttft_ms = elapsed_ms(r0);
      const Clock::time_point dec_t0 = Clock::now();

      std::vector<int> gen;
      std::vector<int> history = req.prompt;
      int pending = first_tok;
      bool done = false;
      if (pending >= 0) {
        gen.push_back(pending);
        history.push_back(pending);
        if (req.eos >= 0 && pending == req.eos) done = true;
        if (static_cast<int>(gen.size()) >= req.max_tokens) done = true;
      } else {
        done = true;
      }

      int verify_passes = 0;
      int draft_proposed = 0;
      int draft_accepted = 0;
      double draft_ms = 0.0;
      double verify_ms = 0.0;
      std::vector<double> pass_ms_list;
      std::vector<double> token_latencies_ms;

      while (true) {
        int32_t hdr[2] = {0, target_pos};
        std::vector<int> b_toks;
        std::vector<int> proposals;

        if (rank == 0) {
          if (!done && target_pos < max_pos) {
            const int remaining = req.max_tokens - static_cast<int>(gen.size());
            const int room = max_pos - target_pos;
            const int max_m = std::min({draft_k, remaining - 1, room - 1});

            if (spec_mode == "ngram" && max_m > 0) {
              const auto d0 = Clock::now();
              proposals = propose_ngram(history, max_m, ngram_n);
              draft_ms += elapsed_ms(d0);
            } else if (spec_mode == "draft05b" && draft && max_m > 0) {
              const auto d0 = Clock::now();
              int din = pending;
              for (int i = 0; i < max_m; ++i) {
                if (din < 0 || din >= draft->config().vocab) break;
                const int dtok = draft->decode(din, /*cache_only=*/false);
                if (dtok < 0 || dtok >= cfg.vocab) break;
                proposals.push_back(dtok);
                din = dtok;
                if (req.eos >= 0 && dtok == req.eos) break;
              }
              draft_ms += elapsed_ms(d0);
            }
            draft_proposed += static_cast<int>(proposals.size());

            b_toks.reserve(proposals.size() + 1);
            b_toks.push_back(pending);
            for (int t : proposals) b_toks.push_back(t);
            hdr[0] = static_cast<int32_t>(b_toks.size());
            hdr[1] = target_pos;
          }
        }

        comm.broadcast_from_0(hdr, sizeof(hdr));
        const int blen = hdr[0];
        const int step_pos = hdr[1];
        if (blen <= 0) break;

        if (rank != 0) b_toks.resize(static_cast<size_t>(blen));
        comm.broadcast_from_0(b_toks.data(), b_toks.size() * sizeof(int));

        std::vector<SeqTokenRef> b_refs(static_cast<size_t>(blen));
        std::vector<uint32_t> head_rows(static_cast<size_t>(blen));
        for (int k = 0; k < blen; ++k) {
          b_refs[static_cast<size_t>(k)] = {0, step_pos + k};
          head_rows[static_cast<size_t>(k)] = static_cast<uint32_t>(k);
        }

        const auto v0 = Clock::now();
        double sc = 0.0, sl = 0.0;
        auto verified = model.forward_step(b_toks, b_refs, head_rows, &sc, &sl);
        const double vms = elapsed_ms(v0);
        verify_ms += vms;
        req_comm_ms += sc;
        req_lm_ms += sl;
        ++verify_passes;
        pass_ms_list.push_back(vms);

        if (rank == 0) {
          const int m = static_cast<int>(proposals.size());
          int acc = 0;
          while (acc < m && verified[static_cast<size_t>(acc)] == proposals[static_cast<size_t>(acc)]) {
            ++acc;
          }
          draft_accepted += acc;

          int emitted_this_pass = 0;
          for (int i = 0; i < acc; ++i) {
            const int tok = proposals[static_cast<size_t>(i)];
            gen.push_back(tok);
            history.push_back(tok);
            ++emitted_this_pass;
            if ((req.eos >= 0 && tok == req.eos) ||
                static_cast<int>(gen.size()) >= req.max_tokens) {
              done = true;
              break;
            }
          }

          const int next_tok = verified[static_cast<size_t>(acc)];
          if (!done) {
            gen.push_back(next_tok);
            history.push_back(next_tok);
            ++emitted_this_pass;
            pending = next_tok;
            if ((req.eos >= 0 && next_tok == req.eos) ||
                static_cast<int>(gen.size()) >= req.max_tokens) {
              done = true;
            }
          }

          // Commit accepted KV entries + pending slot; rollback rejected suffix.
          target_pos = step_pos + acc + 1;

          // Sync draft KV cache so draft->position() == target_pos.
          if (draft && !done) {
            const auto s0 = Clock::now();
            if (acc == m && m > 0) {
              // Draft ran decode on pending, d_0, ..., d_{m-2}; feed d_{m-1} cache-only.
              const int last_prop = proposals.back();
              if (last_prop >= 0 && last_prop < draft->config().vocab) {
                (void)draft->decode(last_prop, /*cache_only=*/true);
              }
            } else if (m > 0) {
              draft->rollback(target_pos);
            } else {
              // m == 0 fallback: advance draft by 1 for old pending token.
              const int old_pending = b_toks[0];
              if (old_pending >= 0 && old_pending < draft->config().vocab) {
                (void)draft->decode(old_pending, /*cache_only=*/true);
              }
            }
            draft_ms += elapsed_ms(s0);
          }

          if (emitted_this_pass > 0) {
            const double per_tok_ms = vms / static_cast<double>(emitted_this_pass);
            for (int e = 0; e < emitted_this_pass; ++e) {
              token_latencies_ms.push_back(per_tok_ms);
            }
          }
        }
      }

      const double complete_ms = elapsed_ms(r0);
      const double decode_ms = elapsed_ms(dec_t0);
      total_comm_ms += req_comm_ms;
      total_lm_ms += req_lm_ms;
      total_gen += static_cast<int>(gen.size());

      if (rank == 0) {
        const int dec_toks = std::max(0, static_cast<int>(gen.size()) - 1);
        const double dec_tps = (decode_ms > 0.0) ? (1000.0 * dec_toks / decode_ms) : 0.0;
        const double eff_tpot = (dec_toks > 0) ? (decode_ms / dec_toks) : 0.0;
        const double accept_rate = (draft_proposed > 0)
            ? (100.0 * draft_accepted / draft_proposed) : 0.0;
        const double acc_per_pass = (verify_passes > 0)
            ? (static_cast<double>(draft_accepted) / verify_passes) : 0.0;
        const double emit_per_pass = (verify_passes > 0)
            ? (static_cast<double>(dec_toks) / verify_passes) : 0.0;
        const double avg_verify_ms = (verify_passes > 0)
            ? (verify_ms / verify_passes) : 0.0;
        std::printf(
            "SPEC_REQ id=%d mode=%s k=%d prompt_len=%d gen_len=%zu "
            "ttft_ms=%.2f draft_prefill_ms=%.2f decode_ms=%.2f complete_ms=%.2f "
            "decode_tok_s=%.3f eff_tpot_ms=%.2f "
            "passes=%d proposed=%d accepted=%d accept_pct=%.1f "
            "acc_per_pass=%.2f emit_per_pass=%.2f "
            "draft_ms=%.2f verify_ms=%.2f avg_verify_ms=%.2f "
            "comm_ms=%.2f lm_ms=%.2f tokens=",
            req.id, spec_mode.c_str(), draft_k, plen, gen.size(),
            ttft_ms, draft_prefill_ms, decode_ms, complete_ms,
            dec_tps, eff_tpot,
            verify_passes, draft_proposed, draft_accepted, accept_rate,
            acc_per_pass, emit_per_pass,
            draft_ms, verify_ms, avg_verify_ms,
            req_comm_ms, req_lm_ms);
        for (size_t i = 0; i < gen.size(); ++i) {
          std::printf("%s%d", (i == 0 ? "" : ","), gen[i]);
        }
        std::printf("\n");
      }
    }

    const double wall_s = elapsed_ms(wall_t0) / 1000.0;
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
                  "agg_tok_s=%.3f comm_s=%.3f lm_head_s=%.3f\n",
                  reqs.size(), total_gen, wall_s,
                  (wall_s > 0.0 ? static_cast<double>(total_gen) / wall_s : 0.0),
                  total_comm_ms / 1000.0, total_lm_ms / 1000.0);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-engine-spec rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

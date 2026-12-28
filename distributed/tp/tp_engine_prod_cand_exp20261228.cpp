// Production-Candidate Workload-Aware TP-4 Engine (isolated).
// Combines:
//   - Hybrid exact-parity INT4 multi-token NEON kernel (linked externally)
//   - Workload-aware speculative decoding (draft05b K when active_slots==1 and
//     that single slot is in decode phase; automatically transitions to
//     non-speculative SRPF continuous batching when active_slots>=2, and
//     transitions cleanly back to speculative mode when active_slots drops to 1).
//   - Honors `arrive_ms` from request file to test live spec <-> non-spec transitions.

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
    for (size_t i = 0; i < k; ++i) { vals[i] = loc[i].v; ids[i] = loc[i].id; }
  }

 private:
  int rank_ = 0, world_ = 1;
  std::vector<UniqueFd> fds_;
};

struct TpLayerWeights {
  MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;

  TpLayerWeights(const std::string& dir, const ModelConfig& cfg, int world) {
    const int H = cfg.hidden, qd_l = cfg.q_dim() / world, kd_l = cfg.kv_dim() / world, i_l = cfg.inter / world;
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
      : cfg_(cfg), rank_(rank), world_(world), max_slots_(max_slots),
        threads_(threads), comm_(comm) {
    qd_l_ = cfg_.q_dim() / world_; kd_l_ = cfg_.kv_dim() / world_;
    qh_l_ = cfg_.q_heads / world_; kvh_l_ = cfg_.kv_heads / world_;
    i_l_ = cfg_.inter / world_; v_l_ = cfg_.vocab / world_;

    if (rank_ == 0) {
      embed_ = MappedFile(shard_dir + "/embed_tokens_bf16.bin",
                          static_cast<size_t>(cfg_.vocab) * cfg_.hidden * sizeof(uint16_t));
    }
    final_norm_ = load_f32_vector(shard_dir + "/norm_fp32.bin", cfg_.hidden);
    lm_head_ = MappedFile(shard_dir + "/lm_head_int4.bin", quantized_weight_bytes(v_l_, cfg_.hidden));

    layers_.reserve(static_cast<size_t>(cfg_.layers));
    caches_.resize(static_cast<size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
      layers_.push_back(std::make_unique<TpLayerWeights>(shard_dir + "/layer_" + std::to_string(l), cfg_, world_));
      caches_[static_cast<size_t>(l)].reserve(static_cast<size_t>(max_slots_));
      for (int s = 0; s < max_slots_; ++s) {
        caches_[static_cast<size_t>(l)].emplace_back(kvh_l_, cfg_.max_pos, cfg_.head_dim);
      }
    }
    inv_freq_.resize(static_cast<size_t>(cfg_.head_dim / 2));
    for (int i = 0; i < cfg_.head_dim / 2; ++i) {
      inv_freq_[static_cast<size_t>(i)] = 1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * i) / cfg_.head_dim);
    }
    probs_pool_.assign(static_cast<size_t>(std::max(1, threads_)) * cfg_.max_pos, 0.0f);
  }

  void reset_slot(int slot) {
    for (int l = 0; l < cfg_.layers; ++l) caches_[static_cast<size_t>(l)][static_cast<size_t>(slot)].reset();
  }

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<SeqTokenRef>& refs,
                                const std::vector<uint32_t>& head_rows) {
    const int batch = static_cast<int>(token_ids.size());
    const int H = cfg_.hidden;

    hidden_.resize(static_cast<size_t>(batch) * H);
    if (rank_ == 0) {
      for (int t = 0; t < batch; ++t) {
        const uint16_t* row = embed_.as<uint16_t>() + static_cast<size_t>(token_ids[t]) * H;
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
    for (int t = 0; t < batch; ++t) {
      if (std::find(unique_slots.begin(), unique_slots.end(), refs[t].slot) == unique_slots.end()) {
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
                                 w.input_norm.data(), normed_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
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
          for (int i = 0; i < kd_l_; ++i) { kt[i] += w.k_bias[i]; vt[i] += w.v_bias[i]; }
          littlebit::cpu::apply_rope(qt, qh_l_, cfg_.head_dim, pos, inv_freq_.data());
          littlebit::cpu::apply_rope(kt, kvh_l_, cfg_.head_dim, pos, inv_freq_.data());
          for (int kh = 0; kh < kvh_l_; ++kh) {
            cache.append(kh, pos, kt + static_cast<size_t>(kh) * cfg_.head_dim,
                         vt + static_cast<size_t>(kh) * cfg_.head_dim);
          }
          littlebit::cpu::attention_single(cache, qt, attn_.data() + static_cast<size_t>(t) * qd_l_,
                                           pos, qh_l_, kvh_l_, cfg_.head_dim, probs);
        }
      }

      int4_matmul_reuse(w.o_proj.as<Block>(), attn_.data(), partial_.data(), qd_l_, H, batch, ws_, threads_);
      comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];

#pragma omp parallel for schedule(static) if (threads_ > 1 && batch > 1) num_threads(threads_)
      for (int t = 0; t < batch; ++t) {
        littlebit::cpu::rms_norm(hidden_.data() + static_cast<size_t>(t) * H,
                                 w.post_norm.data(), normed_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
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
      littlebit::cpu::rms_norm(hidden_.data() + static_cast<size_t>(head_rows[i]) * H,
                               final_norm_.data(), head_in_.data() + static_cast<size_t>(i) * H, H, cfg_.rms_eps);
    }
    lm_logits_.resize(static_cast<size_t>(hc) * v_l_);
    int4_matmul_reuse(lm_head_.as<Block>(), head_in_.data(), lm_logits_.data(), H, v_l_, hc, ws_, threads_);

    std::vector<float> best_vals(static_cast<size_t>(hc), -INFINITY);
    std::vector<int32_t> best_ids(static_cast<size_t>(hc), 0);
    for (int r = 0; r < hc; ++r) {
      const float* row = lm_logits_.data() + static_cast<size_t>(r) * v_l_;
      float bv = -INFINITY; int32_t bid = rank_ * v_l_;
      for (int id = 0; id < v_l_; ++id) if (row[id] > bv) { bv = row[id]; bid = rank_ * v_l_ + id; }
      best_vals[r] = bv; best_ids[r] = bid;
    }
    comm_.all_reduce_argmax_batch(best_vals, best_ids);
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

struct ReqItem {
  int id = 0, max_tokens = 32, eos = 151645;
  double arrive_ms = 0.0;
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
    if (!(iss >> r.id >> r.arrive_ms >> r.max_tokens >> r.eos)) continue;
    int t = 0;
    while (iss >> t) r.prompt.push_back(t);
    if (!r.prompt.empty()) out.push_back(std::move(r));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  int rank = 0, world = 4, base_port = 19700, max_pos = 1024, max_slots = 4;
  int prefill_chunk = 8, max_batch_tokens = 8, threads = 4;
  int draft_k = 0, draft_threads = 2;
  std::string shard_dir, model_cfg = "qwen2_5_coder_7b", req_file, draft_model_dir;
  std::vector<HostPort> peers;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--world" && i + 1 < argc) world = std::stoi(argv[++i]);
    else if (a == "--peers" && i + 1 < argc) {
      std::stringstream ss(argv[++i]); std::string tok;
      while (std::getline(ss, tok, ',')) if (!tok.empty()) peers.push_back(HostPort{tok, 0});
    } else if (a == "--base-port" && i + 1 < argc) base_port = std::stoi(argv[++i]);
    else if (a == "--shard-dir" && i + 1 < argc) shard_dir = argv[++i];
    else if (a == "--model-config" && i + 1 < argc) model_cfg = argv[++i];
    else if (a == "--requests" && i + 1 < argc) req_file = argv[++i];
    else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
    else if (a == "--max-slots" && i + 1 < argc) max_slots = std::stoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--max-batch-tokens" && i + 1 < argc) max_batch_tokens = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (a == "--draft-k" && i + 1 < argc) draft_k = std::stoi(argv[++i]);
    else if (a == "--draft-model-dir" && i + 1 < argc) draft_model_dir = argv[++i];
    else if (a == "--draft-threads" && i + 1 < argc) draft_threads = std::stoi(argv[++i]);
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port);
    TpModel model(cfg, rank, world, shard_dir, max_slots, threads, comm);

    std::unique_ptr<CpuModel> draft;
    if (rank == 0 && draft_k > 0 && !draft_model_dir.empty()) {
      ModelConfig dcfg = model_config_from_name("qwen2_5_coder_0_5b", max_pos);
      draft = std::make_unique<CpuModel>(dcfg, draft_model_dir, draft_threads);
    }

    std::vector<ReqItem> reqs;
    if (rank == 0) reqs = load_reqs(req_file);

    struct Active {
      ReqItem req;
      int slot = -1, pos = 0, prefill_idx = 0, pending_tok = -1;
      double admit_ms = 0.0, first_tok_ms = -1.0, last_tok_ms = -1.0;
      std::vector<int> gen;
      std::vector<int> history; // prompt + committed tokens (excluding pending_tok)
    };

    std::vector<bool> slot_used(static_cast<size_t>(max_slots), false);
    std::vector<Active> active;
    size_t next_idx = 0;

    int draft_owner_req_id = -1;
    int spec_passes = 0, cb_steps = 0, spec_to_cb = 0, cb_to_spec = 0;
    int draft_proposed = 0, draft_accepted = 0;
    double draft_ms = 0.0;
    bool prev_was_spec = false;
    int total_gen = 0;

    const Clock::time_point t0 = Clock::now();

    while (true) {
      // Rank 0 decides step plan and broadcasts it to ranks 1..3.
      std::vector<int32_t> reset_slots;
      std::vector<int> b_toks;
      std::vector<SeqTokenRef> b_refs;
      std::vector<uint32_t> head_rows;
      std::vector<size_t> head_ai;
      std::vector<int> proposals;
      bool is_spec_step = false;
      int spec_step_pos = 0;

      if (rank == 0) {
        // Admit any arrived requests.
        const double now_ms = elapsed_ms(t0);
        while (next_idx < reqs.size() && static_cast<int>(active.size()) < max_slots &&
               reqs[next_idx].arrive_ms <= now_ms) {
          int s = -1;
          for (int i = 0; i < max_slots; ++i) if (!slot_used[i]) { s = i; break; }
          if (s < 0) break;
          slot_used[s] = true;
          reset_slots.push_back(s);
          Active a;
          a.req = reqs[next_idx++];
          a.slot = s;
          a.admit_ms = now_ms;
          a.history = a.req.prompt;
          active.push_back(std::move(a));
        }
        // If active is empty but future requests exist, jump immediately to next arrival.
        if (active.empty() && next_idx < reqs.size()) {
          int s = 0;
          slot_used[s] = true;
          reset_slots.push_back(s);
          Active a;
          a.req = reqs[next_idx++];
          a.slot = s;
          a.admit_ms = elapsed_ms(t0);
          a.history = a.req.prompt;
          active.push_back(std::move(a));
        }

        if (!active.empty()) {
          // Workload-aware policy: engage draft05b ONLY when active.size() == 1
          // and that single request is in decode phase.
          const bool can_spec = (draft && draft_k > 0 && active.size() == 1 &&
                                 active[0].prefill_idx >= static_cast<int>(active[0].req.prompt.size()));
          if (can_spec) {
            Active& a = active[0];
            const int remaining = a.req.max_tokens - static_cast<int>(a.gen.size());
            const int room = max_pos - a.pos;
            const int max_m = std::min({draft_k, remaining - 1, room - 1});
            if (max_m > 0) {
              is_spec_step = true;
              const auto d0 = Clock::now();
              // Sync draft model if switching to a new/resumed request.
              if (draft_owner_req_id != a.req.id || draft->position() != a.pos) {
                draft->reset();
                (void)draft->prefill(a.history);
                draft_owner_req_id = a.req.id;
              }
              int din = a.pending_tok;
              for (int i = 0; i < max_m; ++i) {
                if (din < 0 || din >= draft->config().vocab) break;
                const int dtok = draft->decode(din, /*cache_only=*/false);
                if (dtok < 0 || dtok >= cfg.vocab) break;
                proposals.push_back(dtok);
                din = dtok;
                if (a.req.eos >= 0 && dtok == a.req.eos) break;
              }
              draft_ms += elapsed_ms(d0);
              draft_proposed += static_cast<int>(proposals.size());

              spec_step_pos = a.pos;
              b_toks.push_back(a.pending_tok);
              b_refs.push_back({a.slot, a.pos});
              head_rows.push_back(0);
              for (size_t i = 0; i < proposals.size(); ++i) {
                b_toks.push_back(proposals[i]);
                b_refs.push_back({a.slot, a.pos + static_cast<int>(i) + 1});
                head_rows.push_back(static_cast<uint32_t>(i + 1));
              }
            }
          }

          if (!is_spec_step) {
            // Standard SRPF continuous batching step.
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
          }
        }
      }

      // Broadcast step plan header: [n_resets, batch_len, head_len]
      int32_t hdr[3] = {
          static_cast<int32_t>(reset_slots.size()),
          static_cast<int32_t>(b_toks.size()),
          static_cast<int32_t>(head_rows.size()),
      };
      comm.broadcast_from_0(hdr, sizeof(hdr));
      if (hdr[1] == 0) break;  // All done!

      if (hdr[0] > 0) {
        if (rank != 0) reset_slots.resize(static_cast<size_t>(hdr[0]));
        comm.broadcast_from_0(reset_slots.data(), reset_slots.size() * sizeof(int32_t));
        for (int32_t s : reset_slots) model.reset_slot(s);
      }
      if (rank != 0) {
        b_toks.resize(static_cast<size_t>(hdr[1]));
        b_refs.resize(static_cast<size_t>(hdr[1]));
        head_rows.resize(static_cast<size_t>(hdr[2]));
      }
      comm.broadcast_from_0(b_toks.data(), b_toks.size() * sizeof(int));
      comm.broadcast_from_0(b_refs.data(), b_refs.size() * sizeof(SeqTokenRef));
      if (hdr[2] > 0) comm.broadcast_from_0(head_rows.data(), head_rows.size() * sizeof(uint32_t));

      auto next_toks = model.forward_step(b_toks, b_refs, head_rows);
      const double done_ms = elapsed_ms(t0);

      if (rank == 0) {
        if (is_spec_step) {
          if (!prev_was_spec && cb_steps > 0) ++cb_to_spec;
          prev_was_spec = true;
          ++spec_passes;

          Active& a = active[0];
          const int m = static_cast<int>(proposals.size());
          int acc = 0;
          while (acc < m && next_toks[static_cast<size_t>(acc)] == proposals[static_cast<size_t>(acc)]) {
            ++acc;
          }
          draft_accepted += acc;

          // old pending_tok is now committed into KV at spec_step_pos
          a.history.push_back(a.pending_tok);
          bool req_done = false;
          for (int i = 0; i < acc; ++i) {
            const int tok = proposals[static_cast<size_t>(i)];
            a.gen.push_back(tok);
            a.last_tok_ms = done_ms;
            if ((a.req.eos >= 0 && tok == a.req.eos) ||
                static_cast<int>(a.gen.size()) >= a.req.max_tokens) {
              req_done = true; break;
            }
            a.history.push_back(tok);
          }
          if (!req_done) {
            const int nxt = next_toks[static_cast<size_t>(acc)];
            a.gen.push_back(nxt);
            a.last_tok_ms = done_ms;
            a.pending_tok = nxt;
          }
          a.pos = spec_step_pos + acc + 1;

          // Sync draft KV cache.
          if (draft && !req_done) {
            const auto s0 = Clock::now();
            if (acc == m && m > 0) {
              const int lp = proposals.back();
              if (lp >= 0 && lp < draft->config().vocab) (void)draft->decode(lp, true);
            } else if (m > 0) {
              draft->rollback(a.pos);
            }
            draft_ms += elapsed_ms(s0);
          }
        } else {
          if (prev_was_spec) ++spec_to_cb;
          prev_was_spec = false;
          ++cb_steps;
          for (size_t k = 0; k < next_toks.size(); ++k) {
            Active& a = active[head_ai[k]];
            if (a.gen.empty()) {
              a.first_tok_ms = done_ms;
            } else {
              a.history.push_back(a.pending_tok);
            }
            a.last_tok_ms = done_ms;
            a.gen.push_back(next_toks[k]);
            a.pending_tok = next_toks[k];
          }
        }

        // Reap finished requests.
        std::vector<Active> keep;
        for (Active& a : active) {
          const bool hit_eos = (!a.gen.empty() && a.req.eos >= 0 && a.gen.back() == a.req.eos);
          const bool hit_len = (static_cast<int>(a.gen.size()) >= a.req.max_tokens);
          if (hit_eos || hit_len || a.pos >= max_pos) {
            total_gen += static_cast<int>(a.gen.size());
            const double dec_ms = a.last_tok_ms - a.first_tok_ms;
            const int dec_n = std::max(0, static_cast<int>(a.gen.size()) - 1);
            const double dec_tps = (dec_ms > 0.0 && dec_n > 0) ? (1000.0 * dec_n / dec_ms) : 0.0;
            std::printf("PROD_REQ id=%d slot=%d prompt_len=%zu gen_len=%zu admit_ms=%.1f ttft_ms=%.1f complete_ms=%.1f decode_tok_s=%.3f tokens=",
                        a.req.id, a.slot, a.req.prompt.size(), a.gen.size(), a.admit_ms,
                        a.first_tok_ms - a.admit_ms, a.last_tok_ms - a.admit_ms, dec_tps);
            for (size_t i = 0; i < a.gen.size(); ++i) std::printf("%s%d", (i == 0 ? "" : ","), a.gen[i]);
            std::printf("\n");
            slot_used[a.slot] = false;
            if (draft_owner_req_id == a.req.id) draft_owner_req_id = -1;
          } else {
            keep.push_back(std::move(a));
          }
        }
        active = std::move(keep);
      }
    }

    const double wall_s = elapsed_ms(t0) / 1000.0;
    long rss_kib = 0;
    {
      std::ifstream sf("/proc/self/status"); std::string ln;
      while (std::getline(sf, ln)) if (ln.rfind("VmRSS:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &rss_kib);
    }
    std::printf("RANK_MEM rank=%d rss_mib=%.1f\n", rank, rss_kib / 1024.0);
    if (rank == 0) {
      std::printf("PROD_SUMMARY reqs=%zu total_gen=%d wall_s=%.4f agg_tok_s=%.3f spec_passes=%d cb_steps=%d spec_to_cb=%d cb_to_spec=%d draft_ms=%.1f proposed=%d accepted=%d\n",
                  reqs.size(), total_gen, wall_s, (wall_s > 0 ? total_gen / wall_s : 0.0),
                  spec_passes, cb_steps, spec_to_cb, cb_to_spec, draft_ms, draft_proposed, draft_accepted);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-engine-prod-cand rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

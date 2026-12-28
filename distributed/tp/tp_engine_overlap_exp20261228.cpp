// Experimental TP-4 Communication Overlap Engine (isolated from tp_engine_20261213.cpp).
// Implements:
//   --ar-chunks 1|2|4  : splits o_proj & down_proj along output channels H into C chunks
//                        and pipelines butterfly FP32 all-reduce on a persistent comm thread
//                        while OpenMP computes the next chunk.
//   --quickack 0|1     : re-arms TCP_QUICKACK before each recv_all to eliminate delayed-ACK jitter.
//   --comm-threads 3|4 : OpenMP thread count during overlapped matmul (default 3 when chunks>1,
//                        or 4 to test oversubscription vs reserving 1 core for comm).
//
// Preserves exact FP32 butterfly reduction order -> bit-for-bit token parity.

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
                int base_port, bool rearm_quickack)
      : rank_(rank), world_(world), rearm_quickack_(rearm_quickack) {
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
    if (world_ == 1 || n == 0) return;
    scratch.resize(n);
    const size_t bytes = n * sizeof(float);
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, buf, bytes);
#ifdef TCP_QUICKACK
      if (rearm_quickack_) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
      }
#endif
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
  bool rearm_quickack_ = false;
  std::vector<UniqueFd> fds_;
};

// Persistent single-worker async all-reduce helper for pipelined chunk overlap.
class AsyncAllReduceWorker {
 public:
  explicit AsyncAllReduceWorker(ButterflyComm& comm) : comm_(comm) {
    worker_ = std::thread([this]() { run(); });
  }
  ~AsyncAllReduceWorker() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

  void submit(float* buf, size_t n) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_buf_ = buf;
      job_n_ = n;
      has_job_ = true;
      done_ = false;
    }
    cv_.notify_one();
  }

  double wait() {
    const auto t0 = Clock::now();
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this]() { return done_; });
    return elapsed_ms(t0);
  }

  double last_comm_ms() const { return last_comm_ms_.load(std::memory_order_relaxed); }

 private:
  void run() {
    std::vector<float> scratch;
    while (true) {
      float* buf = nullptr;
      size_t n = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return stop_ || has_job_; });
        if (stop_) return;
        buf = job_buf_;
        n = job_n_;
        has_job_ = false;
      }
      const auto t0 = Clock::now();
      comm_.all_reduce_sum_f32(buf, n, scratch);
      last_comm_ms_.store(elapsed_ms(t0), std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(mu_);
        done_ = true;
      }
      cv_done_.notify_one();
    }
  }

  ButterflyComm& comm_;
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_, cv_done_;
  bool stop_ = false;
  bool has_job_ = false;
  bool done_ = true;
  float* job_buf_ = nullptr;
  size_t job_n_ = 0;
  std::atomic<double> last_comm_ms_{0.0};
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

struct StepProfile {
  double comm_ms = 0.0;
  double ar1_comm_ms = 0.0;
  double ar2_comm_ms = 0.0;
  double ar1_wait_ms = 0.0;
  double ar2_wait_ms = 0.0;
  double layer_ms = 0.0;
  double lm_ms = 0.0;
};

class TpModel {
 public:
  TpModel(const ModelConfig& cfg, int rank, int world,
          const std::string& shard_dir, int max_slots, int threads,
          int ar_chunks, int overlap_threads, ButterflyComm& comm)
      : cfg_(cfg),
        rank_(rank),
        world_(world),
        max_slots_(max_slots),
        threads_(threads),
        ar_chunks_(std::max(1, ar_chunks)),
        overlap_threads_(std::max(1, overlap_threads)),
        comm_(comm),
        async_ar_(comm) {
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

  // Row-chunked matmul + double-buffered overlapped butterfly all-reduce + residual add.
  void row_parallel_matmul_and_reduce(const Block* w_all, const float* in,
                                      int in_features, int H, int batch,
                                      double* out_comm_ms, double* out_wait_ms) {
    if (ar_chunks_ <= 1 || world_ == 1) {
      int4_matmul_reuse(w_all, in, partial_.data(), in_features, H, batch, ws_, threads_);
      const auto tc0 = Clock::now();
      comm_.all_reduce_sum_f32(partial_.data(), static_cast<size_t>(batch) * H, ar_scratch_);
      const double cms = elapsed_ms(tc0);
      if (out_comm_ms) *out_comm_ms += cms;
      if (out_wait_ms) *out_wait_ms += cms;
      for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) hidden_[i] += partial_[i];
      return;
    }

    const int blocks_per_row = in_features / littlebit::common::kQuantBlockSize;
    const int C = ar_chunks_;
    const int base_rows = H / C;
    const int rem_rows = H % C;

    // Double-buffered chunk outputs: buf[0], buf[1]
    const int max_chunk = base_rows + (rem_rows > 0 ? 1 : 0);
    chunk_buf_[0].resize(static_cast<size_t>(batch) * max_chunk);
    chunk_buf_[1].resize(static_cast<size_t>(batch) * max_chunk);

    int prev_o0 = 0, prev_len = 0, prev_bi = 0;
    bool inflight = false;
    int o0 = 0;

    for (int c = 0; c < C; ++c) {
      const int clen = base_rows + (c < rem_rows ? 1 : 0);
      const int bi = c & 1;
      const Block* w_chunk = w_all + static_cast<size_t>(o0) * blocks_per_row;
      // Use overlap_threads_ when comm is in-flight, full threads_ on chunk 0.
      const int nth = inflight ? overlap_threads_ : threads_;
      int4_matmul_reuse(w_chunk, in, chunk_buf_[bi].data(), in_features, clen, batch, ws_, nth);

      if (inflight) {
        const double wms = async_ar_.wait();
        if (out_wait_ms) *out_wait_ms += wms;
        if (out_comm_ms) *out_comm_ms += async_ar_.last_comm_ms();
        // Add completed previous chunk into hidden_.
        const float* done_ptr = chunk_buf_[prev_bi].data();
        for (int t = 0; t < batch; ++t) {
          float* dst = hidden_.data() + static_cast<size_t>(t) * H + prev_o0;
          const float* src = done_ptr + static_cast<size_t>(t) * prev_len;
          for (int i = 0; i < prev_len; ++i) dst[i] += src[i];
        }
      }

      async_ar_.submit(chunk_buf_[bi].data(), static_cast<size_t>(batch) * clen);
      prev_o0 = o0;
      prev_len = clen;
      prev_bi = bi;
      inflight = true;
      o0 += clen;
    }

    if (inflight) {
      const double wms = async_ar_.wait();
      if (out_wait_ms) *out_wait_ms += wms;
      if (out_comm_ms) *out_comm_ms += async_ar_.last_comm_ms();
      const float* done_ptr = chunk_buf_[prev_bi].data();
      for (int t = 0; t < batch; ++t) {
        float* dst = hidden_.data() + static_cast<size_t>(t) * H + prev_o0;
        const float* src = done_ptr + static_cast<size_t>(t) * prev_len;
        for (int i = 0; i < prev_len; ++i) dst[i] += src[i];
      }
    }
  }

  std::vector<int> forward_step(const std::vector<int>& token_ids,
                                const std::vector<SeqTokenRef>& refs,
                                const std::vector<uint32_t>& head_rows,
                                StepProfile* prof) {
    const int batch = static_cast<int>(token_ids.size());
    const int H = cfg_.hidden;
    StepProfile p;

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
      p.comm_ms += elapsed_ms(tc0);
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

    const auto tl0 = Clock::now();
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

      row_parallel_matmul_and_reduce(w.o_proj.as<Block>(), attn_.data(), qd_l_, H, batch,
                                     &p.ar1_comm_ms, &p.ar1_wait_ms);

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
      row_parallel_matmul_and_reduce(w.down_proj.as<Block>(), gate_.data(), i_l_, H, batch,
                                     &p.ar2_comm_ms, &p.ar2_wait_ms);
    }
    p.layer_ms = elapsed_ms(tl0);
    p.comm_ms += p.ar1_comm_ms + p.ar2_comm_ms;

    const int hc = static_cast<int>(head_rows.size());
    if (hc == 0) {
      if (prof) *prof = p;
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
      p.comm_ms += elapsed_ms(tc0);
    }
    p.lm_ms = elapsed_ms(tlm0);
    if (prof) *prof = p;
    return std::vector<int>(best_ids.begin(), best_ids.end());
  }

 private:
  ModelConfig cfg_;
  int rank_, world_, max_slots_, threads_, ar_chunks_, overlap_threads_;
  int qd_l_, kd_l_, qh_l_, kvh_l_, i_l_, v_l_;
  ButterflyComm& comm_;
  AsyncAllReduceWorker async_ar_;

  MappedFile embed_, lm_head_;
  std::vector<float> final_norm_, inv_freq_;
  std::vector<std::unique_ptr<TpLayerWeights>> layers_;
  std::vector<std::vector<KVCache>> caches_;

  MatmulWorkspace ws_;
  std::vector<float> hidden_, normed_, q_, k_, v_, attn_, partial_, gate_, up_;
  std::vector<float> head_in_, lm_logits_, probs_pool_, ar_scratch_;
  std::vector<float> chunk_buf_[2];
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
  int rank = 0, world = 4, base_port = 19700, max_pos = 1024;
  int prefill_chunk = 8, threads = 4, ar_chunks = 1, overlap_threads = 4;
  bool quickack = false;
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
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (a == "--ar-chunks" && i + 1 < argc) ar_chunks = std::stoi(argv[++i]);
    else if (a == "--overlap-threads" && i + 1 < argc) overlap_threads = std::stoi(argv[++i]);
    else if (a == "--quickack" && i + 1 < argc) quickack = (std::stoi(argv[++i]) != 0);
  }

  try {
    ModelConfig cfg = model_config_from_name(model_cfg, max_pos);
    ButterflyComm comm(rank, world, peers, base_port, quickack);
    TpModel model(cfg, rank, world, shard_dir, /*max_slots=*/1, threads,
                  ar_chunks, overlap_threads, comm);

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

    for (const ReqItem& req : reqs) {
      model.reset_slot(0);
      const Clock::time_point r0 = Clock::now();
      const int plen = static_cast<int>(req.prompt.size());
      int pos = 0;
      int pending = -1;
      for (int idx = 0; idx < plen; idx += prefill_chunk) {
        const int take = std::min(prefill_chunk, plen - idx);
        std::vector<int> b_toks(static_cast<size_t>(take));
        std::vector<SeqTokenRef> b_refs(static_cast<size_t>(take));
        for (int k = 0; k < take; ++k) {
          b_toks[static_cast<size_t>(k)] = req.prompt[static_cast<size_t>(idx + k)];
          b_refs[static_cast<size_t>(k)] = {0, pos++};
        }
        std::vector<uint32_t> hr;
        if (idx + take == plen) hr.push_back(static_cast<uint32_t>(take - 1));
        StepProfile sp;
        auto out = model.forward_step(b_toks, b_refs, hr, &sp);
        if (!out.empty()) pending = out[0];
      }
      const double ttft_ms = elapsed_ms(r0);
      const Clock::time_point d0 = Clock::now();

      std::vector<int> gen;
      if (pending >= 0) gen.push_back(pending);
      double dec_ar1_comm = 0.0, dec_ar2_comm = 0.0;
      double dec_ar1_wait = 0.0, dec_ar2_wait = 0.0;
      double dec_layer_ms = 0.0, dec_lm_ms = 0.0;
      int dec_steps = 0;
      std::vector<double> itls;

      while (static_cast<int>(gen.size()) < req.max_tokens &&
             !(req.eos >= 0 && pending == req.eos) && pos < max_pos) {
        const auto s0 = Clock::now();
        StepProfile sp;
        auto out = model.forward_step({pending}, {{0, pos++}}, {0}, &sp);
        itls.push_back(elapsed_ms(s0));
        dec_ar1_comm += sp.ar1_comm_ms;
        dec_ar2_comm += sp.ar2_comm_ms;
        dec_ar1_wait += sp.ar1_wait_ms;
        dec_ar2_wait += sp.ar2_wait_ms;
        dec_layer_ms += sp.layer_ms;
        dec_lm_ms += sp.lm_ms;
        ++dec_steps;
        pending = out[0];
        gen.push_back(pending);
      }
      const double decode_ms = elapsed_ms(d0);
      if (rank == 0) {
        double tpot_med = 0.0;
        if (!itls.empty()) {
          auto s = itls;
          std::sort(s.begin(), s.end());
          tpot_med = s[s.size() / 2];
        }
        const double dec_tps = (decode_ms > 0.0 && dec_steps > 0)
            ? (1000.0 * dec_steps / decode_ms) : 0.0;
        const double div = std::max(1, dec_steps) * static_cast<double>(cfg.layers);
        std::printf(
            "OVLP_REQ id=%d chunks=%d quickack=%d ovlp_thr=%d gen_len=%zu "
            "ttft_ms=%.2f decode_ms=%.2f decode_tok_s=%.3f tpot_med_ms=%.2f "
            "layer_ms=%.3f ar1_comm_ms=%.3f ar2_comm_ms=%.3f "
            "ar1_wait_ms=%.3f ar2_wait_ms=%.3f lm_ms=%.2f tokens=",
            req.id, ar_chunks, quickack ? 1 : 0, overlap_threads, gen.size(),
            ttft_ms, decode_ms, dec_tps, tpot_med,
            dec_layer_ms / div, dec_ar1_comm / div, dec_ar2_comm / div,
            dec_ar1_wait / div, dec_ar2_wait / div,
            dec_lm_ms / std::max(1, dec_steps));
        for (size_t i = 0; i < gen.size(); ++i) {
          std::printf("%s%d", (i == 0 ? "" : ","), gen[i]);
        }
        std::printf("\n");
      }
    }

    long rss_kib = 0;
    {
      std::ifstream sf("/proc/self/status");
      std::string ln;
      while (std::getline(sf, ln)) {
        if (ln.rfind("VmRSS:", 0) == 0) std::sscanf(ln.c_str() + 6, "%ld", &rss_kib);
      }
    }
    std::printf("RANK_MEM rank=%d rss_mib=%.1f\n", rank, rss_kib / 1024.0);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[tp-engine-overlap rank=" << rank << "] fatal: " << e.what() << "\n";
    return 1;
  }
}

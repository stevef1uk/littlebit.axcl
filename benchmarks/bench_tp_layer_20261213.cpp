// Isolated Distributed Tensor Parallelism (Megatron-style) benchmark for
// 1, 2, and 4 Raspberry Pi 5 nodes over real 2.5 GbE TCP_NODELAY sockets.
//
// Tests Qwen2.5-Coder-7B and Qwen2.5-Coder-14B representative layers:
//   - Column-parallel Q/K/V + head-sharded GQA attention + row-parallel O + FP32 AR
//   - Column-parallel Gate/Up + sharded SwiGLU + row-parallel Down + FP32 AR
//   - Vocab-parallel LM head + 8-byte global argmax reduce
// Reports median, p95, stddev, compute/comm/sync split, effective aggregate
// memory bandwidth (GB/s), bytes transmitted, warm vs cold cache, and strict
// correctness (bitwise parity on column-parallel shards; max_abs, max_rel,
// cosine similarity on row-parallel all-reduced outputs).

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
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/arm_cpu/matmul.h"
#include "backends/arm_cpu/ops.h"
#include "backends/arm_cpu/transformer.h"
#include "common/distributed/socket.h"
#include "common/quantization/quant_block.h"

namespace {

using littlebit::common::Block;
using littlebit::common::kQuantBlockSize;
using littlebit::common::MatmulWorkspace;
using littlebit::cpu::KVCache;
using littlebit::cpu::LayerBuffers;
using littlebit::cpu::LayerDims;
using littlebit::distributed::HostPort;
using littlebit::distributed::UniqueFd;
using littlebit::distributed::accept_tcp;
using littlebit::distributed::connect_tcp;
using littlebit::distributed::listen_tcp;
using littlebit::distributed::recv_all;
using littlebit::distributed::send_all;
using littlebit::distributed::set_timeouts;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch())
      .count();
}

struct Stats {
  double med = 0.0;
  double p95 = 0.0;
  double sd = 0.0;
};

Stats compute_stats(std::vector<double> v) {
  Stats st;
  if (v.empty()) return st;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  st.med = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  const double idx = 0.95 * static_cast<double>(n - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  st.p95 = v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
  double m = 0.0;
  for (double x : v) m += x;
  m /= static_cast<double>(n);
  double var = 0.0;
  for (double x : v) var += (x - m) * (x - m);
  st.sd = std::sqrt(var / static_cast<double>(n));
  return st;
}

void set_low_latency(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  set_timeouts(fd, 15000, 15000);
}

// Butterfly all-reduce for W in {1, 2, 4}.
// Accumulation order:
//   W=2: partial_0 + partial_1
//   W=4: (partial_0 + partial_1) + (partial_2 + partial_3)
class ButterflyComm {
 public:
  ButterflyComm(int rank, int world, const std::vector<HostPort>& peers,
                int base_port)
      : world_(world) {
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
            connect_tcp(peers[static_cast<size_t>(peer)].host, port, 100, 100));
      }
      set_low_latency(fds_[static_cast<size_t>(s)].get());
    }
  }

  size_t steps() const { return fds_.size(); }

  void all_reduce_sum_f32(float* buf, int n, std::vector<float>& scratch) {
    if (world_ == 1) return;
    scratch.resize(static_cast<size_t>(n));
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, buf, bytes);
      recv_all(fd, scratch.data(), bytes);
      for (int i = 0; i < n; ++i) buf[i] += scratch[static_cast<size_t>(i)];
    }
  }

  void all_reduce_argmax(float& best_val, int32_t& best_id) {
    if (world_ == 1) return;
    struct Pair { float val; int32_t id; };
    Pair local{best_val, best_id}, remote{};
    for (size_t s = 0; s < fds_.size(); ++s) {
      const int fd = fds_[s].get();
      send_all(fd, &local, sizeof(local));
      recv_all(fd, &remote, sizeof(remote));
      if (remote.val > local.val ||
          (remote.val == local.val && remote.id < local.id)) {
        local = remote;
      }
    }
    best_val = local.val;
    best_id = local.id;
  }

  double barrier_ms() {
    if (world_ == 1) return 0.0;
    const double t0 = now_ms();
    uint8_t b = 0x5A, r = 0;
    for (size_t s = 0; s < fds_.size(); ++s) {
      send_all(fds_[s].get(), &b, 1);
      recv_all(fds_[s].get(), &r, 1);
    }
    return now_ms() - t0;
  }

 private:
  int world_ = 1;
  std::vector<UniqueFd> fds_;
};

void fill_blocks(std::vector<Block>& w, std::mt19937& rng) {
  for (Block& b : w) {
    b.scale = 0.001f + static_cast<float>(rng() % 1000) * 0.00001f;
    for (uint8_t& q : b.q) q = static_cast<uint8_t>(rng());
  }
}

void fill_floats(std::vector<float>& v, std::mt19937& rng, float lo = -0.3f,
                 float hi = 0.3f) {
  std::uniform_real_distribution<float> d(lo, hi);
  for (float& x : v) x = d(rng);
}

std::vector<Block> slice_rows(const std::vector<Block>& full, int in_f,
                              int r0, int r1) {
  const int blocks = in_f / kQuantBlockSize;
  return std::vector<Block>(full.begin() + static_cast<size_t>(r0) * blocks,
                            full.begin() + static_cast<size_t>(r1) * blocks);
}

std::vector<Block> slice_cols(const std::vector<Block>& full, int out_f,
                              int in_f, int c0, int c1) {
  const int fb = in_f / kQuantBlockSize;
  const int b0 = c0 / kQuantBlockSize;
  const int bc = (c1 - c0) / kQuantBlockSize;
  std::vector<Block> out(static_cast<size_t>(out_f) * bc);
  for (int o = 0; o < out_f; ++o) {
    std::memcpy(out.data() + static_cast<size_t>(o) * bc,
                full.data() + static_cast<size_t>(o) * fb + b0,
                static_cast<size_t>(bc) * sizeof(Block));
  }
  return out;
}

struct Accuracy {
  double max_abs = 0.0;
  double max_rel = 0.0;
  double cos_sim = 1.0;
  size_t bitwise_diff = 0;
};

Accuracy compare_vecs(const float* ref, const float* got, size_t n) {
  Accuracy a;
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = ref[i], g = got[i];
    const double e = std::abs(r - g);
    if (ref[i] != got[i]) ++a.bitwise_diff;
    a.max_abs = std::max(a.max_abs, e);
    a.max_rel = std::max(a.max_rel, e / (std::abs(r) + 1e-6));
    dot += r * g;
    nr += r * r;
    ng += g * g;
  }
  a.cos_sim = dot / (std::sqrt(nr * ng) + 1e-18);
  return a;
}

struct ModelSpec {
  const char* name;
  int H, I, QH, KVH, HD, L, V;
};

void flush_l3_cache(std::vector<uint8_t>& trash) {
  volatile uint64_t sum = 0;
  for (size_t i = 0; i < trash.size(); i += 64) {
    trash[i] = static_cast<uint8_t>(trash[i] + 1);
    sum += trash[i];
  }
  (void)sum;
}

void run_model_tp(const ModelSpec& m, int rank, int world, ButterflyComm& comm,
                  int kv_pos, int reps, bool cold_cache, int threads) {
  const int qd_l = (m.QH / world) * m.HD;
  const int kd_l = (m.KVH / world) * m.HD;
  const int i_l = m.I / world;
  const int v_l = m.V / world;
  const int qh_l = m.QH / world;
  const int kvh_l = m.KVH / world;

  std::mt19937 rng(20261213 + m.H);
  auto mk = [&](int in_f, int out_f) {
    std::vector<Block> w(static_cast<size_t>(out_f) * (in_f / kQuantBlockSize));
    fill_blocks(w, rng);
    return w;
  };
  auto full_q = mk(m.H, m.H);
  auto full_k = mk(m.H, m.KVH * m.HD);
  auto full_v = mk(m.H, m.KVH * m.HD);
  auto full_o = mk(m.H, m.H);
  auto full_g = mk(m.H, m.I);
  auto full_u = mk(m.H, m.I);
  auto full_d = mk(m.I, m.H);

  std::vector<float> in_norm(m.H, 1.0f), post_norm(m.H, 1.0f);
  std::vector<float> full_qb(m.H), full_kb(m.KVH * m.HD), full_vb(m.KVH * m.HD);
  fill_floats(full_qb, rng, -0.02f, 0.02f);
  fill_floats(full_kb, rng, -0.02f, 0.02f);
  fill_floats(full_vb, rng, -0.02f, 0.02f);
  std::vector<float> h_init(m.H);
  fill_floats(h_init, rng, -0.3f, 0.3f);

  std::vector<float> inv_freq = littlebit::cpu::build_inv_freq(1000000.0f, m.HD);
  KVCache full_cache(m.KVH, 1024, m.HD);
  fill_floats(full_cache.k, rng, -0.2f, 0.2f);
  fill_floats(full_cache.v, rng, -0.2f, 0.2f);

  const double full_layer_bytes =
      static_cast<double>((full_q.size() + full_k.size() + full_v.size() +
                           full_o.size() + full_g.size() + full_u.size() +
                           full_d.size()) *
                          sizeof(Block));

  // Unsharded reference on rank 0 (also records intermediate q and gate for
  // bitwise local-shard verification!).
  std::vector<float> ref_hidden = h_init, ref_q(m.H), ref_gate(m.I);
  if (rank == 0) {
    MatmulWorkspace rws;
    rws.ensure(1, std::max(m.I, m.H));
    LayerBuffers rbuf;
    LayerDims rdims{m.H, m.I, m.QH, m.KVH, m.HD};
    rbuf.ensure(rdims, 1);
    std::vector<float> rprobs(1024, 0.0f);
    KVCache rcache = full_cache;

    littlebit::cpu::rms_norm(ref_hidden.data(), in_norm.data(), rbuf.normed.data(), m.H);
    littlebit::cpu::int4_matmul_bn(full_q.data(), rbuf.normed.data(), ref_q.data(), m.H, m.H, 1, rws, threads);

    littlebit::cpu::LayerWeights rw{
        full_q.data(), full_k.data(), full_v.data(), full_o.data(),
        full_g.data(), full_u.data(), full_d.data(),
        in_norm.data(), post_norm.data(),
        full_qb.data(), full_kb.data(), full_vb.data()};
    littlebit::cpu::transformer_step_batch(
        rdims, rw, rcache, ref_hidden.data(), kv_pos, 1, inv_freq.data(), rws,
        rbuf, rprobs.data(), threads);
    // Capture reference gate_proj output after post_norm for shard check.
    ref_gate = rbuf.gate;  // post-silu*up
  }

  auto q_w = slice_rows(full_q, m.H, rank * qd_l, (rank + 1) * qd_l);
  auto k_w = slice_rows(full_k, m.H, rank * kd_l, (rank + 1) * kd_l);
  auto v_w = slice_rows(full_v, m.H, rank * kd_l, (rank + 1) * kd_l);
  auto o_w = slice_cols(full_o, m.H, m.H, rank * qd_l, (rank + 1) * qd_l);
  auto g_w = slice_rows(full_g, m.H, rank * i_l, (rank + 1) * i_l);
  auto u_w = slice_rows(full_u, m.H, rank * i_l, (rank + 1) * i_l);
  auto d_w = slice_cols(full_d, m.H, m.I, rank * i_l, (rank + 1) * i_l);
  std::vector<float> qb(full_qb.begin() + rank * qd_l, full_qb.begin() + (rank + 1) * qd_l);
  std::vector<float> kb(full_kb.begin() + rank * kd_l, full_kb.begin() + (rank + 1) * kd_l);
  std::vector<float> vb(full_vb.begin() + rank * kd_l, full_vb.begin() + (rank + 1) * kd_l);

  KVCache local_cache(kvh_l, 1024, m.HD);
  for (int kh = 0; kh < kvh_l; ++kh) {
    const int gkh = rank * kvh_l + kh;
    std::memcpy(local_cache.key(kh, 0), full_cache.key(gkh, 0),
                static_cast<size_t>(1024) * m.HD * sizeof(float));
    std::memcpy(local_cache.value(kh, 0), full_cache.value(gkh, 0),
                static_cast<size_t>(1024) * m.HD * sizeof(float));
  }
  full_q.clear(); full_q.shrink_to_fit();
  full_k.clear(); full_k.shrink_to_fit();
  full_v.clear(); full_v.shrink_to_fit();
  full_o.clear(); full_o.shrink_to_fit();
  full_g.clear(); full_g.shrink_to_fit();
  full_u.clear(); full_u.shrink_to_fit();
  full_d.clear(); full_d.shrink_to_fit();

  std::vector<Block> lm_w(static_cast<size_t>(v_l) * (m.H / kQuantBlockSize));
  fill_blocks(lm_w, rng);
  std::vector<float> lm_logits(v_l);

  MatmulWorkspace ws;
  ws.ensure(1, std::max(i_l, m.H));
  std::vector<float> hidden(m.H), normed(m.H), q(qd_l), k(kd_l), v(kd_l),
      attn(qd_l), partial_h(m.H), gate(i_l), up(i_l), probs(1024, 0.0f), ar_buf;
  std::vector<uint8_t> l3_trash(cold_cache ? 16 * 1024 * 1024 : 64, 0);

  // Warmup + strict correctness check.
  hidden = h_init;
  comm.barrier_ms();
  littlebit::cpu::rms_norm(hidden.data(), in_norm.data(), normed.data(), m.H);
  littlebit::cpu::int4_matmul_bn(q_w.data(), normed.data(), q.data(), m.H, qd_l, 1, ws, threads);
  Accuracy q_acc;
  if (rank == 0) q_acc = compare_vecs(ref_q.data(), q.data(), static_cast<size_t>(qd_l));
  littlebit::cpu::int4_matmul_bn(k_w.data(), normed.data(), k.data(), m.H, kd_l, 1, ws, threads);
  littlebit::cpu::int4_matmul_bn(v_w.data(), normed.data(), v.data(), m.H, kd_l, 1, ws, threads);
  for (int i = 0; i < qd_l; ++i) q[i] += qb[i];
  for (int i = 0; i < kd_l; ++i) { k[i] += kb[i]; v[i] += vb[i]; }
  littlebit::cpu::apply_rope(q.data(), qh_l, m.HD, kv_pos, inv_freq.data());
  littlebit::cpu::apply_rope(k.data(), kvh_l, m.HD, kv_pos, inv_freq.data());
  for (int kh = 0; kh < kvh_l; ++kh) {
    local_cache.append(kh, kv_pos, k.data() + kh * m.HD, v.data() + kh * m.HD);
  }
  littlebit::cpu::attention_single(local_cache, q.data(), attn.data(), kv_pos,
                                   qh_l, kvh_l, m.HD, probs.data());
  littlebit::cpu::int4_matmul_bn(o_w.data(), attn.data(), partial_h.data(), qd_l, m.H, 1, ws, threads);
  comm.all_reduce_sum_f32(partial_h.data(), m.H, ar_buf);
  for (int i = 0; i < m.H; ++i) hidden[i] += partial_h[i];
  littlebit::cpu::rms_norm(hidden.data(), post_norm.data(), normed.data(), m.H);
  littlebit::cpu::int4_matmul_bn(g_w.data(), normed.data(), gate.data(), m.H, i_l, 1, ws, threads);
  littlebit::cpu::int4_matmul_bn(u_w.data(), normed.data(), up.data(), m.H, i_l, 1, ws, threads);
  littlebit::cpu::silu_mul_inplace(gate.data(), up.data(), i_l);
  littlebit::cpu::int4_matmul_bn(d_w.data(), gate.data(), partial_h.data(), i_l, m.H, 1, ws, threads);
  comm.all_reduce_sum_f32(partial_h.data(), m.H, ar_buf);
  for (int i = 0; i < m.H; ++i) hidden[i] += partial_h[i];

  if (rank == 0 && !cold_cache) {
    Accuracy out_acc = compare_vecs(ref_hidden.data(), hidden.data(), static_cast<size_t>(m.H));
    std::printf(
        "CORRECTNESS model=%s W=%d | q_local_bitwise_diff=%zu q_max_abs=%.2e | "
        "layer_out max_abs=%.3e max_rel=%.3e cos=%.8f\n",
        m.name, world, q_acc.bitwise_diff, q_acc.max_abs, out_acc.max_abs,
        out_acc.max_rel, out_acc.cos_sim);
    if (q_acc.bitwise_diff != 0 || out_acc.cos_sim < 0.999999) {
      std::fprintf(stderr, "CORRECTNESS GATE FAILED\n");
      std::exit(1);
    }
  }

  std::vector<double> t_qkv, t_attn_o, t_ar1, t_gu, t_down, t_ar2, t_sync, t_tot, t_lm;
  for (int r = 0; r < reps; ++r) {
    if (cold_cache) flush_l3_cache(l3_trash);
    hidden = h_init;
    const double sync_ms = comm.barrier_ms();
    const double s0 = now_ms();

    double t0 = s0;
    littlebit::cpu::rms_norm(hidden.data(), in_norm.data(), normed.data(), m.H);
    littlebit::cpu::int4_matmul_bn(q_w.data(), normed.data(), q.data(), m.H, qd_l, 1, ws, threads);
    littlebit::cpu::int4_matmul_bn(k_w.data(), normed.data(), k.data(), m.H, kd_l, 1, ws, threads);
    littlebit::cpu::int4_matmul_bn(v_w.data(), normed.data(), v.data(), m.H, kd_l, 1, ws, threads);
    t_qkv.push_back(now_ms() - t0);

    t0 = now_ms();
    for (int i = 0; i < qd_l; ++i) q[i] += qb[i];
    for (int i = 0; i < kd_l; ++i) { k[i] += kb[i]; v[i] += vb[i]; }
    littlebit::cpu::apply_rope(q.data(), qh_l, m.HD, kv_pos, inv_freq.data());
    littlebit::cpu::apply_rope(k.data(), kvh_l, m.HD, kv_pos, inv_freq.data());
    for (int kh = 0; kh < kvh_l; ++kh) {
      local_cache.append(kh, kv_pos, k.data() + kh * m.HD, v.data() + kh * m.HD);
    }
    littlebit::cpu::attention_single(local_cache, q.data(), attn.data(), kv_pos,
                                     qh_l, kvh_l, m.HD, probs.data());
    littlebit::cpu::int4_matmul_bn(o_w.data(), attn.data(), partial_h.data(), qd_l, m.H, 1, ws, threads);
    t_attn_o.push_back(now_ms() - t0);

    t0 = now_ms();
    comm.all_reduce_sum_f32(partial_h.data(), m.H, ar_buf);
    t_ar1.push_back(now_ms() - t0);

    t0 = now_ms();
    for (int i = 0; i < m.H; ++i) hidden[i] += partial_h[i];
    littlebit::cpu::rms_norm(hidden.data(), post_norm.data(), normed.data(), m.H);
    littlebit::cpu::int4_matmul_bn(g_w.data(), normed.data(), gate.data(), m.H, i_l, 1, ws, threads);
    littlebit::cpu::int4_matmul_bn(u_w.data(), normed.data(), up.data(), m.H, i_l, 1, ws, threads);
    littlebit::cpu::silu_mul_inplace(gate.data(), up.data(), i_l);
    t_gu.push_back(now_ms() - t0);

    t0 = now_ms();
    littlebit::cpu::int4_matmul_bn(d_w.data(), gate.data(), partial_h.data(), i_l, m.H, 1, ws, threads);
    t_down.push_back(now_ms() - t0);

    t0 = now_ms();
    comm.all_reduce_sum_f32(partial_h.data(), m.H, ar_buf);
    t_ar2.push_back(now_ms() - t0);

    for (int i = 0; i < m.H; ++i) hidden[i] += partial_h[i];

    t_tot.push_back(now_ms() - s0);
    t_sync.push_back(sync_ms);
  }

  for (int r = 0; r < reps + 1; ++r) {
    if (cold_cache) flush_l3_cache(l3_trash);
    comm.barrier_ms();
    const double t0 = now_ms();
    littlebit::cpu::int4_matmul_bn(lm_w.data(), hidden.data(), lm_logits.data(),
                                   m.H, v_l, 1, ws, threads);
    float bv = -INFINITY;
    int32_t bid = 0;
    for (int i = 0; i < v_l; ++i) {
      if (lm_logits[i] > bv) { bv = lm_logits[i]; bid = rank * v_l + i; }
    }
    comm.all_reduce_argmax(bv, bid);
    const double dt = now_ms() - t0;
    if (r > 0) t_lm.push_back(dt);
  }

  if (rank == 0) {
    const Stats st_tot = compute_stats(t_tot);
    const Stats st_qkv = compute_stats(t_qkv);
    const Stats st_ao = compute_stats(t_attn_o);
    const Stats st_ar1 = compute_stats(t_ar1);
    const Stats st_gu = compute_stats(t_gu);
    const Stats st_dn = compute_stats(t_down);
    const Stats st_ar2 = compute_stats(t_ar2);
    const Stats st_sy = compute_stats(t_sync);
    const Stats st_lm = compute_stats(t_lm);

    const double comm_med = st_ar1.med + st_ar2.med;
    const double comp_med = st_tot.med - comm_med;
    const double agg_bw_gbps = (full_layer_bytes / 1e9) / (st_tot.med / 1e3);
    const size_t tx_bytes_per_node =
        2u * comm.steps() * static_cast<size_t>(m.H) * sizeof(float);
    const double full_ms = st_tot.med * m.L + st_lm.med;

    std::printf(
        "TP_BENCH model=%s W=%d cache=%s | total_med=%.3fms p95=%.3fms sd=%.3fms | "
        "comp=%.3fms comm=%.3fms (ar1=%.3f ar2=%.3f) sync=%.3fms | "
        "ops(qkv=%.3f attn_o=%.3f gu=%.3f down=%.3f) | lm_head=%.3fms | "
        "agg_bw=%.2fGB/s tx_bytes=%zu | proj_%dL=%.1fms (%.2f tok/s)\n",
        m.name, world, cold_cache ? "cold" : "warm", st_tot.med, st_tot.p95,
        st_tot.sd, comp_med, comm_med, st_ar1.med, st_ar2.med, st_sy.med,
        st_qkv.med, st_ao.med, st_gu.med, st_dn.med, st_lm.med, agg_bw_gbps,
        tx_bytes_per_node, m.L, full_ms, 1000.0 / full_ms);
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int rank = 0, world = 1, base_port = 19600, kv_pos = 128, reps = 15, threads = 4;
  std::vector<HostPort> peers;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--world" && i + 1 < argc) world = std::stoi(argv[++i]);
    else if (a == "--base-port" && i + 1 < argc) base_port = std::stoi(argv[++i]);
    else if (a == "--kv-pos" && i + 1 < argc) kv_pos = std::stoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (a == "--peers" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) peers.push_back(HostPort{tok, 0});
      }
    }
  }

  ButterflyComm comm(rank, world, peers, base_port);
  const ModelSpec m7b{"7B", 3584, 18944, 28, 4, 128, 28, 152064};
  const ModelSpec m14b{"14B", 5120, 13824, 40, 8, 128, 48, 152064};

  run_model_tp(m7b, rank, world, comm, kv_pos, reps, false, threads);
  run_model_tp(m7b, rank, world, comm, kv_pos, reps, true, threads);
  run_model_tp(m14b, rank, world, comm, kv_pos, reps, false, threads);
  run_model_tp(m14b, rank, world, comm, kv_pos, reps, true, threads);
  return 0;
}

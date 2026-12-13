// Unit and parity tests for Milestone 2 multi-sequence continuous batching:
//   - int4_matmul_reuse tiling parity (batch = 1..16)
//   - transformer_step_multiseq pure decode & mixed prefill+decode parity
//   - MultiSeqCpuShard single-stage & 2-stage pipeline continuous batching
//     (staggered admission, chunked prefill interleaved with decode, slot
//      release/reuse, and rollback) vs untouched CpuShard reference.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "backends/arm_cpu/layer_weights.h"
#include "backends/arm_cpu/matmul.h"
#include "backends/arm_cpu/model.h"
#include "backends/arm_cpu/multiseq_shard_20261213.h"
#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "backends/arm_cpu/ops.h"
#include "backends/arm_cpu/shard.h"
#include "backends/arm_cpu/transformer.h"
#include "common/quantization/quant_block.h"

namespace {

using littlebit::common::Block;
using littlebit::common::kQuantBlockSize;
using littlebit::common::MatmulWorkspace;
using littlebit::cpu::CpuShard;
using littlebit::cpu::KVCache;
using littlebit::cpu::LayerBuffers;
using littlebit::cpu::LayerDims;
using littlebit::cpu::LayerWeights;
using littlebit::cpu::ModelConfig;
using littlebit::cpu::MultiSeqCpuShard;
using littlebit::cpu::MultiSeqShardOptions;
using littlebit::cpu::SeqTokenRef;
using littlebit::cpu::ShardOptions;

void fill_blocks(std::vector<Block>& w, std::mt19937& rng) {
  for (Block& blk : w) {
    blk.scale = 0.002f + static_cast<float>(rng() % 500) * 0.00002f;
    for (uint8_t& q : blk.q) q = static_cast<uint8_t>(rng());
  }
}

void fill_floats(std::vector<float>& v, std::mt19937& rng, float lo = -0.5f,
                 float hi = 0.5f) {
  std::uniform_real_distribution<float> d(lo, hi);
  for (float& x : v) x = d(rng);
}

void assert_close(const std::vector<float>& expected,
                  const std::vector<float>& actual, float tol,
                  const char* label) {
  if (expected.size() != actual.size()) {
    std::fprintf(stderr, "FAIL %s: size %zu vs %zu\n", label, expected.size(),
                 actual.size());
    std::exit(1);
  }
  float max_abs = 0.0f;
  size_t diff = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float err = std::abs(expected[i] - actual[i]);
    if (!std::isfinite(actual[i]) || err > tol) {
      std::fprintf(stderr, "FAIL %s at %zu: exp=%.9g got=%.9g err=%.9g\n",
                   label, i, expected[i], actual[i], err);
      std::exit(1);
    }
    if (expected[i] != actual[i]) ++diff;
    if (err > max_abs) max_abs = err;
  }
  std::printf("PASS %s (n=%zu diff=%zu max_abs=%.9g)\n", label, expected.size(),
              diff, max_abs);
}

void test_matmul_reuse_parity() {
  constexpr int kIn = 96;
  constexpr int kOut = 19;
  constexpr int kBatches[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 16};
  constexpr int kThreads[] = {1, 4};

  std::mt19937 rng(202612131);
  std::vector<Block> weights(static_cast<size_t>(kOut) * (kIn / kQuantBlockSize));
  fill_blocks(weights, rng);

  for (int threads : kThreads) {
    for (int batch : kBatches) {
      std::vector<float> input(static_cast<size_t>(batch) * kIn);
      fill_floats(input, rng, -1.0f, 1.0f);
      std::vector<float> out_scalar(static_cast<size_t>(batch) * kOut);
      std::vector<float> out_reuse(out_scalar.size());

      MatmulWorkspace ws;
      ws.ensure(batch, kIn);
      littlebit::cpu::int4_matmul_scalar(weights.data(), input.data(),
                                         out_scalar.data(), kIn, kOut, batch,
                                         ws, 1);
      littlebit::cpu::int4_matmul_reuse(weights.data(), input.data(),
                                        out_reuse.data(), kIn, kOut, batch, ws,
                                        threads);
      char label[64];
      std::snprintf(label, sizeof(label), "matmul_reuse_t%d_b%d", threads,
                    batch);
      assert_close(out_scalar, out_reuse, 1e-5f, label);
    }
  }
}

void test_multiseq_layer_decode_and_mixed() {
  LayerDims dims;
  dims.hidden = 64;
  dims.inter = 128;
  dims.q_heads = 4;
  dims.kv_heads = 2;
  dims.head_dim = 16;
  constexpr int kMaxPos = 48;
  constexpr int kSlots = 4;
  constexpr int kThreads = 4;

  std::mt19937 rng(202612132);
  auto mk = [&](int in_f, int out_f) {
    std::vector<Block> w(static_cast<size_t>(out_f) * (in_f / kQuantBlockSize));
    fill_blocks(w, rng);
    return w;
  };
  auto q_w = mk(dims.hidden, dims.q_dim());
  auto k_w = mk(dims.hidden, dims.kv_dim());
  auto v_w = mk(dims.hidden, dims.kv_dim());
  auto o_w = mk(dims.hidden, dims.hidden);
  auto gate_w = mk(dims.hidden, dims.inter);
  auto up_w = mk(dims.hidden, dims.inter);
  auto down_w = mk(dims.inter, dims.hidden);

  std::vector<float> in_norm(dims.hidden, 1.0f);
  std::vector<float> post_norm(dims.hidden, 1.0f);
  std::vector<float> q_b(dims.q_dim()), k_b(dims.kv_dim()), v_b(dims.kv_dim());
  fill_floats(q_b, rng, -0.05f, 0.05f);
  fill_floats(k_b, rng, -0.05f, 0.05f);
  fill_floats(v_b, rng, -0.05f, 0.05f);

  LayerWeights w;
  w.q_proj = q_w.data();
  w.k_proj = k_w.data();
  w.v_proj = v_w.data();
  w.o_proj = o_w.data();
  w.gate_proj = gate_w.data();
  w.up_proj = up_w.data();
  w.down_proj = down_w.data();
  w.input_norm = in_norm.data();
  w.post_norm = post_norm.data();
  w.q_bias = q_b.data();
  w.k_bias = k_b.data();
  w.v_bias = v_b.data();

  std::vector<float> inv_freq =
      littlebit::cpu::build_inv_freq(1000000.0f, dims.head_dim);

  // Reference caches (one per slot) vs multi-sequence caches.
  std::vector<KVCache> ref_caches;
  std::vector<KVCache> ms_caches;
  for (int s = 0; s < kSlots; ++s) {
    ref_caches.emplace_back(dims.kv_heads, kMaxPos, dims.head_dim);
    ms_caches.emplace_back(dims.kv_heads, kMaxPos, dims.head_dim);
  }

  MatmulWorkspace ref_ws, ms_ws;
  ref_ws.ensure(16, std::max(dims.inter, dims.hidden));
  LayerBuffers ref_buf, ms_buf;
  std::vector<float> ref_probs(kMaxPos, 0.0f);
  std::vector<float> ms_probs;

  // Step A: Pre-populate each slot to different lengths via reference vs
  // multiseq.
  const int init_lens[kSlots] = {5, 2, 9, 1};
  for (int s = 0; s < kSlots; ++s) {
    std::vector<float> h_ref(static_cast<size_t>(init_lens[s]) * dims.hidden);
    fill_floats(h_ref, rng);
    std::vector<float> h_ms = h_ref;

    littlebit::cpu::transformer_step_batch(dims, w, ref_caches[s], h_ref.data(),
                                           0, init_lens[s], inv_freq.data(),
                                           ref_ws, ref_buf, ref_probs.data(),
                                           kThreads);
    std::vector<SeqTokenRef> refs;
    for (int p = 0; p < init_lens[s]; ++p) refs.push_back({s, p});
    littlebit::cpu::transformer_step_multiseq(
        dims, w, ms_caches, refs.data(), static_cast<int>(refs.size()),
        h_ms.data(), inv_freq.data(), ms_ws, ms_buf, ms_probs, kThreads);
    assert_close(h_ref, h_ms, 1e-5f, "layer_init_prefill");
  }

  // Step B: Mixed chunked-prefill + decode in ONE batch!
  //   slot 0: decode (pos 5)
  //   slot 1: chunked prefill (pos 2, 3, 4)
  //   slot 2: decode (pos 9)
  //   slot 3: chunked prefill (pos 1, 2)
  std::vector<SeqTokenRef> mixed_refs = {
      {0, 5}, {1, 2}, {1, 3}, {1, 4}, {2, 9}, {3, 1}, {3, 2},
  };
  const int mb = static_cast<int>(mixed_refs.size());
  std::vector<float> h_mixed_ms(static_cast<size_t>(mb) * dims.hidden);
  fill_floats(h_mixed_ms, rng);
  std::vector<float> h_mixed_ref = h_mixed_ms;

  // Run reference one token at a time on each slot's cache.
  for (int i = 0; i < mb; ++i) {
    littlebit::cpu::transformer_step_batch(
        dims, w, ref_caches[mixed_refs[i].slot],
        h_mixed_ref.data() + static_cast<size_t>(i) * dims.hidden,
        mixed_refs[i].pos, 1, inv_freq.data(), ref_ws, ref_buf,
        ref_probs.data(), kThreads);
  }
  littlebit::cpu::transformer_step_multiseq(
      dims, w, ms_caches, mixed_refs.data(), mb, h_mixed_ms.data(),
      inv_freq.data(), ms_ws, ms_buf, ms_probs, kThreads);
  assert_close(h_mixed_ref, h_mixed_ms, 1e-5f, "layer_mixed_prefill_decode");

  // Step C: 6 pure multi-sequence decode steps across all 4 slots.
  int cur_pos[kSlots] = {6, 5, 10, 3};
  for (int step = 0; step < 6; ++step) {
    std::vector<SeqTokenRef> dec_refs;
    for (int s = 0; s < kSlots; ++s) dec_refs.push_back({s, cur_pos[s]++});
    std::vector<float> h_ms(static_cast<size_t>(kSlots) * dims.hidden);
    fill_floats(h_ms, rng);
    std::vector<float> h_ref = h_ms;
    for (int s = 0; s < kSlots; ++s) {
      littlebit::cpu::transformer_step_batch(
          dims, w, ref_caches[s],
          h_ref.data() + static_cast<size_t>(s) * dims.hidden, dec_refs[s].pos,
          1, inv_freq.data(), ref_ws, ref_buf, ref_probs.data(), kThreads);
    }
    littlebit::cpu::transformer_step_multiseq(
        dims, w, ms_caches, dec_refs.data(), kSlots, h_ms.data(),
        inv_freq.data(), ms_ws, ms_buf, ms_probs, kThreads);
    char label[64];
    std::snprintf(label, sizeof(label), "layer_pure_decode_step%d", step);
    assert_close(h_ref, h_ms, 1e-5f, label);
  }

  for (int s = 0; s < kSlots; ++s) {
    char lk[32], lv[32];
    std::snprintf(lk, sizeof(lk), "kv_k_slot%d", s);
    std::snprintf(lv, sizeof(lv), "kv_v_slot%d", s);
    assert_close(ref_caches[s].k, ms_caches[s].k, 1e-5f, lk);
    assert_close(ref_caches[s].v, ms_caches[s].v, 1e-5f, lv);
  }
}

void write_bytes(const std::filesystem::path& path, const void* data,
                 size_t bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "Failed to open %s for writing\n", path.c_str());
    std::exit(1);
  }
  out.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
}

void write_synthetic_model(const std::filesystem::path& dir,
                           const ModelConfig& cfg) {
  std::filesystem::create_directories(dir);
  std::mt19937 rng(202612133);

  // embed_tokens_bf16.bin
  std::vector<uint16_t> embed(static_cast<size_t>(cfg.vocab) * cfg.hidden);
  std::uniform_real_distribution<float> d(-0.4f, 0.4f);
  for (uint16_t& v : embed) {
    float f = d(rng);
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    v = static_cast<uint16_t>(u >> 16);
  }
  write_bytes(dir / "embed_tokens_bf16.bin", embed.data(),
              embed.size() * sizeof(uint16_t));

  // lm_head_int4.bin + norm_fp32.bin
  std::vector<Block> lm_head(static_cast<size_t>(cfg.vocab) *
                             (cfg.hidden / kQuantBlockSize));
  fill_blocks(lm_head, rng);
  write_bytes(dir / "lm_head_int4.bin", lm_head.data(),
              lm_head.size() * sizeof(Block));

  std::vector<float> final_norm(cfg.hidden, 1.0f);
  write_bytes(dir / "norm_fp32.bin", final_norm.data(),
              final_norm.size() * sizeof(float));

  for (int l = 0; l < cfg.layers; ++l) {
    auto ldir = dir / ("layer_" + std::to_string(l));
    std::filesystem::create_directories(ldir);
    auto write_q = [&](const char* name, int out_f, int in_f) {
      std::vector<Block> w(static_cast<size_t>(out_f) *
                           (in_f / kQuantBlockSize));
      fill_blocks(w, rng);
      write_bytes(ldir / name, w.data(), w.size() * sizeof(Block));
    };
    write_q("q_proj.bin", cfg.q_dim(), cfg.hidden);
    write_q("k_proj.bin", cfg.kv_dim(), cfg.hidden);
    write_q("v_proj.bin", cfg.kv_dim(), cfg.hidden);
    write_q("o_proj.bin", cfg.hidden, cfg.hidden);
    write_q("gate_proj.bin", cfg.inter, cfg.hidden);
    write_q("up_proj.bin", cfg.inter, cfg.hidden);
    write_q("down_proj.bin", cfg.hidden, cfg.inter);

    std::vector<float> norm(cfg.hidden, 1.0f);
    write_bytes(ldir / "input_layernorm_weight.bin", norm.data(),
                norm.size() * sizeof(float));
    write_bytes(ldir / "post_attention_layernorm_weight.bin", norm.data(),
                norm.size() * sizeof(float));

    std::vector<float> qb(cfg.q_dim()), kb(cfg.kv_dim()), vb(cfg.kv_dim());
    fill_floats(qb, rng, -0.05f, 0.05f);
    fill_floats(kb, rng, -0.05f, 0.05f);
    fill_floats(vb, rng, -0.05f, 0.05f);
    write_bytes(ldir / "self_attn_q_proj_bias.bin", qb.data(),
                qb.size() * sizeof(float));
    write_bytes(ldir / "self_attn_k_proj_bias.bin", kb.data(),
                kb.size() * sizeof(float));
    write_bytes(ldir / "self_attn_v_proj_bias.bin", vb.data(),
                vb.size() * sizeof(float));
  }
}

struct RequestSpec {
  std::vector<int> prompt;
  int max_new_tokens = 0;
};

std::vector<int> run_reference_request(CpuShard& ref, const RequestSpec& req) {
  ref.reset();
  auto hidden = ref.forward_tokens(req.prompt, 0);
  const int H = ref.config().hidden;
  const float* last =
      hidden.data() + static_cast<size_t>(req.prompt.size() - 1) * H;
  std::vector<int> generated;
  int next_tok = ref.head_tokens(last, 1)[0];
  generated.push_back(next_tok);
  for (int step = 1; step < req.max_new_tokens; ++step) {
    auto h = ref.forward_tokens({next_tok}, ref.position());
    next_tok = ref.head_tokens(h.data(), 1)[0];
    generated.push_back(next_tok);
  }
  return generated;
}

// Runs a mini continuous-batching scheduler with chunked prefill (chunk=4)
// interleaved with decode over a 2-stage pipeline of MultiSeqCpuShards.
std::vector<std::vector<int>> run_pipeline_continuous_batch(
    MultiSeqCpuShard& stage0, MultiSeqCpuShard& stage1,
    const std::vector<RequestSpec>& reqs, int prefill_chunk) {
  struct ActiveReq {
    int req_id = -1;
    int slot = -1;
    int prefill_idx = 0;
    int pending_decode_tok = -1;
    std::vector<int> generated;
  };

  std::vector<std::vector<int>> results(reqs.size());
  std::vector<ActiveReq> active;
  size_t next_arrival = 0;
  const int H = stage0.config().hidden;

  while (next_arrival < reqs.size() || !active.empty()) {
    // Admit waiting requests whenever a slot is free.
    while (next_arrival < reqs.size() &&
           stage0.active_slots() < stage0.max_slots()) {
      const int s0 = stage0.allocate_slot();
      const int s1 = stage1.allocate_slot();
      if (s0 != s1 || s0 < 0) {
        std::fprintf(stderr, "FAIL slot allocation mismatch %d vs %d\n", s0,
                     s1);
        std::exit(1);
      }
      ActiveReq ar;
      ar.req_id = static_cast<int>(next_arrival);
      ar.slot = s0;
      active.push_back(ar);
      ++next_arrival;
    }

    // Build ONE mixed batch: decode tokens for decoding requests + up to
    // `prefill_chunk` tokens for prefilling requests.
    std::vector<int> batch_tokens;
    std::vector<SeqTokenRef> batch_refs;
    // Track which row in the batch produces a next-token prediction for which
    // active request index.
    std::vector<std::pair<size_t, int>> head_targets;

    for (size_t ai = 0; ai < active.size(); ++ai) {
      ActiveReq& ar = active[ai];
      const RequestSpec& req = reqs[static_cast<size_t>(ar.req_id)];
      if (ar.prefill_idx < static_cast<int>(req.prompt.size())) {
        const int rem = static_cast<int>(req.prompt.size()) - ar.prefill_idx;
        const int take = std::min(rem, prefill_chunk);
        const int base_pos = stage0.slot_position(ar.slot);
        for (int k = 0; k < take; ++k) {
          batch_tokens.push_back(req.prompt[static_cast<size_t>(ar.prefill_idx + k)]);
          batch_refs.push_back({ar.slot, base_pos + k});
        }
        ar.prefill_idx += take;
        if (ar.prefill_idx == static_cast<int>(req.prompt.size())) {
          head_targets.push_back({ai, static_cast<int>(batch_tokens.size()) - 1});
        }
      } else {
        batch_tokens.push_back(ar.pending_decode_tok);
        batch_refs.push_back({ar.slot, stage0.slot_position(ar.slot)});
        head_targets.push_back({ai, static_cast<int>(batch_tokens.size()) - 1});
      }
    }

    // Execute stage 0 -> stage 1.
    auto h0 = stage0.forward_tokens_batch(batch_tokens, batch_refs);
    auto h1 = stage1.forward_hidden_batch(h0.data(), batch_refs);

    // Run batched LM head ONLY for rows that need a next-token prediction.
    if (!head_targets.empty()) {
      std::vector<float> head_in(head_targets.size() * static_cast<size_t>(H));
      for (size_t k = 0; k < head_targets.size(); ++k) {
        const int row = head_targets[k].second;
        std::memcpy(head_in.data() + k * static_cast<size_t>(H),
                    h1.data() + static_cast<size_t>(row) * H,
                    static_cast<size_t>(H) * sizeof(float));
      }
      auto next_toks =
          stage1.head_tokens_batch(head_in.data(), static_cast<int>(head_targets.size()));
      for (size_t k = 0; k < head_targets.size(); ++k) {
        ActiveReq& ar = active[head_targets[k].first];
        ar.generated.push_back(next_toks[k]);
        ar.pending_decode_tok = next_toks[k];
      }
    }

    // Retire completed requests and free their slots for the next step.
    std::vector<ActiveReq> still_active;
    for (ActiveReq& ar : active) {
      const RequestSpec& req = reqs[static_cast<size_t>(ar.req_id)];
      if (static_cast<int>(ar.generated.size()) >= req.max_new_tokens) {
        results[static_cast<size_t>(ar.req_id)] = ar.generated;
        stage0.free_slot(ar.slot);
        stage1.free_slot(ar.slot);
      } else {
        still_active.push_back(std::move(ar));
      }
    }
    active = std::move(still_active);
  }

  return results;
}

void test_multiseq_shard_continuous_batching() {
  const std::filesystem::path tmp_dir =
      "/tmp/littlebit_multiseq_test_20261213";
  std::filesystem::remove_all(tmp_dir);

  ModelConfig cfg;
  cfg.hidden = 64;
  cfg.inter = 128;
  cfg.layers = 2;
  cfg.q_heads = 4;
  cfg.kv_heads = 2;
  cfg.head_dim = 16;
  cfg.vocab = 97;
  cfg.max_pos = 64;
  cfg.rope_theta = 1000000.0f;
  cfg.rms_eps = 1e-6f;

  write_synthetic_model(tmp_dir, cfg);

  // Reference single-sequence untouched CpuShard.
  ShardOptions ref_opts;
  ref_opts.layer_begin = 0;
  ref_opts.layer_end = 2;
  ref_opts.owns_embed = true;
  ref_opts.owns_head = true;
  ref_opts.threads = 4;
  CpuShard ref_shard(cfg, tmp_dir.string(), ref_opts);

  std::vector<RequestSpec> reqs = {
      {{3, 11, 27, 42, 5, 19, 88, 12, 7, 61}, 6},  // long prompt
      {{9, 14}, 4},                                 // short prompt
      {{55, 2, 73, 41, 18, 90}, 5},                 // medium prompt
      {{1, 2, 3, 4, 5}, 3},                         // admitted after slot free
      {{80, 12, 44, 67, 23, 9, 31, 50}, 7},         // admitted after slot free
  };

  std::vector<std::vector<int>> ref_outputs;
  for (const auto& r : reqs) {
    ref_outputs.push_back(run_reference_request(ref_shard, r));
  }

  // 2-stage pipeline with max_slots = 3 and prefill_chunk = 4.
  MultiSeqShardOptions s0_opts;
  s0_opts.base = {0, 1, true, false, 4};
  s0_opts.max_slots = 3;
  MultiSeqShardOptions s1_opts;
  s1_opts.base = {1, 2, false, true, 4};
  s1_opts.max_slots = 3;

  MultiSeqCpuShard stage0(cfg, tmp_dir.string(), s0_opts);
  MultiSeqCpuShard stage1(cfg, tmp_dir.string(), s1_opts);

  auto cb_outputs = run_pipeline_continuous_batch(stage0, stage1, reqs, 4);

  for (size_t i = 0; i < reqs.size(); ++i) {
    if (cb_outputs[i] != ref_outputs[i]) {
      std::fprintf(stderr, "FAIL req %zu token mismatch!\n", i);
      std::exit(1);
    }
  }
  std::printf(
      "PASS 2-stage pipeline continuous batching (5 reqs, max_slots=3, "
      "chunk=4): exact token-ID match\n");

  // Also test rollback_slot parity on stage0 + stage1.
  const int slot = stage0.allocate_slot();
  const int slot1 = stage1.allocate_slot();
  if (slot != slot1 || slot < 0) std::exit(1);
  const auto& p = reqs[0].prompt;
  std::vector<SeqTokenRef> p_refs;
  for (size_t i = 0; i < p.size(); ++i) {
    p_refs.push_back({slot, static_cast<int>(i)});
  }
  auto h0 = stage0.forward_tokens_batch(p, p_refs);
  auto h1 = stage1.forward_hidden_batch(h0.data(), p_refs);
  int tok0 = stage1.head_tokens_batch(
      h1.data() + (p.size() - 1) * static_cast<size_t>(cfg.hidden), 1)[0];
  // Advance 2 speculative-like tokens, then roll back 2 positions and verify
  // advancing from the rolled-back position matches ref_outputs[0][1].
  std::vector<int> spec = {tok0, 17};
  std::vector<SeqTokenRef> s_refs = {
      {slot, static_cast<int>(p.size())},
      {slot, static_cast<int>(p.size()) + 1},
  };
  auto sh0 = stage0.forward_tokens_batch(spec, s_refs);
  (void)stage1.forward_hidden_batch(sh0.data(), s_refs);
  stage0.rollback_slot(slot, static_cast<int>(p.size()));
  stage1.rollback_slot(slot, static_cast<int>(p.size()));

  auto rh0 = stage0.forward_tokens_batch({tok0}, {{slot, static_cast<int>(p.size())}});
  auto rh1 = stage1.forward_hidden_batch(rh0.data(), {{slot, static_cast<int>(p.size())}});
  int tok1 = stage1.head_tokens_batch(rh1.data(), 1)[0];
  if (tok0 != ref_outputs[0][0] || tok1 != ref_outputs[0][1]) {
    std::fprintf(stderr, "FAIL rollback token mismatch: got (%d,%d) exp (%d,%d)\n",
                 tok0, tok1, ref_outputs[0][0], ref_outputs[0][1]);
    std::exit(1);
  }
  stage0.free_slot(slot);
  stage1.free_slot(slot);
  std::printf("PASS rollback_slot parity: exact token-ID match\n");

  std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
  test_matmul_reuse_parity();
  test_multiseq_layer_decode_and_mixed();
  test_multiseq_shard_continuous_batching();
  std::printf("ALL MILESTONE 2 PARITY TESTS PASSED\n");
  return 0;
}

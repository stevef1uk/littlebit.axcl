#include "multiseq_step_20261213.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_MULTISEQ_HAVE_NEON 1
#endif

namespace littlebit::cpu {

namespace {

#ifdef LITTLEBIT_MULTISEQ_HAVE_NEON
template <int TileBatch>
void matmul_neon_reuse_tile(const common::Block* weights, const int8_t* qx_base,
                            const float* xscale_base, float* out_base,
                            int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float acc[TileBatch] = {};
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo =
          vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi =
          vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);
      for (int t = 0; t < TileBatch; ++t) {
        const int8_t* xb = qx_base + static_cast<size_t>(t) * in_features +
                           static_cast<size_t>(b) * common::kQuantBlockSize;
        const float scale =
            xscale_base[static_cast<size_t>(t) * blocks + b];
        int32x4_t d = vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(xb));
        d = vdotq_s32(d, whi, vld1q_s8(xb + 16));
        acc[t] += static_cast<float>(vaddvq_s32(d)) * blk.scale * scale;
      }
    }
    for (int t = 0; t < TileBatch; ++t) {
      out_base[static_cast<size_t>(t) * out_features + o] = acc[t];
    }
  }
}
#endif

}  // namespace

void int4_matmul_reuse(const common::Block* weights, const float* inputs,
                       float* outputs, int in_features, int out_features,
                       int batch, common::MatmulWorkspace& workspace,
                       int threads) {
  if (batch <= 0) return;
  workspace.ensure(batch, in_features);

#ifdef LITTLEBIT_MULTISEQ_HAVE_NEON
  const int blocks = in_features / common::kQuantBlockSize;
  for (int t = 0; t < batch; ++t) {
    common::quantize_row_int8(
        inputs + static_cast<size_t>(t) * in_features,
        workspace.qx.data() + static_cast<size_t>(t) * in_features,
        workspace.act_scales.data() + static_cast<size_t>(t) * blocks,
        in_features);
  }

  // Tile into chunks of <= 8 tokens so INT8 activations stay within L1D cache.
  int offset = 0;
  while (offset < batch) {
    const int rem = batch - offset;
    const int8_t* qx_ptr =
        workspace.qx.data() + static_cast<size_t>(offset) * in_features;
    const float* xs_ptr =
        workspace.act_scales.data() + static_cast<size_t>(offset) * blocks;
    float* out_ptr = outputs + static_cast<size_t>(offset) * out_features;

    if (rem >= 8) {
      matmul_neon_reuse_tile<8>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                                out_features, threads);
      offset += 8;
    } else if (rem >= 4) {
      matmul_neon_reuse_tile<4>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                                out_features, threads);
      offset += 4;
    } else if (rem == 3) {
      matmul_neon_reuse_tile<3>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                                out_features, threads);
      offset += 3;
    } else if (rem == 2) {
      matmul_neon_reuse_tile<2>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                                out_features, threads);
      offset += 2;
    } else {
      matmul_neon_reuse_tile<1>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                                out_features, threads);
      offset += 1;
    }
  }
#else
  int4_matmul_bn(weights, inputs, outputs, in_features, out_features, batch,
                 workspace, threads);
#endif
}

void transformer_step_multiseq(const LayerDims& dims,
                               const LayerWeights& weights,
                               std::vector<KVCache>& slot_caches,
                               const SeqTokenRef* refs, int batch,
                               float* hidden, const float* inv_freq,
                               common::MatmulWorkspace& workspace,
                               LayerBuffers& buffers,
                               std::vector<float>& probs_pool, int threads,
                               float eps) {
  if (batch <= 0) return;
  const int H = dims.hidden;
  const int QD = dims.q_dim();
  const int KD = dims.kv_dim();
  const int I = dims.inter;
  assert(QD == H && "q_proj output must equal hidden size");

  const int num_slots = static_cast<int>(slot_caches.size());
  int max_pos = 0;
  for (int t = 0; t < batch; ++t) {
    if (refs[t].slot < 0 || refs[t].slot >= num_slots) {
      throw std::out_of_range("SeqTokenRef slot out of range");
    }
    const KVCache& c = slot_caches[static_cast<size_t>(refs[t].slot)];
    if (refs[t].pos < 0 || refs[t].pos >= c.max_pos) {
      throw std::out_of_range("SeqTokenRef pos out of range");
    }
    if (c.max_pos > max_pos) max_pos = c.max_pos;
  }

  buffers.ensure(dims, batch);
  workspace.ensure(batch, std::max(I, H));

  const int eff_threads = std::max(1, threads);
  const size_t needed_probs =
      static_cast<size_t>(eff_threads) * static_cast<size_t>(max_pos);
  if (probs_pool.size() < needed_probs) {
    probs_pool.assign(needed_probs, 0.0f);
  }

  // 1. Pre-attention RMSNorm.
#pragma omp parallel for schedule(static) if (eff_threads > 1 && batch > 1) \
    num_threads(eff_threads)
  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden + static_cast<size_t>(t) * H, weights.input_norm,
             buffers.normed.data() + static_cast<size_t>(t) * H, H, eps);
  }

  // 2. Batched Q, K, V projections (weights loaded once across all tokens).
  int4_matmul_reuse(weights.q_proj, buffers.normed.data(), buffers.q.data(), H,
                    QD, batch, workspace, eff_threads);
  int4_matmul_reuse(weights.k_proj, buffers.normed.data(), buffers.k.data(), H,
                    KD, batch, workspace, eff_threads);
  int4_matmul_reuse(weights.v_proj, buffers.normed.data(), buffers.v.data(), H,
                    KD, batch, workspace, eff_threads);

  // 3. Group token indices by slot so distinct slots execute in parallel while
  //    tokens within the same slot (e.g., chunked prefill) preserve strict
  //    causal order.
  std::vector<int> unique_slots;
  unique_slots.reserve(static_cast<size_t>(batch));
  for (int t = 0; t < batch; ++t) {
    const int s = refs[t].slot;
    if (std::find(unique_slots.begin(), unique_slots.end(), s) ==
        unique_slots.end()) {
      unique_slots.push_back(s);
    }
  }

  const int n_unique = static_cast<int>(unique_slots.size());
#pragma omp parallel for schedule(dynamic, 1) if (eff_threads > 1 && n_unique > 1) \
    num_threads(eff_threads)
  for (int ui = 0; ui < n_unique; ++ui) {
    const int slot = unique_slots[static_cast<size_t>(ui)];
    KVCache& cache = slot_caches[static_cast<size_t>(slot)];
#if defined(_OPENMP)
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    float* probs =
        probs_pool.data() + static_cast<size_t>(tid) * static_cast<size_t>(max_pos);

    int prev_pos = -1;
    for (int t = 0; t < batch; ++t) {
      if (refs[t].slot != slot) continue;
      const int pos = refs[t].pos;
      assert(pos > prev_pos &&
             "tokens for the same slot must be in strictly increasing pos order");
      prev_pos = pos;

      float* qt = buffers.q.data() + static_cast<size_t>(t) * QD;
      float* kt = buffers.k.data() + static_cast<size_t>(t) * KD;
      float* vt = buffers.v.data() + static_cast<size_t>(t) * KD;

      for (int i = 0; i < QD; ++i) qt[i] += weights.q_bias[i];
      for (int i = 0; i < KD; ++i) {
        kt[i] += weights.k_bias[i];
        vt[i] += weights.v_bias[i];
      }

      apply_rope(qt, dims.q_heads, dims.head_dim, pos, inv_freq);
      apply_rope(kt, dims.kv_heads, dims.head_dim, pos, inv_freq);

      for (int kh = 0; kh < dims.kv_heads; ++kh) {
        cache.append(kh, pos, kt + static_cast<size_t>(kh) * dims.head_dim,
                     vt + static_cast<size_t>(kh) * dims.head_dim);
      }

      attention_single(cache, qt,
                       buffers.attn.data() + static_cast<size_t>(t) * QD, pos,
                       dims.q_heads, dims.kv_heads, dims.head_dim, probs);
    }
  }

  // 4. Batched O projection + residual.
  int4_matmul_reuse(weights.o_proj, buffers.attn.data(), buffers.o.data(), H, H,
                    batch, workspace, eff_threads);
  for (int i = 0; i < batch * H; ++i) hidden[i] += buffers.o[i];

  // 5. Post-attention RMSNorm.
#pragma omp parallel for schedule(static) if (eff_threads > 1 && batch > 1) \
    num_threads(eff_threads)
  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden + static_cast<size_t>(t) * H, weights.post_norm,
             buffers.normed.data() + static_cast<size_t>(t) * H, H, eps);
  }

  // 6. Batched MLP (gate, up, SwiGLU, down) + residual.
  int4_matmul_reuse(weights.gate_proj, buffers.normed.data(),
                    buffers.gate.data(), H, I, batch, workspace, eff_threads);
  int4_matmul_reuse(weights.up_proj, buffers.normed.data(), buffers.up.data(),
                    H, I, batch, workspace, eff_threads);
#pragma omp parallel for schedule(static) if (eff_threads > 1 && batch > 1) \
    num_threads(eff_threads)
  for (int t = 0; t < batch; ++t) {
    silu_mul_inplace(buffers.gate.data() + static_cast<size_t>(t) * I,
                     buffers.up.data() + static_cast<size_t>(t) * I, I);
  }
  int4_matmul_reuse(weights.down_proj, buffers.gate.data(), buffers.mlp.data(),
                    I, H, batch, workspace, eff_threads);
  for (int i = 0; i < batch * H; ++i) hidden[i] += buffers.mlp[i];
}

}  // namespace littlebit::cpu

#include "transformer.h"

#include <cassert>
#include <cstring>

namespace littlebit::cpu {

void LayerBuffers::ensure(const LayerDims& dims, int max_batch) {
  const size_t h = static_cast<size_t>(max_batch) * dims.hidden;
  const size_t q = static_cast<size_t>(max_batch) * dims.q_dim();
  const size_t kv = static_cast<size_t>(max_batch) * dims.kv_dim();
  const size_t inter = static_cast<size_t>(max_batch) * dims.inter;

  if (normed.size() != h) normed.assign(h, 0.0f);
  if (this->q.size() != q) this->q.assign(q, 0.0f);
  if (k.size() != kv) k.assign(kv, 0.0f);
  if (v.size() != kv) v.assign(kv, 0.0f);
  if (attn.size() != q) attn.assign(q, 0.0f);
  if (o.size() != h) o.assign(h, 0.0f);
  if (gate.size() != inter) gate.assign(inter, 0.0f);
  if (up.size() != inter) up.assign(inter, 0.0f);
  if (mlp.size() != h) mlp.assign(h, 0.0f);
}

void transformer_step_batch(const LayerDims& dims, const LayerWeights& weights,
                            KVCache& cache, float* hidden, int p0, int batch,
                            const float* inv_freq, MatmulWorkspace& workspace,
                            LayerBuffers& buffers, float* probs, int threads,
                            float eps) {
  const int H = dims.hidden;
  const int QD = dims.q_dim();
  const int KD = dims.kv_dim();
  const int I = dims.inter;
  assert(QD == H && "q_proj output must equal hidden size");

  buffers.ensure(dims, batch);

  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden + static_cast<size_t>(t) * H, weights.input_norm,
             buffers.normed.data() + static_cast<size_t>(t) * H, H, eps);
  }

  int4_matmul_bn(weights.q_proj, buffers.normed.data(), buffers.q.data(), H, QD,
                 batch, workspace, threads);
  int4_matmul_bn(weights.k_proj, buffers.normed.data(), buffers.k.data(), H, KD,
                 batch, workspace, threads);
  int4_matmul_bn(weights.v_proj, buffers.normed.data(), buffers.v.data(), H, KD,
                 batch, workspace, threads);

  for (int t = 0; t < batch; ++t) {
    float* qt = buffers.q.data() + static_cast<size_t>(t) * QD;
    float* kt = buffers.k.data() + static_cast<size_t>(t) * KD;
    float* vt = buffers.v.data() + static_cast<size_t>(t) * KD;

    for (int i = 0; i < QD; ++i) qt[i] += weights.q_bias[i];
    for (int i = 0; i < KD; ++i) {
      kt[i] += weights.k_bias[i];
      vt[i] += weights.v_bias[i];
    }

    apply_rope(qt, dims.q_heads, dims.head_dim, p0 + t, inv_freq);
    apply_rope(kt, dims.kv_heads, dims.head_dim, p0 + t, inv_freq);

    for (int kh = 0; kh < dims.kv_heads; ++kh) {
      cache.append(kh, p0 + t, kt + static_cast<size_t>(kh) * dims.head_dim,
                   vt + static_cast<size_t>(kh) * dims.head_dim);
    }

    attention_single(cache, qt,
                     buffers.attn.data() + static_cast<size_t>(t) * QD, p0 + t,
                     dims.q_heads, dims.kv_heads, dims.head_dim, probs);
  }

  int4_matmul_bn(weights.o_proj, buffers.attn.data(), buffers.o.data(), H, H,
                 batch, workspace, threads);
  for (int i = 0; i < batch * H; ++i) hidden[i] += buffers.o[i];

  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden + static_cast<size_t>(t) * H, weights.post_norm,
             buffers.normed.data() + static_cast<size_t>(t) * H, H, eps);
  }

  int4_matmul_bn(weights.gate_proj, buffers.normed.data(), buffers.gate.data(),
                 H, I, batch, workspace, threads);
  int4_matmul_bn(weights.up_proj, buffers.normed.data(), buffers.up.data(), H,
                 I, batch, workspace, threads);
  silu_mul_inplace(buffers.gate.data(), buffers.up.data(), batch * I);
  int4_matmul_bn(weights.down_proj, buffers.gate.data(), buffers.mlp.data(), I,
                 H, batch, workspace, threads);
  for (int i = 0; i < batch * H; ++i) hidden[i] += buffers.mlp[i];
}

} // namespace littlebit::cpu

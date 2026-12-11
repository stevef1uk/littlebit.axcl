#pragma once

#include <vector>

#include "common/quantization/quant_block.h"
#include "matmul.h"
#include "ops.h"

namespace littlebit::cpu {

struct LayerDims {
  int hidden = 0;
  int inter = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;

  int q_dim() const { return q_heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }
};

// Non-owning view over one layer's weights (INT4 blocks + f32 vectors).
struct LayerWeights {
  const common::Block* q_proj = nullptr;
  const common::Block* k_proj = nullptr;
  const common::Block* v_proj = nullptr;
  const common::Block* o_proj = nullptr;
  const common::Block* gate_proj = nullptr;
  const common::Block* up_proj = nullptr;
  const common::Block* down_proj = nullptr;
  const float* input_norm = nullptr;
  const float* post_norm = nullptr;
  const float* q_bias = nullptr;
  const float* k_bias = nullptr;
  const float* v_bias = nullptr;
};

// Reusable per-layer scratch buffers sized for a maximum batch.
struct LayerBuffers {
  std::vector<float> normed;
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> attn;
  std::vector<float> o;
  std::vector<float> gate;
  std::vector<float> up;
  std::vector<float> mlp;

  void ensure(const LayerDims& dims, int max_batch);
};

// Process `batch` tokens starting at absolute position `p0`, updating the KV
// cache and residual stream in place. `probs` must hold cache.max_pos floats.
void transformer_step_batch(const LayerDims& dims, const LayerWeights& weights,
                            KVCache& cache, float* hidden, int p0, int batch,
                            const float* inv_freq, MatmulWorkspace& workspace,
                            LayerBuffers& buffers, float* probs,
                            int threads = 1, float eps = 1e-6f);

} // namespace littlebit::cpu

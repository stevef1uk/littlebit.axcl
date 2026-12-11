#pragma once

#include <vector>

namespace littlebit::cpu {

void rms_norm(const float* x, const float* weight, float* out, int n,
              float eps = 1e-6f);

std::vector<float> build_inv_freq(float rope_theta, int head_dim);

// Rotate query/key vectors in place using the interleaved-half convention:
// pair (i, i + head_dim/2) for i in [0, head_dim/2).
void apply_rope(float* vec, int num_heads, int head_dim, int pos,
                const float* inv_freq);

void silu_mul_inplace(float* gate, const float* up, int n);

// Per-layer KV cache laid out as [kv_head][pos][head_dim].
struct KVCache {
  int kv_heads = 0;
  int max_pos = 0;
  int head_dim = 0;
  std::vector<float> k;
  std::vector<float> v;

  KVCache() = default;
  KVCache(int kv_heads_, int max_pos_, int head_dim_);

  void reset();
  float* key(int kv_head, int pos);
  const float* key(int kv_head, int pos) const;
  float* value(int kv_head, int pos);
  const float* value(int kv_head, int pos) const;
  void append(int kv_head, int pos, const float* k_src, const float* v_src);
};

// Causal attention for a single query position. `probs` must hold at least
// (pos_t + 1) floats of scratch space.
void attention_single(const KVCache& cache, const float* q, float* out,
                      int pos_t, int q_heads, int kv_heads, int head_dim,
                      float* probs);

} // namespace littlebit::cpu

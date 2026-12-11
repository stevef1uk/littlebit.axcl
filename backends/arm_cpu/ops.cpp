#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace littlebit::cpu {

void rms_norm(const float* x, const float* weight, float* out, int n,
              float eps) {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv * weight[i];
}

std::vector<float> build_inv_freq(float rope_theta, int head_dim) {
  std::vector<float> inv_freq(head_dim / 2);
  for (int i = 0; i < head_dim / 2; ++i) {
    inv_freq[i] = static_cast<float>(
        1.0 / std::pow(static_cast<double>(rope_theta),
                       (2.0 * i) / static_cast<double>(head_dim)));
  }
  return inv_freq;
}

void apply_rope(float* vec, int num_heads, int head_dim, int pos,
                const float* inv_freq) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float angle = static_cast<float>(pos) * inv_freq[i];
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    for (int h = 0; h < num_heads; ++h) {
      float* hd = vec + h * head_dim;
      const float f = hd[i];
      const float sec = hd[i + half];
      hd[i] = f * c - sec * s;
      hd[i + half] = f * s + sec * c;
    }
  }
}

void silu_mul_inplace(float* gate, const float* up, int n) {
  for (int i = 0; i < n; ++i) {
    const float g = gate[i];
    gate[i] = (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * up[i];
  }
}

KVCache::KVCache(int kv_heads_, int max_pos_, int head_dim_)
    : kv_heads(kv_heads_),
      max_pos(max_pos_),
      head_dim(head_dim_),
      k(static_cast<size_t>(kv_heads_) * max_pos_ * head_dim_, 0.0f),
      v(static_cast<size_t>(kv_heads_) * max_pos_ * head_dim_, 0.0f) {}

void KVCache::reset() {
  std::fill(k.begin(), k.end(), 0.0f);
  std::fill(v.begin(), v.end(), 0.0f);
}

float* KVCache::key(int kv_head, int pos) {
  return k.data() + (static_cast<size_t>(kv_head) * max_pos + pos) * head_dim;
}

const float* KVCache::key(int kv_head, int pos) const {
  return k.data() + (static_cast<size_t>(kv_head) * max_pos + pos) * head_dim;
}

float* KVCache::value(int kv_head, int pos) {
  return v.data() + (static_cast<size_t>(kv_head) * max_pos + pos) * head_dim;
}

const float* KVCache::value(int kv_head, int pos) const {
  return v.data() + (static_cast<size_t>(kv_head) * max_pos + pos) * head_dim;
}

void KVCache::append(int kv_head, int pos, const float* k_src,
                     const float* v_src) {
  std::memcpy(key(kv_head, pos), k_src, head_dim * sizeof(float));
  std::memcpy(value(kv_head, pos), v_src, head_dim * sizeof(float));
}

void attention_single(const KVCache& cache, const float* q, float* out,
                      int pos_t, int q_heads, int kv_heads, int head_dim,
                      float* probs) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int len = pos_t + 1;
  const int q_per_kv = q_heads / kv_heads;

  for (int kh = 0; kh < kv_heads; ++kh) {
    for (int qg = 0; qg < q_per_kv; ++qg) {
      const int qh = kh * q_per_kv + qg;
      const float* qh_ptr = q + static_cast<size_t>(qh) * head_dim;

      float max_s = -INFINITY;
      for (int p = 0; p < len; ++p) {
        const float* kp = cache.key(kh, p);
        float acc = 0.0f;
        for (int d = 0; d < head_dim; ++d) acc += kp[d] * qh_ptr[d];
        const float s = acc * scale;
        probs[p] = s;
        if (s > max_s) max_s = s;
      }

      float sum_e = 0.0f;
      for (int p = 0; p < len; ++p) {
        const float e = std::exp(probs[p] - max_s);
        probs[p] = e;
        sum_e += e;
      }
      const float inv_sum = 1.0f / sum_e;

      float* oh_ptr = out + static_cast<size_t>(qh) * head_dim;
      std::fill(oh_ptr, oh_ptr + head_dim, 0.0f);
      for (int p = 0; p < len; ++p) {
        const float w = probs[p] * inv_sum;
        const float* vp = cache.value(kh, p);
        for (int d = 0; d < head_dim; ++d) oh_ptr[d] += w * vp[d];
      }
    }
  }
}

} // namespace littlebit::cpu

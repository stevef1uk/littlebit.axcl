#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "ops.h"

using namespace littlebit::cpu;

namespace {
std::vector<float> random_vec(size_t n, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

double max_rel_diff(const std::vector<float>& a, const std::vector<double>& b,
                    double denom) {
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]) / denom);
  }
  return m;
}
} // namespace

static void test_rms_norm() {
  std::mt19937 rng(1);
  const int n = 64;
  const float eps = 1e-6f;
  auto x = random_vec(n, rng);
  auto w = random_vec(n, rng);
  std::vector<float> out(n);
  rms_norm(x.data(), w.data(), out.data(), n, eps);

  double ss = 0.0;
  for (float v : x) ss += static_cast<double>(v) * v;
  const double inv = 1.0 / std::sqrt(ss / n + eps);
  std::vector<double> ref(n);
  for (int i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];

  const double rel = max_rel_diff(out, ref, 1.0);
  std::cout << "rms_norm rel max diff=" << rel << "\n";
  assert(rel < 1e-5);
}

static void test_rope() {
  std::mt19937 rng(2);
  const int heads = 3;
  const int head_dim = 8;
  const int pos = 7;
  const float theta = 1e6f;
  auto inv_freq = build_inv_freq(theta, head_dim);

  auto vec = random_vec(static_cast<size_t>(heads) * head_dim, rng);
  auto before = vec;
  apply_rope(vec.data(), heads, head_dim, pos, inv_freq.data());

  std::vector<double> ref(vec.size());
  const int half = head_dim / 2;
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < half; ++i) {
      const double angle = pos * static_cast<double>(inv_freq[i]);
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      const double f = before[h * head_dim + i];
      const double sec = before[h * head_dim + i + half];
      ref[h * head_dim + i] = f * c - sec * s;
      ref[h * head_dim + i + half] = f * s + sec * c;
    }
  }
  const double rel = max_rel_diff(vec, ref, 1.0);
  std::cout << "rope rel max diff=" << rel << "\n";
  assert(rel < 1e-4);

  for (int h = 0; h < heads; ++h) {
    double b = 0.0, a = 0.0;
    for (int d = 0; d < head_dim; ++d) {
      b += static_cast<double>(before[h * head_dim + d]) * before[h * head_dim + d];
      a += static_cast<double>(vec[h * head_dim + d]) * vec[h * head_dim + d];
    }
    assert(std::abs(a - b) / std::max(b, 1e-9) < 1e-3);
  }

  auto zero = random_vec(vec.size(), rng);
  auto zc = zero;
  apply_rope(zero.data(), heads, head_dim, 0, inv_freq.data());
  for (size_t i = 0; i < zero.size(); ++i) assert(std::abs(zero[i] - zc[i]) < 1e-6f);
}

static void test_kv_cache() {
  KVCache c(2, 4, 3);
  std::vector<float> k = {1, 2, 3};
  std::vector<float> v = {4, 5, 6};
  c.append(1, 2, k.data(), v.data());
  assert(c.key(1, 2)[0] == 1.0f && c.key(1, 2)[2] == 3.0f);
  assert(c.value(1, 2)[0] == 4.0f && c.value(1, 2)[2] == 6.0f);
  assert(c.key(0, 2)[0] == 0.0f);
  c.reset();
  assert(c.key(1, 2)[0] == 0.0f);
  std::cout << "kv_cache OK\n";
}

static void test_attention() {
  std::mt19937 rng(3);
  const int q_heads = 4;
  const int kv_heads = 2;
  const int head_dim = 8;
  const int max_pos = 6;
  const int pos_t = 4;
  const int len = pos_t + 1;
  const int q_per_kv = q_heads / kv_heads;

  KVCache cache(kv_heads, max_pos, head_dim);
  std::vector<std::vector<float>> keys(static_cast<size_t>(len) * kv_heads);
  std::vector<std::vector<float>> vals(static_cast<size_t>(len) * kv_heads);
  for (int kh = 0; kh < kv_heads; ++kh) {
    for (int p = 0; p < len; ++p) {
      auto* k = &keys[static_cast<size_t>(kh) * len + p];
      auto* v = &vals[static_cast<size_t>(kh) * len + p];
      *k = random_vec(head_dim, rng);
      *v = random_vec(head_dim, rng);
      cache.append(kh, p, k->data(), v->data());
    }
  }

  auto q = random_vec(static_cast<size_t>(q_heads) * head_dim, rng);
  std::vector<float> out(static_cast<size_t>(q_heads) * head_dim);
  std::vector<float> probs(max_pos);
  attention_single(cache, q.data(), out.data(), pos_t, q_heads, kv_heads,
                   head_dim, probs.data());

  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  std::vector<double> ref(out.size());
  for (int qh = 0; qh < q_heads; ++qh) {
    const int kh = qh / q_per_kv;
    std::vector<double> s(len);
    double mx = -INFINITY;
    for (int p = 0; p < len; ++p) {
      const auto& k = keys[static_cast<size_t>(kh) * len + p];
      double acc = 0.0;
      for (int d = 0; d < head_dim; ++d) {
        acc += static_cast<double>(k[d]) * q[static_cast<size_t>(qh) * head_dim + d];
      }
      s[p] = acc * scale;
      mx = std::max(mx, s[p]);
    }
    double sum = 0.0;
    for (int p = 0; p < len; ++p) sum += std::exp(s[p] - mx);
    for (int d = 0; d < head_dim; ++d) {
      double acc = 0.0;
      for (int p = 0; p < len; ++p) {
        const auto& v = vals[static_cast<size_t>(kh) * len + p];
        acc += (std::exp(s[p] - mx) / sum) * v[d];
      }
      ref[static_cast<size_t>(qh) * head_dim + d] = acc;
    }
  }

  const double rel = max_rel_diff(out, ref, 1.0);
  std::cout << "attention rel max diff=" << rel << "\n";
  assert(rel < 1e-5);
}

static void test_silu_mul() {
  std::vector<float> gate = {0.0f, 1.0f, -1.0f, 8.0f};
  std::vector<float> up = {2.0f, 2.0f, 2.0f, 1.0f};
  auto expected = gate;
  silu_mul_inplace(gate.data(), up.data(), static_cast<int>(gate.size()));
  for (size_t i = 0; i < gate.size(); ++i) {
    const double g = expected[i];
    const double ref = (g / (1.0 + std::exp(-g))) * up[i];
    assert(std::abs(gate[i] - ref) < 1e-5);
  }
  std::cout << "silu_mul OK\n";
}

int main() {
  test_rms_norm();
  test_rope();
  test_kv_cache();
  test_attention();
  test_silu_mul();
  std::cout << "OK\n";
  return 0;
}

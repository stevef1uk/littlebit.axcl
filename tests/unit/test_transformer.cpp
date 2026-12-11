#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "transformer.h"

using littlebit::common::Block;
using littlebit::common::MatmulWorkspace;
using littlebit::common::quantize_row_int4;
using namespace littlebit::cpu;

namespace {

struct TinyLayer {
  LayerDims dims{32, 64, 4, 2, 8};
  std::vector<Block> q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias, inv_freq;
  LayerWeights weights;
};

std::vector<float> random_vec(size_t n, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

std::vector<Block> make_blocks(int out, int in, std::mt19937& rng) {
  const int blocks = in / littlebit::common::kQuantBlockSize;
  auto w = random_vec(static_cast<size_t>(out) * in, rng);
  std::vector<Block> b(static_cast<size_t>(out) * blocks);
  for (int o = 0; o < out; ++o) {
    quantize_row_int4(&w[static_cast<size_t>(o) * in],
                      &b[static_cast<size_t>(o) * blocks], in);
  }
  return b;
}

std::vector<Block> zero_blocks(int out, int in) {
  const int blocks = in / littlebit::common::kQuantBlockSize;
  std::vector<Block> b(static_cast<size_t>(out) * blocks);
  for (auto& blk : b) {
    blk.scale = 1e-12f;
    for (int j = 0; j < 16; ++j) blk.q[j] = 0x88;
  }
  return b;
}

TinyLayer make_layer(std::mt19937& rng) {
  TinyLayer l;
  const auto& d = l.dims;
  l.q_proj = make_blocks(d.q_dim(), d.hidden, rng);
  l.k_proj = make_blocks(d.kv_dim(), d.hidden, rng);
  l.v_proj = make_blocks(d.kv_dim(), d.hidden, rng);
  l.o_proj = make_blocks(d.hidden, d.hidden, rng);
  l.gate_proj = make_blocks(d.inter, d.hidden, rng);
  l.up_proj = make_blocks(d.inter, d.hidden, rng);
  l.down_proj = make_blocks(d.hidden, d.inter, rng);
  l.input_norm = random_vec(d.hidden, rng);
  l.post_norm = random_vec(d.hidden, rng);
  l.q_bias = random_vec(d.q_dim(), rng);
  l.k_bias = random_vec(d.kv_dim(), rng);
  l.v_bias = random_vec(d.kv_dim(), rng);
  l.inv_freq = build_inv_freq(1e6f, d.head_dim);
  l.weights = {l.q_proj.data(),      l.k_proj.data(), l.v_proj.data(),
               l.o_proj.data(),      l.gate_proj.data(), l.up_proj.data(),
               l.down_proj.data(),   l.input_norm.data(), l.post_norm.data(),
               l.q_bias.data(),      l.k_bias.data(), l.v_bias.data()};
  return l;
}

} // namespace

static void test_batch_matches_sequential() {
  std::mt19937 rng(42);
  TinyLayer layer = make_layer(rng);
  const auto& d = layer.dims;
  const int H = d.hidden;
  const int batch = 3;
  const int max_pos = 8;

  auto initial = random_vec(static_cast<size_t>(batch) * H, rng);

  KVCache cache_batch(d.kv_heads, max_pos, d.head_dim);
  MatmulWorkspace ws;
  ws.ensure(batch, d.inter);
  LayerBuffers bufs;
  std::vector<float> probs(max_pos);

  std::vector<float> h_batch = initial;
  transformer_step_batch(d, layer.weights, cache_batch, h_batch.data(), 0,
                         batch, layer.inv_freq.data(), ws, bufs, probs.data(),
                         1);

  KVCache cache_seq(d.kv_heads, max_pos, d.head_dim);
  for (int t = 0; t < batch; ++t) {
    std::vector<float> h1(initial.begin() + static_cast<size_t>(t) * H,
                          initial.begin() + static_cast<size_t>(t + 1) * H);
    transformer_step_batch(d, layer.weights, cache_seq, h1.data(), t, 1,
                           layer.inv_freq.data(), ws, bufs, probs.data(), 1);
    for (int i = 0; i < H; ++i) {
      const float diff = std::abs(h1[i] - h_batch[static_cast<size_t>(t) * H + i]);
      assert(diff < 1e-6f);
    }
  }
  std::cout << "batch==sequential OK\n";
}

static void test_zero_weights_are_identity() {
  std::mt19937 rng(7);
  TinyLayer layer;
  const auto& d = layer.dims;
  layer.q_proj = zero_blocks(d.q_dim(), d.hidden);
  layer.k_proj = zero_blocks(d.kv_dim(), d.hidden);
  layer.v_proj = zero_blocks(d.kv_dim(), d.hidden);
  layer.o_proj = zero_blocks(d.hidden, d.hidden);
  layer.gate_proj = zero_blocks(d.inter, d.hidden);
  layer.up_proj = zero_blocks(d.inter, d.hidden);
  layer.down_proj = zero_blocks(d.hidden, d.inter);
  layer.input_norm.assign(d.hidden, 1.0f);
  layer.post_norm.assign(d.hidden, 1.0f);
  layer.q_bias.assign(d.q_dim(), 0.0f);
  layer.k_bias.assign(d.kv_dim(), 0.0f);
  layer.v_bias.assign(d.kv_dim(), 0.0f);
  layer.inv_freq = build_inv_freq(1e6f, d.head_dim);
  layer.weights = {layer.q_proj.data(),      layer.k_proj.data(),
                   layer.v_proj.data(),      layer.o_proj.data(),
                   layer.gate_proj.data(),   layer.up_proj.data(),
                   layer.down_proj.data(),   layer.input_norm.data(),
                   layer.post_norm.data(),   layer.q_bias.data(),
                   layer.k_bias.data(),      layer.v_bias.data()};

  const int H = d.hidden;
  const int max_pos = 8;
  KVCache cache(d.kv_heads, max_pos, d.head_dim);
  MatmulWorkspace ws;
  ws.ensure(1, d.inter);
  LayerBuffers bufs;
  std::vector<float> probs(max_pos);

  auto hidden = random_vec(H, rng);
  const auto before = hidden;
  transformer_step_batch(d, layer.weights, cache, hidden.data(), 0, 1,
                         layer.inv_freq.data(), ws, bufs, probs.data(), 1);
  for (int i = 0; i < H; ++i) assert(std::abs(hidden[i] - before[i]) < 1e-6f);
  std::cout << "zero-weight identity OK\n";
}

int main() {
  test_batch_matches_sequential();
  test_zero_weights_are_identity();
  std::cout << "OK\n";
  return 0;
}

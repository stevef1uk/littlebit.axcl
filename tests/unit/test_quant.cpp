#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "backend.h"
#include "common/quantization/quant_block.h"
#include "matmul.h"

using littlebit::common::Block;
using littlebit::common::MatmulWorkspace;
using littlebit::common::dequantize_row_int4;
using littlebit::common::kQuantBlockSize;
using littlebit::common::quantize_row_int4;
using littlebit::common::quantize_row_int8;
using littlebit::cpu::int4_matmul_bn;
using littlebit::cpu::int4_matmul_scalar;

static void test_block_bits() {
  assert(sizeof(Block) == 20);

  Block b{};
  b.scale = 1.0f;
  b.q[0] = 0x21; // low nibble 1 -> -7 at elem 0, high nibble 2 -> -6 at elem 16
  float out[kQuantBlockSize];
  dequantize_row_int4(&b, out, kQuantBlockSize);

  assert(out[0] == -7.0f);
  assert(out[16] == -6.0f);
  for (int j = 1; j < 16; ++j) assert(out[j] == -8.0f);
  for (int j = 17; j < 32; ++j) assert(out[j] == -8.0f);
  std::cout << "block packing OK\n";
}

static float rmse(const std::vector<float>& a, const std::vector<float>& b) {
  double se = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    se += d * d;
  }
  return static_cast<float>(std::sqrt(se / a.size()));
}

static void test_int4_roundtrip() {
  std::mt19937 rng(12345);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  const int in = 128;
  const int out = 64;
  std::vector<float> w(static_cast<size_t>(out) * in);
  for (auto& v : w) v = dist(rng);

  std::vector<Block> blocks(static_cast<size_t>(out) * (in / kQuantBlockSize));
  std::vector<float> deq(w.size());
  for (int o = 0; o < out; ++o) {
    quantize_row_int4(&w[static_cast<size_t>(o) * in],
                      &blocks[static_cast<size_t>(o) * (in / kQuantBlockSize)], in);
    dequantize_row_int4(&blocks[static_cast<size_t>(o) * (in / kQuantBlockSize)],
                        &deq[static_cast<size_t>(o) * in], in);
  }

  double sr = 0.0;
  for (float v : w) sr += static_cast<double>(v) * v;
  const float rms = static_cast<float>(std::sqrt(sr / w.size()));
  const float rel = rmse(w, deq) / rms;

  std::cout << "int4 roundtrip rel RMSE=" << rel << "\n";
  assert(rel < 0.15f);
}

static void test_matmul_matches_reference() {
  std::mt19937 rng(999);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  const int in = 64;
  const int out = 48;
  const int batch = 3;
  const int blocks_per_row = in / kQuantBlockSize;

  std::vector<float> w(static_cast<size_t>(out) * in);
  std::vector<float> x(static_cast<size_t>(batch) * in);
  for (auto& v : w) v = dist(rng);
  for (auto& v : x) v = dist(rng);

  std::vector<Block> blocks(static_cast<size_t>(out) * blocks_per_row);
  std::vector<float> wd(w.size());
  for (int o = 0; o < out; ++o) {
    quantize_row_int4(&w[static_cast<size_t>(o) * in],
                      &blocks[static_cast<size_t>(o) * blocks_per_row], in);
    dequantize_row_int4(&blocks[static_cast<size_t>(o) * blocks_per_row],
                        &wd[static_cast<size_t>(o) * in], in);
  }

  std::vector<int8_t> xq(x.size());
  std::vector<float> xs(static_cast<size_t>(batch) * blocks_per_row);
  std::vector<float> xd(x.size());
  for (int t = 0; t < batch; ++t) {
    quantize_row_int8(&x[static_cast<size_t>(t) * in],
                      &xq[static_cast<size_t>(t) * in],
                      &xs[static_cast<size_t>(t) * blocks_per_row], in);
    for (int i = 0; i < in; ++i) {
      const int b = i / kQuantBlockSize;
      xd[static_cast<size_t>(t) * in + i] =
          static_cast<float>(xq[static_cast<size_t>(t) * in + i]) *
          xs[static_cast<size_t>(t) * blocks_per_row + b];
    }
  }

  std::vector<double> ref(static_cast<size_t>(batch) * out, 0.0);
  for (int t = 0; t < batch; ++t) {
    for (int o = 0; o < out; ++o) {
      double acc = 0.0;
      for (int i = 0; i < in; ++i) {
        acc += static_cast<double>(wd[static_cast<size_t>(o) * in + i]) *
               xd[static_cast<size_t>(t) * in + i];
      }
      ref[static_cast<size_t>(t) * out + o] = acc;
    }
  }

  MatmulWorkspace ws;
  ws.ensure(batch, in);
  std::vector<float> got(x.size() ? static_cast<size_t>(batch) * out : 0);
  int4_matmul_scalar(blocks.data(), x.data(), got.data(), in, out, batch, ws, 1);

  std::vector<float> got_bn(got.size());
  int4_matmul_bn(blocks.data(), x.data(), got_bn.data(), in, out, batch, ws, 1);

  double max_abs = 0.0;
  double max_diff = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    max_abs = std::max(max_abs, std::abs(ref[i]));
    max_diff = std::max(max_diff, std::abs(static_cast<double>(got[i]) - ref[i]));
    assert(got[i] == got_bn[i]);
  }

  const double rel = max_diff / std::max(max_abs, 1e-6);
  std::cout << "matmul vs reference rel max diff=" << rel
            << " (max |y|=" << max_abs << ")\n";
  assert(rel < 1e-4);
}

static void test_simd_parity() {
  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  const int in = 96;
  const int out = 40;
  const int batch = 4;
  const int blocks_per_row = in / kQuantBlockSize;

  std::vector<float> w(static_cast<size_t>(out) * in);
  std::vector<float> x(static_cast<size_t>(batch) * in);
  for (auto& v : w) v = dist(rng);
  for (auto& v : x) v = dist(rng);

  std::vector<Block> blocks(static_cast<size_t>(out) * blocks_per_row);
  for (int o = 0; o < out; ++o) {
    quantize_row_int4(&w[static_cast<size_t>(o) * in],
                      &blocks[static_cast<size_t>(o) * blocks_per_row], in);
  }

  MatmulWorkspace ws;
  ws.ensure(batch, in);
  std::vector<float> ref(static_cast<size_t>(batch) * out);
  std::vector<float> got(static_cast<size_t>(batch) * out);

  int4_matmul_scalar(blocks.data(), x.data(), ref.data(), in, out, batch, ws, 1);
  int4_matmul_bn(blocks.data(), x.data(), got.data(), in, out, batch, ws, 1);

  for (size_t i = 0; i < ref.size(); ++i) assert(ref[i] == got[i]);

  std::cout << "dispatch kernel=" << littlebit::cpu::kernel_mode_name(
                   littlebit::cpu::kernel_mode())
            << " parity OK\n";
}

int main() {
  test_block_bits();
  test_int4_roundtrip();
  test_matmul_matches_reference();
  test_simd_parity();
  std::cout << "OK\n";
  return 0;
}

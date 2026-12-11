#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

#include "common/quantization/quant_block.h"
#include "matmul.h"

int main() {
  using namespace littlebit::common;
  using namespace littlebit::cpu;
  std::mt19937 rng(20261211);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  for (int in : {32, 96, 512}) {
    const int out = 41;
    const int blocks_per_row = in / kQuantBlockSize;
    std::vector<float> weights(static_cast<size_t>(out) * in);
    std::vector<Block> blocks(static_cast<size_t>(out) * blocks_per_row);
    for (float& value : weights) value = dist(rng);
    for (int row = 0; row < out; ++row) {
      quantize_row_int4(weights.data() + static_cast<size_t>(row) * in,
                        blocks.data() + static_cast<size_t>(row) * blocks_per_row,
                        in);
    }

    for (int batch : {1, 2, 3, 4, 5}) {
      std::vector<float> inputs(static_cast<size_t>(batch) * in);
      for (float& value : inputs) value = dist(rng);
      std::vector<float> expected(static_cast<size_t>(batch) * out);
      std::vector<float> actual(expected.size());
      MatmulWorkspace workspace;
      workspace.ensure(batch, in);
      int4_matmul_scalar(blocks.data(), inputs.data(), expected.data(), in, out,
                         batch, workspace, 1);
      for (int threads : {1, 2, 4}) {
        int4_matmul_bn(blocks.data(), inputs.data(), actual.data(), in, out,
                       batch, workspace, threads);
        for (size_t i = 0; i < actual.size(); ++i) {
          if (!std::isfinite(actual[i]) || actual[i] != expected[i]) {
            std::cerr << "mismatch in=" << in << " batch=" << batch
                      << " threads=" << threads << " index=" << i
                      << " expected=" << expected[i] << " actual=" << actual[i]
                      << '\n';
            return 1;
          }
        }
      }
    }
  }
  std::cout << "batch prototype exact scalar parity OK\n";
}

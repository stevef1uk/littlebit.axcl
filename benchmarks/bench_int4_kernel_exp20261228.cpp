// Experiment 3: Microbenchmark comparing baseline `int4_matmul_reuse` vs
// optimized packed/vectorized NEON `int4_matmul_reuse` at batch = 1, 2, 4, 8
// across 7B and 14B TP-4 matrix shapes on Raspberry Pi 5 (Cortex-A76).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "common/quantization/quant_block.h"

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  int threads = 4;
  int reps = 7;
  std::string label = "kernel";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
    else if (a == "--label" && i + 1 < argc) label = argv[++i];
  }

  struct Shape {
    const char* name;
    int in_f;
    int out_f;
  };
  const Shape shapes[] = {
      {"7b_tp4_q_proj",    3584,   896},
      {"7b_tp4_o_proj",     896,  3584},
      {"7b_tp4_gate_up",   3584,  4736},
      {"7b_tp4_down",      4736,  3584},
      {"7b_tp4_lm_head",   3584, 38016},
      {"14b_tp4_q_proj",   5120,  1280},
      {"14b_tp4_o_proj",   1280,  5120},
      {"14b_tp4_gate_up",  5120,  3456},
      {"14b_tp4_down",     3456,  5120},
      {"14b_tp4_lm_head",  5120, 38016},
  };
  const int batches[] = {1, 2, 3, 4, 5, 8, 9};

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  littlebit::common::MatmulWorkspace ws;

  std::printf("label,shape,in_f,out_f,batch,weight_mib,med_ms,min_ms,max_ms,bw_gbps,ms_per_tok,checksum\n");
  for (const auto& s : shapes) {
    const int blocks = s.in_f / littlebit::common::kQuantBlockSize;
    const size_t nblocks = static_cast<size_t>(s.out_f) * blocks;
    std::vector<littlebit::common::Block> w(nblocks);
    for (size_t i = 0; i < nblocks; ++i) {
      w[i].scale = 0.01f * (1.0f + (i % 7));
      for (int j = 0; j < 16; ++j) {
        w[i].q[j] = static_cast<uint8_t>(((i * 13 + j * 7) & 0xFF));
      }
    }
    const double weight_mib = (nblocks * sizeof(littlebit::common::Block)) / (1024.0 * 1024.0);

    for (int batch : batches) {
      std::vector<float> x(static_cast<size_t>(batch) * s.in_f);
      for (float& v : x) v = dist(rng);
      std::vector<float> y(static_cast<size_t>(batch) * s.out_f, 0.0f);

      // Warmup
      littlebit::cpu::int4_matmul_reuse(w.data(), x.data(), y.data(), s.in_f, s.out_f, batch, ws, threads);

      std::vector<double> times;
      times.reserve(static_cast<size_t>(reps));
      for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        littlebit::cpu::int4_matmul_reuse(w.data(), x.data(), y.data(), s.in_f, s.out_f, batch, ws, threads);
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      std::sort(times.begin(), times.end());
      const double med = times[times.size() / 2];
      const double mn = times.front();
      const double mx = times.back();
      const double bw_gbps = (nblocks * sizeof(littlebit::common::Block)) / (med * 1e6);
      double cksum = 0.0;
      for (size_t i = 0; i < y.size(); i += std::max<size_t>(1, y.size() / 1024)) cksum += y[i];

      std::printf("%s,%s,%d,%d,%d,%.2f,%.3f,%.3f,%.3f,%.2f,%.3f,%.6f\n",
                  label.c_str(), s.name, s.in_f, s.out_f, batch, weight_mib,
                  med, mn, mx, bw_gbps, med / batch, cksum);
    }
  }
  return 0;
}

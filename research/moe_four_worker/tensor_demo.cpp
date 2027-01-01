#include "experiment.h"

#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<float> make_matrix(std::size_t count, int expert, int projection) {
  std::vector<float> result(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto value = static_cast<int>((i * 13 + expert * 7 + projection * 3) % 31) - 15;
    result[i] = static_cast<float>(value) * 0.0005f;
  }
  return result;
}

double seconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

} // namespace

int main() {
  try {
    moe_experiment::Input in;
    in.tokens = {0};
    in.hidden_size = 2048;
    in.intermediate_size = 768;
    in.top_k = 8;
    in.timeout_ms = 30000;
    in.owners.resize(128);
    in.logits.resize(128);
    in.activations.resize(in.hidden_size);
    for (std::size_t i = 0; i < in.owners.size(); ++i) {
      in.owners[i] = i % moe_experiment::kWorkers;
      in.logits[i] = static_cast<float>(i);
    }
    for (std::size_t i = 0; i < in.activations.size(); ++i)
      in.activations[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.01f;
    const auto size = static_cast<std::size_t>(in.hidden_size) * in.intermediate_size;
    for (int expert = 120; expert < 128; ++expert)
      in.weights.push_back({static_cast<std::uint32_t>(expert),
                            make_matrix(size, expert, 0), make_matrix(size, expert, 1),
                            make_matrix(size, expert, 2)});

    const auto ref_begin = Clock::now();
    const auto expected = moe_experiment::reference(in);
    const auto ref_end = Clock::now();
    moe_experiment::Metrics metrics;
    const auto run_begin = Clock::now();
    const auto actual = moe_experiment::run(in, {}, nullptr, &metrics);
    const auto run_end = Clock::now();
    if (expected != actual) {
      std::cerr << "tensor result differs from sequential reference\n";
      return 1;
    }
    std::cout << "synthetic 2048x768 top-8 MoE, one token\n"
              << "reference_seconds=" << seconds(ref_begin, ref_end) << '\n'
              << "four_worker_seconds=" << seconds(run_begin, run_end) << '\n'
              << "sent_bytes=" << metrics.sent_bytes << '\n'
              << "received_bytes=" << metrics.received_bytes << '\n'
              << "sent_frames=" << metrics.sent_frames << '\n'
              << "received_frames=" << metrics.received_frames << '\n'
              << "reference_match=exact\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "tensor demo failed: " << e.what() << '\n';
    return 1;
  }
}

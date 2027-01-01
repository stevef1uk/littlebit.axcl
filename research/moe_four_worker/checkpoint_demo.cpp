#include "experiment.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<float> read_bf16(const std::string& path, std::uint64_t offset,
                             std::size_t count) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(file), "cannot open checkpoint shard");
  const auto end = file.tellg();
  require(end >= 0 && offset <= static_cast<std::uint64_t>(end) &&
          count <= (static_cast<std::uint64_t>(end) - offset) / 2 &&
          offset <= static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()),
          "checkpoint tensor outside shard");
  file.seekg(static_cast<std::streamoff>(offset));
  std::vector<unsigned char> data(count * 2);
  require(static_cast<bool>(file.read(reinterpret_cast<char*>(data.data()), data.size())),
          "checkpoint tensor read failed");
  std::vector<float> result(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t bits = (static_cast<std::uint32_t>(data[2 * i]) |
                                static_cast<std::uint32_t>(data[2 * i + 1]) << 8) << 16;
    std::memcpy(&result[i], &bits, sizeof(bits));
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
    std::size_t experts = 0;
    std::size_t selected = 0;
    require(static_cast<bool>(std::cin >> in.hidden_size >> in.intermediate_size >>
                              experts >> in.top_k >> selected), "invalid manifest header");
    require(in.hidden_size == 2048 && in.intermediate_size == 768 &&
            experts == 128 && in.top_k == 8 && selected == 8, "unexpected model dimensions");
    in.tokens = {0};
    in.timeout_ms = 30000;
    in.activations.resize(in.hidden_size);
    in.logits.resize(experts);
    in.owners.resize(experts);
    for (auto& value : in.activations) require(static_cast<bool>(std::cin >> value), "invalid activation");
    for (auto& value : in.logits) require(static_cast<bool>(std::cin >> value), "invalid router logits");
    for (auto& owner : in.owners) require(static_cast<bool>(std::cin >> owner), "invalid owner");
    const auto count = static_cast<std::size_t>(in.hidden_size) * in.intermediate_size;
    for (std::size_t i = 0; i < selected; ++i) {
      moe_experiment::ExpertWeights weight;
      require(static_cast<bool>(std::cin >> weight.expert), "invalid expert id");
      for (auto* matrix : {&weight.gate, &weight.up, &weight.down}) {
        std::string path;
        std::uint64_t offset = 0;
        require(static_cast<bool>(std::cin >> std::quoted(path) >> offset),
                "invalid tensor location");
        *matrix = read_bf16(path, offset, count);
      }
      in.weights.push_back(std::move(weight));
    }
    const auto ref_begin = Clock::now();
    const auto expected = moe_experiment::reference(in);
    const auto ref_end = Clock::now();
    moe_experiment::Metrics metrics;
    const auto run_begin = Clock::now();
    const auto actual = moe_experiment::run(in, {}, nullptr, &metrics);
    const auto run_end = Clock::now();
    require(expected == actual, "worker output differs from sequential reference");
    std::cout << std::setprecision(9)
              << "reference_seconds " << seconds(ref_begin, ref_end) << '\n'
              << "four_worker_seconds " << seconds(run_begin, run_end) << '\n'
              << "sent_bytes " << metrics.sent_bytes << '\n'
              << "received_bytes " << metrics.received_bytes << '\n'
              << "output";
    for (float value : actual) std::cout << ' ' << value;
    std::cout << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "checkpoint experiment failed: " << e.what() << '\n';
    return 1;
  }
}

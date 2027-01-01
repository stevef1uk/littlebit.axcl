#include "experiment.h"

#include "common/distributed/moe_routing.h"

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

int main(int argc, char** argv) {
  try {
    std::size_t tokens = 1;
    bool details = false;
    bool test_exit_worker = false;
    std::string mode = "both";
    for (int i = 1; i < argc; ++i) {
      const std::string option = argv[i];
      if (option == "--details") {
        details = true;
      } else if (option == "--test-exit-worker") {
        test_exit_worker = true;
      } else if (option == "--tokens" && i + 1 < argc) {
        const std::string value = argv[++i];
        std::size_t end = 0;
        tokens = std::stoul(value, &end);
        require(end == value.size(), "invalid token count");
      } else if (option == "--mode" && i + 1 < argc) {
        mode = argv[++i];
        require(mode == "both" || mode == "reference" || mode == "worker",
                "invalid execution mode");
      } else {
        throw std::runtime_error("unknown checkpoint driver option");
      }
    }
    require(tokens > 0 && tokens <= moe_experiment::kMaxTokens, "invalid token count");
    require(!details || mode != "reference", "route details require workers");
    require(!test_exit_worker || mode != "reference", "worker fault requires workers");
    moe_experiment::Input in;
    std::size_t experts = 0;
    std::size_t selected = 0;
    require(static_cast<bool>(std::cin >> in.hidden_size >> in.intermediate_size >>
                              experts >> in.top_k >> selected), "invalid manifest header");
    require(in.hidden_size == 2048 && in.intermediate_size == 768 &&
            experts == 128 && in.top_k == 8 && selected >= 8 &&
            selected <= experts && selected <= tokens * in.top_k, "unexpected model dimensions");
    in.tokens.assign(tokens, 0);
    in.timeout_ms = 30000;
    in.activations.resize(tokens * in.hidden_size);
    in.logits.resize(tokens * experts);
    in.owners.resize(experts);
    for (auto& value : in.activations) require(static_cast<bool>(std::cin >> value), "invalid activation");
    for (auto& value : in.logits) require(static_cast<bool>(std::cin >> value), "invalid router logits");
    for (auto& owner : in.owners) require(static_cast<bool>(std::cin >> owner), "invalid owner");
    const auto count = static_cast<std::size_t>(in.hidden_size) * in.intermediate_size;
    const auto weight_load_begin = Clock::now();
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
    const auto weight_load_seconds = seconds(weight_load_begin, Clock::now());
    double reference_seconds = 0;
    double worker_seconds = 0;
    std::vector<float> expected;
    if (mode != "worker") {
      const auto begin = Clock::now();
      expected = moe_experiment::reference(in);
      reference_seconds = seconds(begin, Clock::now());
    }
    moe_experiment::Metrics metrics;
    std::vector<float> route_values;
    std::vector<float> actual;
    if (mode != "reference") {
      const auto begin = Clock::now();
      moe_experiment::FaultInjection fault;
      if (test_exit_worker) fault.kind = moe_experiment::Fault::Exit;
      actual = moe_experiment::run(in, fault, nullptr, &metrics,
                                    details ? &route_values : nullptr);
      worker_seconds = seconds(begin, Clock::now());
    }
    if (mode == "both")
      require(expected == actual, "worker output differs from sequential reference");
    const auto& output = mode == "reference" ? expected : actual;
    std::cout << std::setprecision(9)
              << "weight_load_seconds " << weight_load_seconds << '\n'
              << "reference_seconds " << reference_seconds << '\n'
              << "four_worker_seconds " << worker_seconds << '\n'
              << "sent_bytes " << metrics.sent_bytes << '\n'
              << "received_bytes " << metrics.received_bytes << '\n'
              << "encode_send_seconds " << metrics.encode_send_seconds << '\n'
              << "collect_seconds " << metrics.collect_seconds << '\n'
              << "plan_seconds " << metrics.plan_seconds << '\n'
              << "aggregation_seconds " << metrics.aggregation_seconds << '\n'
              << "shutdown_seconds " << metrics.shutdown_seconds << '\n'
              << "output";
    for (float value : output) std::cout << ' ' << value;
    std::cout << '\n';
    if (details) {
      const auto plan = littlebit::distributed::plan_moe_routes(
          in.logits, tokens, experts, in.top_k, in.owners, moe_experiment::kWorkers);
      require(route_values.size() == plan.routes.size() * in.hidden_size,
              "invalid returned expert values");
      for (std::size_t i = 0; i < plan.routes.size(); ++i) {
        std::cout << "route " << plan.routes[i].token << ' ' << plan.routes[i].expert;
        for (std::size_t col = 0; col < in.hidden_size; ++col)
          std::cout << ' ' << route_values[i * in.hidden_size + col];
        std::cout << '\n';
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "checkpoint experiment failed: " << e.what() << '\n';
    return 1;
  }
}

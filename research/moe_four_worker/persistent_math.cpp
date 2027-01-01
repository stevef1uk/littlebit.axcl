#include "experiment.h"
#include "common/distributed/moe_routing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace {
void copy_error(char* error, std::size_t size, const char* text) {
  if (!error || !size) return;
  const auto count = std::min(size - 1, std::strlen(text));
  std::memcpy(error, text, count);
  error[count] = '\0';
}
}

extern "C" {
struct PersistentRoute {
  std::uint32_t token;
  std::uint32_t expert;
  float weight;
};
static_assert(sizeof(PersistentRoute) == 12, "unexpected route ABI");

int persistent_plan(const float* logits, std::size_t tokens, std::size_t experts,
                    std::size_t logits_size, std::size_t top_k,
                    PersistentRoute* routes, std::size_t routes_size,
                    char* error, std::size_t error_size) {
  try {
    if (!logits || !routes || tokens == 0 || tokens > moe_experiment::kMaxTokens ||
        experts == 0 || experts > moe_experiment::kMaxExperts ||
        top_k == 0 || top_k > moe_experiment::kMaxTopK || top_k > experts ||
        logits_size != tokens * experts || routes_size != tokens * top_k)
      throw std::invalid_argument("invalid routing input");
    std::vector<float> values(logits, logits + tokens * experts);
    std::vector<std::size_t> owners(experts);
    for (std::size_t i = 0; i < experts; ++i) owners[i] = i % moe_experiment::kWorkers;
    const auto plan = littlebit::distributed::plan_moe_routes(
        values, tokens, experts, top_k, owners, moe_experiment::kWorkers);
    for (std::size_t i = 0; i < plan.routes.size(); ++i)
      routes[i] = {static_cast<std::uint32_t>(plan.routes[i].token),
                   static_cast<std::uint32_t>(plan.routes[i].expert), plan.routes[i].weight};
    return 0;
  } catch (const std::exception& e) {
    copy_error(error, error_size, e.what());
    return -1;
  }
}

int persistent_expert(const float* gate, const float* up, const float* down,
                      const float* activation, std::size_t hidden, std::size_t intermediate,
                      std::size_t matrix_size, std::size_t activation_size,
                      float* output, std::size_t output_size, char* error,
                      std::size_t error_size) {
  try {
    if (hidden == 0 || hidden > moe_experiment::kMaxHidden || intermediate == 0 ||
        intermediate > moe_experiment::kMaxIntermediate ||
        matrix_size != hidden * intermediate || activation_size != hidden ||
        output_size != hidden)
      throw std::invalid_argument("invalid expert buffer sizes");
    moe_experiment::expert_compute(gate, up, down, activation, hidden, intermediate, output);
    return 0;
  } catch (const std::exception& e) {
    copy_error(error, error_size, e.what());
    return -1;
  }
}
}

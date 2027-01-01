#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/distributed/moe_routing.h"

using littlebit::distributed::plan_moe_routes;

int main() {
  const std::vector<float> logits = {1, 3, 3, -1, 4, 0, 1, 5};
  const std::vector<std::size_t> owners = {1, 0, 1, 0};
  const auto plan = plan_moe_routes(logits, 2, 4, 2, owners, 2);
  assert((plan.expert_offsets == std::vector<std::size_t>{0, 1, 2, 3, 4}));
  assert((plan.rank_offsets == std::vector<std::size_t>{0, 2, 4}));
  assert(plan.routes[0].token == 1 && plan.routes[0].expert == 0);
  assert(plan.routes[1].token == 0 && plan.routes[1].expert == 1);
  assert(plan.routes[2].token == 0 && plan.routes[2].expert == 2);
  assert(plan.routes[3].token == 1 && plan.routes[3].expert == 3);
  assert(std::abs(plan.routes[1].weight - 0.5f) < 1e-6f);
  assert(std::abs(plan.routes[2].weight - 0.5f) < 1e-6f);
  assert(std::abs(plan.routes[0].weight + plan.routes[3].weight - 1.0f) < 1e-6f);
  assert(plan.routes[3].weight > plan.routes[0].weight);
  std::vector<bool> seen(plan.routes.size(), false);
  for (std::size_t rank = 0; rank < 2; ++rank) {
    for (std::size_t i = plan.rank_offsets[rank]; i < plan.rank_offsets[rank + 1]; ++i) {
      const auto index = plan.rank_route_indices[i];
      assert(index < plan.routes.size() && !seen[index]);
      seen[index] = true;
      assert(owners[plan.routes[index].expert] == rank);
    }
  }
  for (bool value : seen) assert(value);

  const auto empty = plan_moe_routes({}, 0, 4, 2, owners, 2);
  assert(empty.routes.empty() && empty.expert_offsets.back() == 0);

  const float max = std::numeric_limits<float>::max();
  const auto extreme = plan_moe_routes({max, -max}, 1, 2, 2, {0, 1}, 2);
  assert(extreme.routes[0].weight == 1.0f);
  assert(extreme.routes[1].weight == 0.0f);

  std::vector<float> large(128);
  for (std::size_t i = 0; i < large.size(); ++i) large[i] = static_cast<float>(i);
  const auto routed = plan_moe_routes(large, 1, 128, 8,
                                      std::vector<std::size_t>(128, 0), 1);
  assert(routed.routes.size() == 8);
  float sum = 0;
  for (const auto& route : routed.routes) {
    assert(route.expert >= 120);
    sum += route.weight;
  }
  assert(std::abs(sum - 1.0f) < 1e-6f);

  bool rejected = false;
  try {
    plan_moe_routes(logits, 2, 4, 5, owners, 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    plan_moe_routes({std::numeric_limits<float>::quiet_NaN()}, 1, 1, 1, {0}, 1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    plan_moe_routes(logits, 2, 4, 2, {0, 1, 2, 0}, 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}

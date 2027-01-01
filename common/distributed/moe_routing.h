#pragma once

#include <cstddef>
#include <vector>

namespace littlebit::distributed {

struct ExpertRoute {
  std::size_t token;
  std::size_t expert;
  float weight;
};

struct MoeRoutePlan {
  // Routes are grouped by expert. Rank indices refer into routes.
  std::vector<ExpertRoute> routes;
  std::vector<std::size_t> expert_offsets;
  std::vector<std::size_t> rank_offsets;
  std::vector<std::size_t> rank_route_indices;
};

// Row-major router logits and explicit expert ownership; no data is sent.
MoeRoutePlan plan_moe_routes(const std::vector<float>& logits,
                             std::size_t tokens, std::size_t experts,
                             std::size_t top_k,
                             const std::vector<std::size_t>& expert_owner,
                             std::size_t ranks);

} // namespace littlebit::distributed

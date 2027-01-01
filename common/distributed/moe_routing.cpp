#include "common/distributed/moe_routing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace littlebit::distributed {

MoeRoutePlan plan_moe_routes(const std::vector<float>& logits,
                             std::size_t tokens, std::size_t experts,
                             std::size_t top_k,
                             const std::vector<std::size_t>& expert_owner,
                             std::size_t ranks) {
  if (experts == 0 || top_k == 0 || top_k > experts || ranks == 0 ||
      experts == std::numeric_limits<std::size_t>::max() ||
      ranks == std::numeric_limits<std::size_t>::max() ||
      expert_owner.size() != experts ||
      tokens > std::numeric_limits<std::size_t>::max() / experts ||
      logits.size() != tokens * experts ||
      tokens > std::numeric_limits<std::size_t>::max() / top_k) {
    throw std::invalid_argument("invalid MoE routing dimensions");
  }
  for (std::size_t owner : expert_owner) {
    if (owner >= ranks) throw std::invalid_argument("invalid expert owner");
  }
  for (float value : logits) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("non-finite router logit");
    }
  }

  MoeRoutePlan plan;
  plan.expert_offsets.assign(experts + 1, 0);
  plan.rank_offsets.assign(ranks + 1, 0);
  std::vector<ExpertRoute> selected;
  selected.reserve(tokens * top_k);
  std::vector<std::size_t> indices(experts);
  for (std::size_t token = 0; token < tokens; ++token) {
    const float* row = logits.data() + token * experts;
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                      [row](std::size_t a, std::size_t b) {
                        return row[a] == row[b] ? a < b : row[a] > row[b];
                      });
    const float max_logit = row[indices[0]];
    double sum = 0.0;
    for (std::size_t i = 0; i < top_k; ++i) {
      sum += std::exp(static_cast<double>(row[indices[i]]) - max_logit);
    }
    for (std::size_t i = 0; i < top_k; ++i) {
      const std::size_t expert = indices[i];
      const float weight = static_cast<float>(
          std::exp(static_cast<double>(row[expert]) - max_logit) / sum);
      selected.push_back({token, expert, weight});
      ++plan.expert_offsets[expert + 1];
      ++plan.rank_offsets[expert_owner[expert] + 1];
    }
  }
  std::partial_sum(plan.expert_offsets.begin(), plan.expert_offsets.end(),
                   plan.expert_offsets.begin());
  std::partial_sum(plan.rank_offsets.begin(), plan.rank_offsets.end(),
                   plan.rank_offsets.begin());
  plan.routes.resize(selected.size());
  std::vector<std::size_t> expert_cursor = plan.expert_offsets;
  for (const ExpertRoute& route : selected) {
    plan.routes[expert_cursor[route.expert]++] = route;
  }
  plan.rank_route_indices.resize(selected.size());
  std::vector<std::size_t> rank_cursor = plan.rank_offsets;
  for (std::size_t i = 0; i < plan.routes.size(); ++i) {
    const auto rank = expert_owner[plan.routes[i].expert];
    plan.rank_route_indices[rank_cursor[rank]++] = i;
  }
  return plan;
}

} // namespace littlebit::distributed

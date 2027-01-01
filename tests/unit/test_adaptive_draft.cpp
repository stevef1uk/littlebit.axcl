#include <cassert>
#include <stdexcept>

#include "common/distributed/adaptive_draft.h"

using littlebit::distributed::AdaptiveDraft;

int main() {
  AdaptiveDraft policy;
  assert(policy.depth() == 2);
  policy.observe(2, 2, true);
  assert(policy.depth() == 2);
  policy.observe(1, 1, false);
  assert(policy.depth() == 2);
  policy.observe(2, 2, true);
  assert(policy.depth() == 3);
  policy.observe(3, 0, true);
  assert(policy.depth() == 1);
  policy.observe(1, 0, true);
  assert(policy.depth() == 1);
  policy.observe(1, 1, true);
  policy.observe(1, 1, true);
  policy.observe(2, 2, true);
  policy.observe(2, 2, true);
  policy.observe(3, 3, true);
  policy.observe(3, 3, true);
  assert(policy.depth() == 4);
  policy.observe(4, 4, true);
  policy.observe(4, 4, true);
  assert(policy.depth() == 4);

  bool rejected = false;
  try {
    policy.observe(3, 4, true);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  rejected = false;
  try {
    AdaptiveDraft invalid(0, 4);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}

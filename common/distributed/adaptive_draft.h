#pragma once

#include <algorithm>
#include <stdexcept>

namespace littlebit::distributed {

// Per-request policy; verification and KV commit remain the caller's job.
class AdaptiveDraft {
 public:
  AdaptiveDraft(int initial = 2, int maximum = 4)
      : depth_(initial), maximum_(maximum) {
    if (initial < 1 || maximum < initial) {
      throw std::invalid_argument("invalid adaptive draft bounds");
    }
  }

  int depth() const { return depth_; }

  void observe(int proposed, int accepted, bool complete_round) {
    if (proposed < 0 || accepted < 0 || accepted > proposed ||
        proposed > depth_) {
      throw std::invalid_argument("invalid speculative round");
    }
    if (!complete_round || proposed != depth_) return;
    if (accepted == proposed) {
      if (++full_rounds_ >= 2) {
        depth_ = std::min(depth_ + 1, maximum_);
        full_rounds_ = 0;
      }
    } else {
      depth_ = std::max(1, std::min(depth_ - 1, accepted + 1));
      full_rounds_ = 0;
    }
  }

 private:
  int depth_;
  int maximum_;
  int full_rounds_ = 0;
};

} // namespace littlebit::distributed

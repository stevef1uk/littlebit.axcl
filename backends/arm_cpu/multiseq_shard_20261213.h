#pragma once

#include <memory>
#include <string>
#include <vector>

#include "common/quantization/quant_block.h"
#include "layer_weights.h"
#include "model.h"
#include "multiseq_step_20261213.h"
#include "ops.h"
#include "shard.h"
#include "transformer.h"

namespace littlebit::cpu {

struct MultiSeqShardOptions {
  ShardOptions base;
  int max_slots = 4;
};

// Multi-sequence transformer shard with per-slot KV caches and batched
// weight-reusing execution. Preserves CpuShard untouched for the existing
// single-sequence baseline.
class MultiSeqCpuShard {
 public:
  MultiSeqCpuShard(const ModelConfig& config, const std::string& model_dir,
                   const MultiSeqShardOptions& options);

  MultiSeqCpuShard(const MultiSeqCpuShard&) = delete;
  MultiSeqCpuShard& operator=(const MultiSeqCpuShard&) = delete;

  const ModelConfig& config() const { return cfg_; }
  const ShardOptions& options() const { return opts_.base; }
  int max_slots() const { return opts_.max_slots; }
  int active_slots() const;
  bool slot_active(int slot) const;
  int slot_position(int slot) const;

  // Slot lifecycle management.
  // allocate_slot() returns a free slot index [0, max_slots), or -1 if full.
  int allocate_slot();
  void free_slot(int slot);
  void reset_slot(int slot);
  void rollback_slot(int slot, int new_pos);
  void reset_all();

  // Embeds `token_ids` and runs all owned layers in one batched pass across
  // arbitrary active slots (`refs`). Within each slot, `refs` must advance
  // contiguously from `slot_position(slot)`.
  std::vector<float> forward_tokens_batch(
      const std::vector<int>& token_ids,
      const std::vector<SeqTokenRef>& refs);

  // Runs all owned layers over existing hidden states [refs.size(), hidden].
  std::vector<float> forward_hidden_batch(
      const float* hidden, const std::vector<SeqTokenRef>& refs);

  // Final RMSNorm + batched INT4 LM head for `count` hidden rows.
  std::vector<float> head_logits_batch(const float* hidden, int count);
  std::vector<int> head_tokens_batch(const float* hidden, int count);

 private:
  void validate_slot(int slot) const;
  void validate_and_advance_refs(const std::vector<SeqTokenRef>& refs,
                                 std::vector<int>& next_pos) const;
  void embed_token(int token, float* out) const;
  void run_layers(float* hidden, const std::vector<SeqTokenRef>& refs);

  ModelConfig cfg_;
  MultiSeqShardOptions opts_;
  int threads_ = 1;

  MappedFile embed_;
  MappedFile lm_head_;
  std::vector<float> final_norm_;
  std::vector<float> inv_freq_;
  std::vector<std::unique_ptr<LayerWeightsFile>> layers_;

  // Indexed as layer_caches_[layer_idx][slot].
  std::vector<std::vector<KVCache>> layer_caches_;
  std::vector<int> slot_pos_;
  std::vector<bool> slot_active_;

  common::MatmulWorkspace ws_;
  LayerBuffers bufs_;
  std::vector<float> probs_pool_;
};

}  // namespace littlebit::cpu

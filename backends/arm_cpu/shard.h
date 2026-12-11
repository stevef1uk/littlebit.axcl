#pragma once

#include <memory>
#include <string>
#include <vector>

#include "common/quantization/quant_block.h"
#include "layer_weights.h"
#include "matmul.h"
#include "model.h"
#include "ops.h"
#include "transformer.h"

namespace littlebit::cpu {

struct ShardOptions {
  int layer_begin = 0;
  int layer_end = 0;
  bool owns_embed = false;
  bool owns_head = false;
  int threads = 1;
};

// Executes a contiguous transformer-layer range and keeps only its own KV
// cache. Optionally embeds tokens (first stage) and applies the final norm +
// LM head (last stage).
class CpuShard {
 public:
  CpuShard(const ModelConfig& config, const std::string& model_dir,
           const ShardOptions& options);

  CpuShard(const CpuShard&) = delete;
  CpuShard& operator=(const CpuShard&) = delete;

  const ModelConfig& config() const { return cfg_; }
  const ShardOptions& options() const { return opts_; }
  int position() const { return pos_; }

  void reset();
  void rollback(int new_pos);

  // Embeds `ids` and runs the owned layers. `pos_start` must equal position().
  // Returns hidden states [ids.size(), hidden].
  std::vector<float> forward_tokens(const std::vector<int>& ids, int pos_start);

  // Runs the owned layers over existing hidden states [n, hidden].
  // `pos_start` must equal position(). Returns the updated hidden states.
  std::vector<float> forward_hidden(const float* hidden, int n, int pos_start);

  // Final norm + LM head for one hidden row. Returns logits [vocab].
  const std::vector<float>& head_logits(const float* hidden);
  std::vector<int> head_tokens(const float* hidden, int count);

 private:
  void run_layers(float* hidden, int batch, int p0);
  void embed_token(int token, float* out) const;

  ModelConfig cfg_;
  ShardOptions opts_;
  int threads_ = 1;
  int pos_ = 0;

  MappedFile embed_;
  MappedFile lm_head_;
  std::vector<float> final_norm_;
  std::vector<float> inv_freq_;
  std::vector<std::unique_ptr<LayerWeightsFile>> layers_;
  std::vector<KVCache> caches_;

  MatmulWorkspace ws_;
  LayerBuffers bufs_;
  std::vector<float> probs_;
  std::vector<float> logits_;
};

} // namespace littlebit::cpu

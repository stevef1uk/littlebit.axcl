#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "model.h"
#include "transformer.h"

namespace littlebit::cpu {

// Bytes occupied by an INT4 projection with [out_features, in_features] shape.
std::size_t quantized_weight_bytes(int out_features, int in_features);

// Owns the mmapped INT4 blocks and f32 vectors for one transformer layer.
class LayerWeightsFile {
 public:
  LayerWeightsFile(const ModelConfig& config, const std::string& dir);

  const LayerWeights& weights() const { return weights_; }

 private:
  MappedFile q_proj_;
  MappedFile k_proj_;
  MappedFile v_proj_;
  MappedFile o_proj_;
  MappedFile gate_proj_;
  MappedFile up_proj_;
  MappedFile down_proj_;
  std::vector<float> input_norm_;
  std::vector<float> post_norm_;
  std::vector<float> q_bias_;
  std::vector<float> k_bias_;
  std::vector<float> v_bias_;
  LayerWeights weights_;
};

} // namespace littlebit::cpu

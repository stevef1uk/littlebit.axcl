#include "layer_weights.h"

#include <stdexcept>

#include "common/quantization/quant_block.h"

namespace littlebit::cpu {

std::size_t quantized_weight_bytes(int out_features, int in_features) {
  if (in_features % common::kQuantBlockSize != 0) {
    throw std::invalid_argument("in_features must be a multiple of 32");
  }
  return static_cast<std::size_t>(out_features) *
         static_cast<std::size_t>(in_features / common::kQuantBlockSize) *
         sizeof(common::Block);
}

LayerWeightsFile::LayerWeightsFile(const ModelConfig& c, const std::string& dir)
    : q_proj_(dir + "/q_proj.bin", quantized_weight_bytes(c.q_dim(), c.hidden)),
      k_proj_(dir + "/k_proj.bin", quantized_weight_bytes(c.kv_dim(), c.hidden)),
      v_proj_(dir + "/v_proj.bin", quantized_weight_bytes(c.kv_dim(), c.hidden)),
      o_proj_(dir + "/o_proj.bin", quantized_weight_bytes(c.hidden, c.hidden)),
      gate_proj_(dir + "/gate_proj.bin",
                 quantized_weight_bytes(c.inter, c.hidden)),
      up_proj_(dir + "/up_proj.bin", quantized_weight_bytes(c.inter, c.hidden)),
      down_proj_(dir + "/down_proj.bin",
                 quantized_weight_bytes(c.hidden, c.inter)),
      input_norm_(
          load_f32_vector(dir + "/input_layernorm_weight.bin", c.hidden)),
      post_norm_(
          load_f32_vector(dir + "/post_attention_layernorm_weight.bin", c.hidden)),
      q_bias_(load_f32_vector(dir + "/self_attn_q_proj_bias.bin", c.q_dim())),
      k_bias_(load_f32_vector(dir + "/self_attn_k_proj_bias.bin", c.kv_dim())),
      v_bias_(load_f32_vector(dir + "/self_attn_v_proj_bias.bin", c.kv_dim())) {
  weights_.q_proj = q_proj_.as<common::Block>();
  weights_.k_proj = k_proj_.as<common::Block>();
  weights_.v_proj = v_proj_.as<common::Block>();
  weights_.o_proj = o_proj_.as<common::Block>();
  weights_.gate_proj = gate_proj_.as<common::Block>();
  weights_.up_proj = up_proj_.as<common::Block>();
  weights_.down_proj = down_proj_.as<common::Block>();
  weights_.input_norm = input_norm_.data();
  weights_.post_norm = post_norm_.data();
  weights_.q_bias = q_bias_.data();
  weights_.k_bias = k_bias_.data();
  weights_.v_bias = v_bias_.data();
}

} // namespace littlebit::cpu

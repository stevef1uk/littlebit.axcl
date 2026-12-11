#include "shard.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace littlebit::cpu {

namespace {
constexpr int kPrefillChunk = 4;

inline float bf16_to_f32(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
} // namespace

CpuShard::CpuShard(const ModelConfig& config, const std::string& model_dir,
                   const ShardOptions& options)
    : cfg_(config), opts_(options), threads_(std::max(1, options.threads)) {
  if (cfg_.hidden % common::kQuantBlockSize != 0 ||
      cfg_.inter % common::kQuantBlockSize != 0) {
    throw std::invalid_argument("hidden and inter must be multiples of 32");
  }
  if (cfg_.q_dim() != cfg_.hidden) {
    throw std::invalid_argument("q_proj output must equal hidden size");
  }
  if (cfg_.layers <= 0 || cfg_.max_pos <= 0) {
    throw std::invalid_argument("invalid layer/max_pos config");
  }
  if (opts_.layer_begin < 0 || opts_.layer_end <= opts_.layer_begin ||
      opts_.layer_end > cfg_.layers) {
    throw std::invalid_argument("invalid shard layer range");
  }
  if (opts_.owns_embed && opts_.layer_begin != 0) {
    throw std::invalid_argument("embedding owner must start at layer 0");
  }
  if (opts_.owns_head && opts_.layer_end != cfg_.layers) {
    throw std::invalid_argument("head owner must end at the last layer");
  }

  if (opts_.owns_embed) {
    embed_ = MappedFile(model_dir + "/embed_tokens_bf16.bin",
                        static_cast<size_t>(cfg_.vocab) * cfg_.hidden * 2);
  }
  if (opts_.owns_head) {
    lm_head_ = MappedFile(model_dir + "/lm_head_int4.bin",
                          quantized_weight_bytes(cfg_.vocab, cfg_.hidden));
    final_norm_ = load_f32_vector(model_dir + "/norm_fp32.bin", cfg_.hidden);
  }

  const int owned = opts_.layer_end - opts_.layer_begin;
  layers_.reserve(static_cast<size_t>(owned));
  caches_.reserve(static_cast<size_t>(owned));
  for (int l = opts_.layer_begin; l < opts_.layer_end; ++l) {
    layers_.push_back(std::make_unique<LayerWeightsFile>(
        cfg_, model_dir + "/layer_" + std::to_string(l)));
    caches_.emplace_back(cfg_.kv_heads, cfg_.max_pos, cfg_.head_dim);
  }

  inv_freq_ = build_inv_freq(cfg_.rope_theta, cfg_.head_dim);
  ws_.ensure(kPrefillChunk, std::max(cfg_.inter, cfg_.hidden));
  bufs_.ensure(cfg_.layer_dims(), kPrefillChunk);
  probs_.assign(static_cast<size_t>(cfg_.max_pos), 0.0f);
  if (opts_.owns_head) {
    logits_.assign(static_cast<size_t>(cfg_.vocab), 0.0f);
  }
}

void CpuShard::reset() {
  pos_ = 0;
  for (auto& c : caches_) c.reset();
}

void CpuShard::rollback(int new_pos) {
  if (new_pos < 0 || new_pos > pos_) {
    throw std::invalid_argument("invalid rollback position");
  }
  pos_ = new_pos;
}

void CpuShard::embed_token(int token, float* out) const {
  if (!opts_.owns_embed) throw std::logic_error("shard does not own embeddings");
  if (token < 0 || token >= cfg_.vocab) {
    throw std::out_of_range("token id out of range");
  }
  const uint16_t* row =
      embed_.as<uint16_t>() + static_cast<size_t>(token) * cfg_.hidden;
  for (int i = 0; i < cfg_.hidden; ++i) out[i] = bf16_to_f32(row[i]);
}

void CpuShard::run_layers(float* hidden, int batch, int p0) {
  const LayerDims dims = cfg_.layer_dims();
  for (size_t i = 0; i < layers_.size(); ++i) {
    transformer_step_batch(dims, layers_[i]->weights(), caches_[i], hidden, p0,
                           batch, inv_freq_.data(), ws_, bufs_, probs_.data(),
                           threads_, cfg_.rms_eps);
  }
}

std::vector<float> CpuShard::forward_tokens(const std::vector<int>& ids,
                                            int pos_start) {
  if (!opts_.owns_embed) throw std::logic_error("shard does not own embeddings");
  if (ids.empty()) throw std::invalid_argument("empty token batch");
  if (pos_start != pos_) throw std::runtime_error("shard position mismatch");
  const int n = static_cast<int>(ids.size());
  if (pos_ + n > cfg_.max_pos) throw std::runtime_error("max_pos exceeded");

  const int H = cfg_.hidden;
  std::vector<float> out(static_cast<size_t>(n) * H);
  int i = 0;
  while (i + kPrefillChunk <= n) {
    for (int t = 0; t < kPrefillChunk; ++t) {
      embed_token(ids[static_cast<size_t>(i + t)],
                  out.data() + static_cast<size_t>(i + t) * H);
    }
    run_layers(out.data() + static_cast<size_t>(i) * H, kPrefillChunk, pos_);
    pos_ += kPrefillChunk;
    i += kPrefillChunk;
  }
  if (i < n) {
    const int remainder = n - i;
    for (int t = 0; t < remainder; ++t) {
      embed_token(ids[static_cast<size_t>(i + t)],
                  out.data() + static_cast<size_t>(i + t) * H);
    }
    run_layers(out.data() + static_cast<size_t>(i) * H, remainder, pos_);
    pos_ += remainder;
  }
  return out;
}

std::vector<float> CpuShard::forward_hidden(const float* hidden, int n,
                                            int pos_start) {
  if (hidden == nullptr) throw std::invalid_argument("null hidden input");
  if (n <= 0) throw std::invalid_argument("empty hidden batch");
  if (pos_start != pos_) throw std::runtime_error("shard position mismatch");
  if (pos_ + n > cfg_.max_pos) throw std::runtime_error("max_pos exceeded");

  const int H = cfg_.hidden;
  std::vector<float> out(hidden, hidden + static_cast<size_t>(n) * H);
  int i = 0;
  while (i + kPrefillChunk <= n) {
    run_layers(out.data() + static_cast<size_t>(i) * H, kPrefillChunk, pos_);
    pos_ += kPrefillChunk;
    i += kPrefillChunk;
  }
  if (i < n) {
    const int remainder = n - i;
    run_layers(out.data() + static_cast<size_t>(i) * H, remainder, pos_);
    pos_ += remainder;
  }
  return out;
}

const std::vector<float>& CpuShard::head_logits(const float* hidden) {
  if (!opts_.owns_head) throw std::logic_error("shard does not own the head");
  if (hidden == nullptr) throw std::invalid_argument("null hidden input");
  rms_norm(hidden, final_norm_.data(), bufs_.normed.data(), cfg_.hidden,
           cfg_.rms_eps);
  int4_matmul_bn(lm_head_.as<common::Block>(), bufs_.normed.data(),
                 logits_.data(), cfg_.hidden, cfg_.vocab, 1, ws_, threads_);
  return logits_;
}

std::vector<int> CpuShard::head_tokens(const float* hidden, int count) {
  if (!opts_.owns_head) throw std::logic_error("shard does not own the head");
  if (hidden == nullptr) throw std::invalid_argument("null hidden input");
  if (count <= 0 || count > kPrefillChunk) {
    throw std::invalid_argument("invalid hidden batch size");
  }

  const int H = cfg_.hidden;
  bufs_.ensure(cfg_.layer_dims(), count);
  for (int i = 0; i < count; ++i) {
    rms_norm(hidden + static_cast<size_t>(i) * H, final_norm_.data(),
             bufs_.normed.data() + static_cast<size_t>(i) * H, H,
             cfg_.rms_eps);
  }

  std::vector<float> logits(static_cast<size_t>(count) * cfg_.vocab);
  int4_matmul_bn(lm_head_.as<common::Block>(), bufs_.normed.data(),
                 logits.data(), H, cfg_.vocab, count, ws_, threads_);

  std::vector<int> tokens(static_cast<size_t>(count), 0);
  for (int row = 0; row < count; ++row) {
    const float* row_logits =
        logits.data() + static_cast<size_t>(row) * cfg_.vocab;
    float best = -INFINITY;
    for (int id = 0; id < cfg_.vocab; ++id) {
      const float value = row_logits[id];
      if (!std::isfinite(value)) {
        throw std::runtime_error("non-finite logit");
      }
      if (value > best) {
        best = value;
        tokens[static_cast<size_t>(row)] = id;
      }
    }
  }
  return tokens;
}

} // namespace littlebit::cpu

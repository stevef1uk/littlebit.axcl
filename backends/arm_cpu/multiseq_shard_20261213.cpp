#include "multiseq_shard_20261213.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace littlebit::cpu {

namespace {

inline float bf16_to_f32(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

}  // namespace

MultiSeqCpuShard::MultiSeqCpuShard(const ModelConfig& config,
                                   const std::string& model_dir,
                                   const MultiSeqShardOptions& options)
    : cfg_(config),
      opts_(options),
      threads_(std::max(1, options.base.threads)) {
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
  if (opts_.max_slots <= 0) {
    throw std::invalid_argument("max_slots must be positive");
  }
  const ShardOptions& so = opts_.base;
  if (so.layer_begin < 0 || so.layer_end <= so.layer_begin ||
      so.layer_end > cfg_.layers) {
    throw std::invalid_argument("invalid shard layer range");
  }
  if (so.owns_embed && so.layer_begin != 0) {
    throw std::invalid_argument("embedding owner must start at layer 0");
  }
  if (so.owns_head && so.layer_end != cfg_.layers) {
    throw std::invalid_argument("head owner must end at the last layer");
  }

  if (so.owns_embed) {
    embed_ = MappedFile(model_dir + "/embed_tokens_bf16.bin",
                        static_cast<size_t>(cfg_.vocab) * cfg_.hidden * 2);
  }
  if (so.owns_head) {
    lm_head_ = MappedFile(model_dir + "/lm_head_int4.bin",
                          quantized_weight_bytes(cfg_.vocab, cfg_.hidden));
    final_norm_ = load_f32_vector(model_dir + "/norm_fp32.bin", cfg_.hidden);
  }

  const int owned = so.layer_end - so.layer_begin;
  layers_.reserve(static_cast<size_t>(owned));
  layer_caches_.resize(static_cast<size_t>(owned));
  for (int idx = 0; idx < owned; ++idx) {
    const int l = so.layer_begin + idx;
    layers_.push_back(std::make_unique<LayerWeightsFile>(
        cfg_, model_dir + "/layer_" + std::to_string(l)));
    layer_caches_[static_cast<size_t>(idx)].reserve(
        static_cast<size_t>(opts_.max_slots));
    for (int s = 0; s < opts_.max_slots; ++s) {
      layer_caches_[static_cast<size_t>(idx)].emplace_back(
          cfg_.kv_heads, cfg_.max_pos, cfg_.head_dim);
    }
  }

  slot_pos_.assign(static_cast<size_t>(opts_.max_slots), 0);
  slot_active_.assign(static_cast<size_t>(opts_.max_slots), false);

  inv_freq_ = build_inv_freq(cfg_.rope_theta, cfg_.head_dim);
  ws_.ensure(opts_.max_slots, std::max(cfg_.inter, cfg_.hidden));
  bufs_.ensure(cfg_.layer_dims(), opts_.max_slots);
  probs_pool_.assign(
      static_cast<size_t>(threads_) * static_cast<size_t>(cfg_.max_pos), 0.0f);
}

void MultiSeqCpuShard::validate_slot(int slot) const {
  if (slot < 0 || slot >= opts_.max_slots) {
    throw std::out_of_range("slot index out of range");
  }
}

int MultiSeqCpuShard::active_slots() const {
  int n = 0;
  for (bool a : slot_active_) {
    if (a) ++n;
  }
  return n;
}

bool MultiSeqCpuShard::slot_active(int slot) const {
  validate_slot(slot);
  return slot_active_[static_cast<size_t>(slot)];
}

int MultiSeqCpuShard::slot_position(int slot) const {
  validate_slot(slot);
  return slot_pos_[static_cast<size_t>(slot)];
}

int MultiSeqCpuShard::allocate_slot() {
  for (int s = 0; s < opts_.max_slots; ++s) {
    if (!slot_active_[static_cast<size_t>(s)]) {
      slot_active_[static_cast<size_t>(s)] = true;
      slot_pos_[static_cast<size_t>(s)] = 0;
      for (auto& per_layer : layer_caches_) {
        per_layer[static_cast<size_t>(s)].reset();
      }
      return s;
    }
  }
  return -1;
}

void MultiSeqCpuShard::free_slot(int slot) {
  validate_slot(slot);
  slot_active_[static_cast<size_t>(slot)] = false;
  slot_pos_[static_cast<size_t>(slot)] = 0;
  for (auto& per_layer : layer_caches_) {
    per_layer[static_cast<size_t>(slot)].reset();
  }
}

void MultiSeqCpuShard::reset_slot(int slot) {
  validate_slot(slot);
  slot_pos_[static_cast<size_t>(slot)] = 0;
  for (auto& per_layer : layer_caches_) {
    per_layer[static_cast<size_t>(slot)].reset();
  }
}

void MultiSeqCpuShard::rollback_slot(int slot, int new_pos) {
  validate_slot(slot);
  if (!slot_active_[static_cast<size_t>(slot)]) {
    throw std::logic_error("cannot rollback inactive slot");
  }
  if (new_pos < 0 || new_pos > slot_pos_[static_cast<size_t>(slot)]) {
    throw std::invalid_argument("invalid rollback position");
  }
  slot_pos_[static_cast<size_t>(slot)] = new_pos;
}

void MultiSeqCpuShard::reset_all() {
  for (int s = 0; s < opts_.max_slots; ++s) {
    slot_active_[static_cast<size_t>(s)] = false;
    slot_pos_[static_cast<size_t>(s)] = 0;
  }
  for (auto& per_layer : layer_caches_) {
    for (auto& cache : per_layer) cache.reset();
  }
}

void MultiSeqCpuShard::validate_and_advance_refs(
    const std::vector<SeqTokenRef>& refs, std::vector<int>& next_pos) const {
  if (refs.empty()) {
    throw std::invalid_argument("empty multi-sequence batch");
  }
  next_pos = slot_pos_;
  for (const SeqTokenRef& r : refs) {
    validate_slot(r.slot);
    if (!slot_active_[static_cast<size_t>(r.slot)]) {
      throw std::logic_error("batch references inactive slot");
    }
    if (r.pos != next_pos[static_cast<size_t>(r.slot)]) {
      throw std::runtime_error("slot position mismatch in multi-sequence batch");
    }
    if (r.pos >= cfg_.max_pos) {
      throw std::runtime_error("max_pos exceeded for slot");
    }
    next_pos[static_cast<size_t>(r.slot)] += 1;
  }
}

void MultiSeqCpuShard::embed_token(int token, float* out) const {
  if (!opts_.base.owns_embed) {
    throw std::logic_error("shard does not own embeddings");
  }
  if (token < 0 || token >= cfg_.vocab) {
    throw std::out_of_range("token id out of range");
  }
  const uint16_t* row =
      embed_.as<uint16_t>() + static_cast<size_t>(token) * cfg_.hidden;
  for (int i = 0; i < cfg_.hidden; ++i) out[i] = bf16_to_f32(row[i]);
}

void MultiSeqCpuShard::run_layers(float* hidden,
                                  const std::vector<SeqTokenRef>& refs) {
  const LayerDims dims = cfg_.layer_dims();
  const int batch = static_cast<int>(refs.size());
  for (size_t i = 0; i < layers_.size(); ++i) {
    transformer_step_multiseq(dims, layers_[i]->weights(), layer_caches_[i],
                              refs.data(), batch, hidden, inv_freq_.data(),
                              ws_, bufs_, probs_pool_, threads_, cfg_.rms_eps);
  }
}

std::vector<float> MultiSeqCpuShard::forward_tokens_batch(
    const std::vector<int>& token_ids, const std::vector<SeqTokenRef>& refs) {
  if (!opts_.base.owns_embed) {
    throw std::logic_error("shard does not own embeddings");
  }
  if (token_ids.size() != refs.size()) {
    throw std::invalid_argument("token_ids and refs size mismatch");
  }
  std::vector<int> next_pos;
  validate_and_advance_refs(refs, next_pos);

  const int n = static_cast<int>(token_ids.size());
  const int H = cfg_.hidden;
  std::vector<float> out(static_cast<size_t>(n) * H);
  for (int t = 0; t < n; ++t) {
    embed_token(token_ids[static_cast<size_t>(t)],
                out.data() + static_cast<size_t>(t) * H);
  }
  run_layers(out.data(), refs);
  slot_pos_ = std::move(next_pos);
  return out;
}

std::vector<float> MultiSeqCpuShard::forward_hidden_batch(
    const float* hidden, const std::vector<SeqTokenRef>& refs) {
  if (hidden == nullptr) {
    throw std::invalid_argument("null hidden input");
  }
  std::vector<int> next_pos;
  validate_and_advance_refs(refs, next_pos);

  const int n = static_cast<int>(refs.size());
  const int H = cfg_.hidden;
  std::vector<float> out(hidden, hidden + static_cast<size_t>(n) * H);
  run_layers(out.data(), refs);
  slot_pos_ = std::move(next_pos);
  return out;
}

std::vector<float> MultiSeqCpuShard::head_logits_batch(const float* hidden,
                                                       int count) {
  if (!opts_.base.owns_head) {
    throw std::logic_error("shard does not own the head");
  }
  if (hidden == nullptr) {
    throw std::invalid_argument("null hidden input");
  }
  if (count <= 0) {
    throw std::invalid_argument("count must be positive");
  }

  const int H = cfg_.hidden;
  bufs_.ensure(cfg_.layer_dims(), count);
  for (int i = 0; i < count; ++i) {
    rms_norm(hidden + static_cast<size_t>(i) * H, final_norm_.data(),
             bufs_.normed.data() + static_cast<size_t>(i) * H, H, cfg_.rms_eps);
  }

  std::vector<float> logits(static_cast<size_t>(count) * cfg_.vocab);
  int4_matmul_reuse(lm_head_.as<common::Block>(), bufs_.normed.data(),
                    logits.data(), H, cfg_.vocab, count, ws_, threads_);
  return logits;
}

std::vector<int> MultiSeqCpuShard::head_tokens_batch(const float* hidden,
                                                     int count) {
  const std::vector<float> logits = head_logits_batch(hidden, count);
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

}  // namespace littlebit::cpu

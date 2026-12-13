#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/quantization/quant_block.h"
#include "matmul.h"
#include "ops.h"
#include "transformer.h"

namespace littlebit::cpu {

// Read-only memory mapping of a file with an optional exact size check.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const std::string& path, size_t expected_bytes);
  ~MappedFile();

  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return static_cast<const uint8_t*>(data_); }
  size_t size() const { return size_; }
  const std::string& path() const { return path_; }

  template <typename T>
  const T* as() const {
    return reinterpret_cast<const T*>(data_);
  }

 private:
  void reset();
  void* data_ = nullptr;
  size_t size_ = 0;
  std::string path_;
};

std::vector<float> load_f32_vector(const std::string& path, int count);

struct ModelConfig {
  int hidden = 0;
  int inter = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int vocab = 0;
  int max_pos = 4096;
  float rope_theta = 1e6f;
  float rms_eps = 1e-6f;

  int q_dim() const { return q_heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }
  LayerDims layer_dims() const {
    return LayerDims{hidden, inter, q_heads, kv_heads, head_dim};
  }
};

ModelConfig qwen2_5_coder_0_5b(int max_pos = 4096);
ModelConfig qwen2_5_coder_7b(int max_pos = 4096);
ModelConfig qwen2_5_coder_14b(int max_pos = 4096);
ModelConfig qwen2_5_coder_32b(int max_pos = 4096);
ModelConfig model_config_from_name(const std::string& name, int max_pos);

class LayerWeightsFile;

class CpuModel {
 public:
  // `model_dir` must contain lm_head_int4.bin, norm_fp32.bin,
  // embed_tokens_bf16.bin and layer_N/ shards.
  CpuModel(const ModelConfig& config, const std::string& model_dir,
           int threads = 1, const std::string& valid_ids_path = "");
  ~CpuModel();

  CpuModel(const CpuModel&) = delete;
  CpuModel& operator=(const CpuModel&) = delete;

  const ModelConfig& config() const { return cfg_; }
  int position() const { return pos_; }
  int threads() const { return threads_; }
  void set_threads(int threads) { threads_ = threads; }

  void reset();
  void rollback(int new_pos);

  void embed_token(int token, float* out) const;

  // Final norm + LM head for a single hidden vector; fills internal logits.
  const std::vector<float>& logits(const float* hidden);

  int predict(const float* hidden);

  // Processes the prompt and returns the next greedy token.
  int prefill(const std::vector<int>& ids);

  // Advances one token; returns the next greedy token unless cache_only.
  int decode(int token, bool cache_only = false);

  // Writes the last computed logits row to a binary file (f32[vocab]).
  void write_logits(const std::string& path) const;

  // Last computed logits row (empty until logits()/predict()/decode()).
  const std::vector<float>& last_logits() const { return logits_; }

 private:
  ModelConfig cfg_;
  int threads_ = 1;

  MappedFile embed_;
  MappedFile lm_head_;
  std::vector<float> final_norm_;
  std::vector<float> inv_freq_;
  std::vector<std::unique_ptr<LayerWeightsFile>> layers_;
  std::vector<KVCache> caches_;
  std::vector<int> valid_ids_;

  MatmulWorkspace ws_;
  LayerBuffers bufs_;
  std::vector<float> probs_;
  std::vector<float> hidden_scratch_;
  std::vector<float> logits_;

  int pos_ = 0;
};

} // namespace littlebit::cpu

#include "model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#include "layer_weights.h"

namespace littlebit::cpu {

namespace {
inline float bf16_to_f32(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::vector<int> read_ints(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open ints file: " + path);
  std::vector<int> out;
  int x;
  while (f >> x) out.push_back(x);
  if (out.empty()) throw std::runtime_error("empty ints file: " + path);
  return out;
}
} // namespace

MappedFile::MappedFile(const std::string& path, size_t expected_bytes) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open: " + path);

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error("cannot stat: " + path);
  }
  size_ = static_cast<size_t>(st.st_size);
  path_ = path;

  if (expected_bytes != 0 && size_ != expected_bytes) {
    ::close(fd);
    throw std::runtime_error(
        "size mismatch for " + path + ": got " + std::to_string(size_) +
        " expected " + std::to_string(expected_bytes));
  }
  if (size_ == 0) {
    ::close(fd);
    throw std::runtime_error("empty file: " + path);
  }

  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
  data_ = p;
}

MappedFile::~MappedFile() { reset(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_), path_(std::move(other.path_)) {
  other.data_ = nullptr;
  other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    reset();
    data_ = other.data_;
    size_ = other.size_;
    path_ = std::move(other.path_);
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

void MappedFile::reset() {
  if (data_ != nullptr) {
    ::munmap(data_, size_);
    data_ = nullptr;
    size_ = 0;
  }
}

std::vector<float> load_f32_vector(const std::string& path, int count) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open: " + path);
  const std::streamsize bytes = f.tellg();
  const std::streamsize expected = static_cast<std::streamsize>(count) * 4;
  if (bytes != expected) {
    throw std::runtime_error("size mismatch for " + path + ": got " +
                             std::to_string(bytes) + " expected " +
                             std::to_string(expected));
  }
  f.seekg(0);
  std::vector<float> out(static_cast<size_t>(count));
  f.read(reinterpret_cast<char*>(out.data()), expected);
  if (!f) throw std::runtime_error("read failed: " + path);
  return out;
}

ModelConfig qwen2_5_coder_0_5b(int max_pos) {
  ModelConfig c;
  c.hidden = 896;
  c.inter = 4864;
  c.layers = 24;
  c.q_heads = 14;
  c.kv_heads = 2;
  c.head_dim = 64;
  c.vocab = 151936;
  c.max_pos = max_pos;
  c.rope_theta = 1e6f;
  c.rms_eps = 1e-6f;
  return c;
}

ModelConfig qwen2_5_coder_7b(int max_pos) {
  ModelConfig c;
  c.hidden = 3584;
  c.inter = 18944;
  c.layers = 28;
  c.q_heads = 28;
  c.kv_heads = 4;
  c.head_dim = 128;
  c.vocab = 152064;
  c.max_pos = max_pos;
  c.rope_theta = 1e6f;
  c.rms_eps = 1e-6f;
  return c;
}

ModelConfig qwen2_5_coder_14b(int max_pos) {
  ModelConfig c;
  c.hidden = 5120;
  c.inter = 13824;
  c.layers = 48;
  c.q_heads = 40;
  c.kv_heads = 8;
  c.head_dim = 128;
  c.vocab = 152064;
  c.max_pos = max_pos;
  c.rope_theta = 1e6f;
  c.rms_eps = 1e-6f;
  return c;
}

ModelConfig qwen2_5_coder_32b(int max_pos) {
  ModelConfig c;
  c.hidden = 5120;
  c.inter = 27648;
  c.layers = 64;
  c.q_heads = 40;
  c.kv_heads = 8;
  c.head_dim = 128;
  c.vocab = 152064;
  c.max_pos = max_pos;
  c.rope_theta = 1e6f;
  c.rms_eps = 1e-6f;
  return c;
}

ModelConfig model_config_from_name(const std::string& name, int max_pos) {
  if (name == "qwen2_5_coder_0_5b") {
    return qwen2_5_coder_0_5b(max_pos);
  }
  if (name == "qwen2_5_coder_7b") {
    return qwen2_5_coder_7b(max_pos);
  }
  if (name == "qwen2_5_coder_14b") {
    return qwen2_5_coder_14b(max_pos);
  }
  if (name == "qwen2_5_coder_32b") {
    return qwen2_5_coder_32b(max_pos);
  }
  throw std::invalid_argument("unsupported model config: " + name);
}

CpuModel::CpuModel(const ModelConfig& config, const std::string& model_dir,
                   int threads, const std::string& valid_ids_path)
    : cfg_(config), threads_(std::max(1, threads)),
      embed_(model_dir + "/embed_tokens_bf16.bin",
             static_cast<size_t>(cfg_.vocab) * cfg_.hidden * 2),
      lm_head_(model_dir + "/lm_head_int4.bin",
               quantized_weight_bytes(cfg_.vocab, cfg_.hidden)),
      final_norm_(load_f32_vector(model_dir + "/norm_fp32.bin", cfg_.hidden)),
      inv_freq_(build_inv_freq(cfg_.rope_theta, cfg_.head_dim)) {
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

  layers_.reserve(static_cast<size_t>(cfg_.layers));
  for (int l = 0; l < cfg_.layers; ++l) {
    layers_.push_back(std::make_unique<LayerWeightsFile>(
        cfg_, model_dir + "/layer_" + std::to_string(l)));
  }
  caches_.reserve(static_cast<size_t>(cfg_.layers));
  for (int l = 0; l < cfg_.layers; ++l) {
    caches_.emplace_back(cfg_.kv_heads, cfg_.max_pos, cfg_.head_dim);
  }

  ws_.ensure(4, std::max(cfg_.inter, cfg_.hidden));
  bufs_.ensure(cfg_.layer_dims(), 4);
  probs_.assign(static_cast<size_t>(cfg_.max_pos), 0.0f);
  hidden_scratch_.assign(static_cast<size_t>(cfg_.hidden), 0.0f);
  logits_.assign(static_cast<size_t>(cfg_.vocab), 0.0f);

  if (!valid_ids_path.empty()) valid_ids_ = read_ints(valid_ids_path);
}

CpuModel::~CpuModel() = default;

void CpuModel::reset() {
  pos_ = 0;
  for (auto& c : caches_) c.reset();
}

void CpuModel::rollback(int new_pos) {
  if (new_pos < 0 || new_pos > pos_) {
    throw std::invalid_argument("invalid rollback position");
  }
  pos_ = new_pos;
}

void CpuModel::embed_token(int token, float* out) const {
  if (token < 0 || token >= cfg_.vocab) {
    throw std::out_of_range("token id out of range");
  }
  const uint16_t* row =
      embed_.as<uint16_t>() + static_cast<size_t>(token) * cfg_.hidden;
  for (int i = 0; i < cfg_.hidden; ++i) out[i] = bf16_to_f32(row[i]);
}

const std::vector<float>& CpuModel::logits(const float* hidden) {
  rms_norm(hidden, final_norm_.data(), bufs_.normed.data(), cfg_.hidden,
           cfg_.rms_eps);
  int4_matmul_bn(lm_head_.as<common::Block>(), bufs_.normed.data(),
                 logits_.data(), cfg_.hidden, cfg_.vocab, 1, ws_, threads_);
  return logits_;
}

int CpuModel::predict(const float* hidden) {
  const std::vector<float>& lg = logits(hidden);
  float best = -INFINITY;
  int best_id = 0;
  if (valid_ids_.empty()) {
    for (int id = 0; id < cfg_.vocab; ++id) {
      const float v = lg[static_cast<size_t>(id)];
      if (!std::isfinite(v)) throw std::runtime_error("non-finite logit");
      if (v > best) {
        best = v;
        best_id = id;
      }
    }
  } else {
    for (int id : valid_ids_) {
      const float v = lg[static_cast<size_t>(id)];
      if (!std::isfinite(v)) throw std::runtime_error("non-finite logit");
      if (v > best) {
        best = v;
        best_id = id;
      }
    }
  }
  return best_id;
}

int CpuModel::prefill(const std::vector<int>& ids) {
  reset();
  if (ids.empty()) throw std::invalid_argument("empty prompt");

  const int H = cfg_.hidden;
  std::vector<float> h4(static_cast<size_t>(4) * H);
  const auto dims = cfg_.layer_dims();

  auto run_layers = [&](float* h, int batch, int p0) {
    for (int l = 0; l < cfg_.layers; ++l) {
      transformer_step_batch(dims, layers_[static_cast<size_t>(l)]->weights(),
                             caches_[static_cast<size_t>(l)], h, p0, batch,
                             inv_freq_.data(), ws_, bufs_, probs_.data(),
                             threads_, cfg_.rms_eps);
    }
  };

  size_t i = 0;
  while (i + 4 <= ids.size()) {
    if (pos_ + 4 > cfg_.max_pos) throw std::runtime_error("max_pos exceeded");
    for (int t = 0; t < 4; ++t) {
      embed_token(ids[i + static_cast<size_t>(t)],
                  h4.data() + static_cast<size_t>(t) * H);
    }
    run_layers(h4.data(), 4, pos_);
    pos_ += 4;
    i += 4;
  }

  std::vector<float> h1(static_cast<size_t>(H));
  while (i < ids.size()) {
    if (pos_ + 1 > cfg_.max_pos) throw std::runtime_error("max_pos exceeded");
    embed_token(ids[i], h1.data());
    run_layers(h1.data(), 1, pos_);
    ++pos_;
    ++i;
    if (i == ids.size()) return predict(h1.data());
  }
  return predict(h4.data() + static_cast<size_t>(3) * H);
}

int CpuModel::decode(int token, bool cache_only) {
  if (pos_ >= cfg_.max_pos) throw std::runtime_error("max_pos exceeded");
  embed_token(token, hidden_scratch_.data());
  const auto dims = cfg_.layer_dims();
  for (int l = 0; l < cfg_.layers; ++l) {
    transformer_step_batch(dims, layers_[static_cast<size_t>(l)]->weights(),
                           caches_[static_cast<size_t>(l)],
                           hidden_scratch_.data(), pos_, 1, inv_freq_.data(),
                           ws_, bufs_, probs_.data(), threads_, cfg_.rms_eps);
  }
  ++pos_;
  if (cache_only) return 0;
  return predict(hidden_scratch_.data());
}

void CpuModel::write_logits(const std::string& path) const {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write: " + path);
  f.write(reinterpret_cast<const char*>(logits_.data()),
          static_cast<std::streamsize>(logits_.size() * sizeof(float)));
}

} // namespace littlebit::cpu

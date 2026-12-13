// Experimental one-layer tensor-parallel probe; not a model runtime.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/arm_cpu/layer_weights.h"
#include "backends/arm_cpu/matmul.h"
#include "backends/arm_cpu/ops.h"
#include "backends/arm_cpu/transformer.h"

using namespace littlebit::cpu;
namespace common = littlebit::common;

namespace {
constexpr int H = 5120;
constexpr int I = 27648;
constexpr int Q = 1280;
constexpr int K = 256;
constexpr int M = 6912;
constexpr int HEAD = 128;
constexpr int THREADS = 4;
constexpr int REPEATS = 2;
constexpr int BATCHES[] = {4, 1, 1, 1};

struct Part {
  MappedFile q, k, v, o, gate, up, down;
  std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
  explicit Part(const std::string& dir)
      : q(dir + "/q_proj.bin", quantized_weight_bytes(Q, H)),
        k(dir + "/k_proj.bin", quantized_weight_bytes(K, H)),
        v(dir + "/v_proj.bin", quantized_weight_bytes(K, H)),
        o(dir + "/o_proj.bin", quantized_weight_bytes(H, Q)),
        gate(dir + "/gate_proj.bin", quantized_weight_bytes(M, H)),
        up(dir + "/up_proj.bin", quantized_weight_bytes(M, H)),
        down(dir + "/down_proj.bin", quantized_weight_bytes(H, M)),
        input_norm(load_f32_vector(dir + "/input_layernorm_weight.bin", H)),
        post_norm(load_f32_vector(dir + "/post_attention_layernorm_weight.bin", H)),
        q_bias(load_f32_vector(dir + "/self_attn_q_proj_bias.bin", Q)),
        k_bias(load_f32_vector(dir + "/self_attn_k_proj_bias.bin", K)),
        v_bias(load_f32_vector(dir + "/self_attn_v_proj_bias.bin", K)) {}
};

std::vector<float> input(int pos, int batch) {
  std::vector<float> hidden(static_cast<size_t>(batch) * H);
  for (int t = 0; t < batch; ++t) {
    for (int i = 0; i < H; ++i) {
      hidden[static_cast<size_t>(t) * H + i] =
          static_cast<float>(((i * 17 + (pos + t) * 13) % 127) - 63) / 128.0f;
    }
  }
  return hidden;
}

void write_floats(const std::vector<float>& values) {
  std::cout.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
  std::cout.flush();
  if (!std::cout) throw std::runtime_error("failed to write probe output");
}

void read_floats(std::vector<float>& values) {
  std::cin.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!std::cin) throw std::runtime_error("failed to receive reduction");
}

void reduce(std::vector<float>& values) {
  write_floats(values);
  read_floats(values);
}

void partition_step(Part& w, KVCache& cache, std::vector<float>& hidden, int pos,
                    int batch, const std::vector<float>& inv, MatmulWorkspace& ws,
                    bool diagnose, bool central, const MappedFile* full_o) {
  const size_t bh = static_cast<size_t>(batch) * H;
  std::vector<float> norm(bh), q(static_cast<size_t>(batch) * Q);
  std::vector<float> k(static_cast<size_t>(batch) * K), v(k.size()), attn(q.size());
  std::vector<float> out(bh), gate(static_cast<size_t>(batch) * M), up(gate.size());
  std::vector<float> probs(static_cast<size_t>(cache.max_pos));
  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden.data() + static_cast<size_t>(t) * H, w.input_norm.data(),
             norm.data() + static_cast<size_t>(t) * H, H);
  }
  int4_matmul_bn(w.q.as<Block>(), norm.data(), q.data(), H, Q, batch, ws, THREADS);
  int4_matmul_bn(w.k.as<Block>(), norm.data(), k.data(), H, K, batch, ws, THREADS);
  int4_matmul_bn(w.v.as<Block>(), norm.data(), v.data(), H, K, batch, ws, THREADS);
  for (int t = 0; t < batch; ++t) {
    float* qt = q.data() + static_cast<size_t>(t) * Q;
    float* kt = k.data() + static_cast<size_t>(t) * K;
    float* vt = v.data() + static_cast<size_t>(t) * K;
    for (int i = 0; i < Q; ++i) qt[i] += w.q_bias[i];
    for (int i = 0; i < K; ++i) {
      kt[i] += w.k_bias[i];
      vt[i] += w.v_bias[i];
    }
    apply_rope(qt, 10, HEAD, pos + t, inv.data());
    apply_rope(kt, 2, HEAD, pos + t, inv.data());
    for (int kh = 0; kh < 2; ++kh) {
      cache.append(kh, pos + t, kt + kh * HEAD, vt + kh * HEAD);
    }
    attention_single(cache, qt, attn.data() + static_cast<size_t>(t) * Q,
                     pos + t, 10, 2, HEAD, probs.data());
  }
  if (central) {
    write_floats(attn);
    if (full_o) {
      std::vector<float> full_attn(bh);
      read_floats(full_attn);
      int4_matmul_bn(full_o->as<Block>(), full_attn.data(), out.data(),
                     H, H, batch, ws, THREADS);
      write_floats(out);
    }
    read_floats(out);
  } else {
    int4_matmul_bn(w.o.as<Block>(), attn.data(), out.data(), Q, H, batch, ws, THREADS);
    reduce(out);
  }
  for (size_t i = 0; i < bh; ++i) hidden[i] += out[i];
  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden.data() + static_cast<size_t>(t) * H, w.post_norm.data(),
             norm.data() + static_cast<size_t>(t) * H, H);
  }
  if (diagnose) write_floats(norm);
  int4_matmul_bn(w.gate.as<Block>(), norm.data(), gate.data(), H, M, batch, ws, THREADS);
  int4_matmul_bn(w.up.as<Block>(), norm.data(), up.data(), H, M, batch, ws, THREADS);
  silu_mul_inplace(gate.data(), up.data(), batch * M);
  int4_matmul_bn(w.down.as<Block>(), gate.data(), out.data(), M, H, batch, ws, THREADS);
  reduce(out);
  for (size_t i = 0; i < bh; ++i) hidden[i] += out[i];
}

void diagnostic_step(const LayerWeights& w, KVCache& cache, std::vector<float>& hidden,
                     int pos, int batch, const std::vector<float>& inv,
                     MatmulWorkspace& ws, std::vector<float>& attention_out,
                     std::vector<float>& norm_out, std::vector<float>& mlp_out) {
  const size_t bh = static_cast<size_t>(batch) * H;
  std::vector<float> norm(bh), q(bh), k(static_cast<size_t>(batch) * 1024);
  std::vector<float> v(k.size()), attn(bh), gate(static_cast<size_t>(batch) * I);
  std::vector<float> up(gate.size()), probs(static_cast<size_t>(cache.max_pos));
  attention_out.resize(bh);
  mlp_out.resize(bh);
  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden.data() + static_cast<size_t>(t) * H, w.input_norm,
             norm.data() + static_cast<size_t>(t) * H, H);
  }
  int4_matmul_bn(w.q_proj, norm.data(), q.data(), H, H, batch, ws, THREADS);
  int4_matmul_bn(w.k_proj, norm.data(), k.data(), H, 1024, batch, ws, THREADS);
  int4_matmul_bn(w.v_proj, norm.data(), v.data(), H, 1024, batch, ws, THREADS);
  for (int t = 0; t < batch; ++t) {
    float* qt = q.data() + static_cast<size_t>(t) * H;
    float* kt = k.data() + static_cast<size_t>(t) * 1024;
    float* vt = v.data() + static_cast<size_t>(t) * 1024;
    for (int i = 0; i < H; ++i) qt[i] += w.q_bias[i];
    for (int i = 0; i < 1024; ++i) {
      kt[i] += w.k_bias[i];
      vt[i] += w.v_bias[i];
    }
    apply_rope(qt, 40, HEAD, pos + t, inv.data());
    apply_rope(kt, 8, HEAD, pos + t, inv.data());
    for (int kh = 0; kh < 8; ++kh) {
      cache.append(kh, pos + t, kt + kh * HEAD, vt + kh * HEAD);
    }
    attention_single(cache, qt, attn.data() + static_cast<size_t>(t) * H,
                     pos + t, 40, 8, HEAD, probs.data());
  }
  int4_matmul_bn(w.o_proj, attn.data(), attention_out.data(), H, H, batch, ws, THREADS);
  for (size_t i = 0; i < bh; ++i) hidden[i] += attention_out[i];
  for (int t = 0; t < batch; ++t) {
    rms_norm(hidden.data() + static_cast<size_t>(t) * H, w.post_norm,
             norm.data() + static_cast<size_t>(t) * H, H);
  }
  norm_out = norm;
  int4_matmul_bn(w.gate_proj, norm.data(), gate.data(), H, I, batch, ws, THREADS);
  int4_matmul_bn(w.up_proj, norm.data(), up.data(), H, I, batch, ws, THREADS);
  silu_mul_inplace(gate.data(), up.data(), batch * I);
  int4_matmul_bn(w.down_proj, gate.data(), mlp_out.data(), I, H, batch, ws, THREADS);
  for (size_t i = 0; i < bh; ++i) hidden[i] += mlp_out[i];
}

void run_reference(const std::string& dir, bool diagnose) {
  const auto cfg = qwen2_5_coder_32b(16);
  LayerWeightsFile layer(cfg, dir);
  const auto inv = build_inv_freq(cfg.rope_theta, cfg.head_dim);
  MatmulWorkspace ws;
  ws.ensure(4, I);
  LayerBuffers bufs;
  std::vector<float> probs(16);
  for (int repeat = 0; repeat < REPEATS; ++repeat) {
    KVCache cache(cfg.kv_heads, 16, cfg.head_dim);
    KVCache diagnostic_cache(cfg.kv_heads, 16, cfg.head_dim);
    int pos = 0;
    for (int batch : BATCHES) {
      auto hidden = input(pos, batch);
      auto start = std::chrono::steady_clock::now();
      transformer_step_batch(cfg.layer_dims(), layer.weights(), cache, hidden.data(),
                             pos, batch, inv.data(), ws, bufs, probs.data(), THREADS);
      const auto elapsed = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      std::cerr << "REFERENCE_STEP repeat=" << repeat << " pos=" << pos
                << " batch=" << batch << " ms=" << elapsed << '\n';
      if (diagnose) {
        auto diagnostic_hidden = input(pos, batch);
        std::vector<float> attention_out, norm_out, mlp_out;
        diagnostic_step(layer.weights(), diagnostic_cache, diagnostic_hidden, pos, batch,
                        inv, ws, attention_out, norm_out, mlp_out);
        if (diagnostic_hidden != hidden) throw std::runtime_error("diagnostic reference differs");
        write_floats(attention_out);
        write_floats(norm_out);
        write_floats(mlp_out);
      }
      write_floats(hidden);
      pos += batch;
    }
  }
}

void run_partition(const std::string& dir, bool diagnose, bool central,
                   const std::string& full_o_path) {
  Part part(dir);
  std::unique_ptr<MappedFile> full_o;
  if (!full_o_path.empty()) {
    full_o = std::make_unique<MappedFile>(full_o_path, quantized_weight_bytes(H, H));
  }
  const auto inv = build_inv_freq(1e6f, HEAD);
  MatmulWorkspace ws;
  ws.ensure(4, I);
  for (int repeat = 0; repeat < REPEATS; ++repeat) {
    KVCache cache(2, 16, HEAD);
    int pos = 0;
    for (int batch : BATCHES) {
      auto hidden = input(pos, batch);
      partition_step(part, cache, hidden, pos, batch, inv, ws, diagnose, central, full_o.get());
      write_floats(hidden);
      pos += batch;
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3 && argc != 4) throw std::invalid_argument("expected mode, path and optional full projection");
    const std::string mode(argv[1]);
    if (argc == 4 && mode != "partition-central" && mode != "partition-central-debug") {
      throw std::invalid_argument("full projection requires central mode");
    }
    if (mode == "reference") run_reference(argv[2], false);
    else if (mode == "reference-debug") run_reference(argv[2], true);
    else if (mode == "partition") run_partition(argv[2], false, false, "");
    else if (mode == "partition-debug") run_partition(argv[2], true, false, "");
    else if (mode == "partition-central") run_partition(argv[2], false, true, argc == 4 ? argv[3] : "");
    else if (mode == "partition-central-debug") run_partition(argv[2], true, true, argc == 4 ? argv[3] : "");
    else throw std::invalid_argument("unknown mode");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << '\n';
    return 1;
  }
}

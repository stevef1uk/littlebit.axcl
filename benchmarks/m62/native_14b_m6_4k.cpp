#include <arm_neon.h>
#include <axcl.h>
#include <omp.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// 14B Target constants
constexpr int T_LAYERS = 48;
constexpr int T_NPU_LAYERS = 38;
constexpr int T_HIDDEN = 5120;
constexpr int T_INTER = 13824;
constexpr int T_Q_HEADS = 40;
constexpr int T_KV_HEADS = 8;
constexpr int T_HEAD_DIM = 128;
constexpr int T_KV_DIM = T_KV_HEADS * T_HEAD_DIM; // 1024
constexpr int T_Q_PER_KV = T_Q_HEADS / T_KV_HEADS; // 5
constexpr int T_VOCAB = 152064;
constexpr int T_KV_LEN = 4095;
constexpr int MAX_POS = 4096;

// 0.5B Draft constants
constexpr int D_LAYERS = 24;
constexpr int D_HIDDEN = 896;
constexpr int D_INTER = 4864;
constexpr int D_Q_HEADS = 14;
constexpr int D_KV_HEADS = 2;
constexpr int D_HEAD_DIM = 64;
constexpr int D_KV_DIM = D_KV_HEADS * D_HEAD_DIM; // 128
constexpr int D_Q_PER_KV = D_Q_HEADS / D_KV_HEADS; // 7
constexpr int D_VOCAB = 151936;

constexpr int SPEC_W = 6; // m6 verification width (k = 5 proposals)
constexpr int SPEC_K = 5;
constexpr int BLOCK = 32;
constexpr float EPSILON = 1e-6f;
constexpr float ROPE_THETA = 1000000.0f;
constexpr uint16_t BF16_MASK_NEG = 0xC780;

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ck(axclError e, const char* what) {
    if (e != 0) throw std::runtime_error(std::string(what) + ": error " + std::to_string(e));
}

int query_cmm_mib() {
    FILE* fp = popen("/usr/bin/axcl/axcl-smi", "r");
    if (!fp) return -1;
    std::string out;
    char buf[512];
    while (fgets(buf, sizeof(buf), fp)) out += buf;
    pclose(fp);
    std::regex re(R"((\d+)\s*MiB\s*/\s*7040\s*MiB)");
    std::smatch m;
    if (!std::regex_search(out, m, re)) return -1;
    return std::stoi(m[1].str());
}

inline bool is_stop(int t) { return t == 151643 || t == 151645; }

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t r = 0x7FFF + ((u >> 16) & 1);
    return static_cast<uint16_t>((u + r) >> 16);
}

struct Block {
    float scale;
    uint8_t q[16];
};
static_assert(sizeof(Block) == 20, "Block must be 20 bytes");

struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;

    MappedFile() = default;
    explicit MappedFile(const std::string& path, size_t expected_bytes = 0) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open: " + path);
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            close(fd);
            throw std::runtime_error("fstat failed: " + path);
        }
        size = static_cast<size_t>(st.st_size);
        if (expected_bytes && size != expected_bytes) {
            close(fd);
            throw std::runtime_error(path + ": expected " + std::to_string(expected_bytes) + ", got " + std::to_string(size));
        }
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        data = static_cast<const uint8_t*>(p);
    }

    ~MappedFile() {
        if (data) munmap(const_cast<uint8_t*>(data), size);
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    const Block* blocks() const { return reinterpret_cast<const Block*>(data); }
    const uint16_t* u16() const { return reinterpret_cast<const uint16_t*>(data); }
};

std::vector<float> load_f32_vec(const std::string& path, size_t expected_len) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open f32: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    if (sz != expected_len * sizeof(float)) throw std::runtime_error(path + ": unexpected f32 size");
    f.seekg(0);
    std::vector<float> v(expected_len);
    if (!f.read(reinterpret_cast<char*>(v.data()), sz)) throw std::runtime_error("Failed reading: " + path);
    return v;
}

std::vector<int> read_ints(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::vector<int> out(151665);
        for (int i = 0; i < 151665; ++i) out[i] = i;
        return out;
    }
    std::vector<int> out;
    int x;
    while (f >> x) out.push_back(x);
    if (out.empty()) throw std::runtime_error("Empty ints file: " + path);
    return out;
}

inline void rms_norm(const float* x, const float* w, float* out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + EPSILON);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline void quantize_row(const float* input, int8_t* q_out, float* scales_out, int in_features) {
    const int blocks = in_features / BLOCK;
    for (int b = 0; b < blocks; ++b) {
        const float* in_b = input + b * BLOCK;
        float maximum = 0.0f;
        for (int j = 0; j < BLOCK; ++j) maximum = std::max(maximum, std::abs(in_b[j]));
        float scale = std::max(maximum / 127.0f, 1e-12f);
        scales_out[b] = scale;
        for (int j = 0; j < BLOCK; ++j) {
            int q = static_cast<int>(std::nearbyint(in_b[j] / scale));
            q_out[b * BLOCK + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

struct MatmulWorkspace {
    std::vector<int8_t> qx;
    std::vector<float> scales;
    std::vector<float> attn_scores;

    MatmulWorkspace(int max_batch, int max_in, size_t max_attn_scores)
        : qx(static_cast<size_t>(max_batch) * max_in),
          scales(static_cast<size_t>(max_batch) * (max_in / BLOCK)),
          attn_scores(max_attn_scores) {}
};

template <int BATCH>
void int4_matmul_bn(
    const Block* weights, const float* inputs, float* outputs,
    int in_features, int out_features, int threads, MatmulWorkspace& ws
) {
    const int blocks = in_features / BLOCK;
    for (int t = 0; t < BATCH; ++t) {
        quantize_row(
            inputs + static_cast<size_t>(t) * in_features,
            ws.qx.data() + static_cast<size_t>(t) * in_features,
            ws.scales.data() + static_cast<size_t>(t) * blocks,
            in_features
        );
    }
    const int8_t* x[BATCH];
    const float* s[BATCH];
    for (int t = 0; t < BATCH; ++t) {
        x[t] = ws.qx.data() + static_cast<size_t>(t) * in_features;
        s[t] = ws.scales.data() + static_cast<size_t>(t) * blocks;
    }

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    #pragma omp parallel for schedule(static) num_threads(threads) if(out_features * blocks > 4096)
    for (int row = 0; row < out_features; ++row) {
        float sums[BATCH] = {};
        const Block* w = weights + static_cast<size_t>(row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            uint8x16_t packed = vld1q_u8(w[b].q);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), offset);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
            const float ws_b = w[b].scale;
            const int off = b * BLOCK;
            for (int t = 0; t < BATCH; ++t) {
                int32x4_t acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, lo, vld1q_s8(x[t] + off));
                acc = vdotq_s32(acc, hi, vld1q_s8(x[t] + off + 16));
                sums[t] += static_cast<float>(vaddvq_s32(acc)) * ws_b * s[t][b];
            }
        }
        for (int t = 0; t < BATCH; ++t) {
            outputs[static_cast<size_t>(t) * out_features + row] = sums[t];
        }
    }
}

void apply_rope(float* vec, int num_heads, int head_dim, int pos, const std::vector<float>& inv_freq) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float angle = static_cast<float>(pos) * inv_freq[i];
        float c = std::cos(angle);
        float s = std::sin(angle);
        for (int h = 0; h < num_heads; ++h) {
            float* hd = vec + h * head_dim;
            float f = hd[i];
            float sec = hd[i + half];
            hd[i] = f * c - sec * s;
            hd[i + half] = f * s + sec * c;
        }
    }
}

// ---------- CPU Tail (14B layers 38..47) ----------
struct TailLayer {
    MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
    std::vector<float> inv_freq, k_cache, v_cache;
    std::vector<float> normed, q_buf, k_buf, v_buf, attn_out, o_buf, gate_buf, up_buf, mlp_buf;

    explicit TailLayer(const std::string& dir)
        : q_proj(dir + "/q_proj.bin", static_cast<size_t>(T_HIDDEN) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          k_proj(dir + "/k_proj.bin", static_cast<size_t>(T_KV_DIM) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          v_proj(dir + "/v_proj.bin", static_cast<size_t>(T_KV_DIM) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          o_proj(dir + "/o_proj.bin", static_cast<size_t>(T_HIDDEN) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          gate_proj(dir + "/gate_proj.bin", static_cast<size_t>(T_INTER) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          up_proj(dir + "/up_proj.bin", static_cast<size_t>(T_INTER) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          down_proj(dir + "/down_proj.bin", static_cast<size_t>(T_HIDDEN) * (T_INTER / BLOCK) * sizeof(Block)),
          input_norm(load_f32_vec(dir + "/input_layernorm_weight.bin", T_HIDDEN)),
          post_norm(load_f32_vec(dir + "/post_attention_layernorm_weight.bin", T_HIDDEN)),
          q_bias(load_f32_vec(dir + "/self_attn_q_proj_bias.bin", T_HIDDEN)),
          k_bias(load_f32_vec(dir + "/self_attn_k_proj_bias.bin", T_KV_DIM)),
          v_bias(load_f32_vec(dir + "/self_attn_v_proj_bias.bin", T_KV_DIM)),
          inv_freq(T_HEAD_DIM / 2),
          k_cache(static_cast<size_t>(T_KV_HEADS) * MAX_POS * T_HEAD_DIM, 0.0f),
          v_cache(static_cast<size_t>(T_KV_HEADS) * MAX_POS * T_HEAD_DIM, 0.0f),
          normed(SPEC_W * T_HIDDEN), q_buf(SPEC_W * T_HIDDEN), k_buf(SPEC_W * T_KV_DIM), v_buf(SPEC_W * T_KV_DIM),
          attn_out(SPEC_W * T_HIDDEN), o_buf(SPEC_W * T_HIDDEN), gate_buf(SPEC_W * T_INTER),
          up_buf(SPEC_W * T_INTER), mlp_buf(SPEC_W * T_HIDDEN) {
        for (int i = 0; i < T_HEAD_DIM / 2; ++i) {
            inv_freq[i] = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * i) / T_HEAD_DIM);
        }
    }

    void reset() {
        std::fill(k_cache.begin(), k_cache.end(), 0.0f);
        std::fill(v_cache.begin(), v_cache.end(), 0.0f);
    }

    template <int BATCH>
    void attend_bn_neon(int pos, int threads, MatmulWorkspace& ws) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(T_HEAD_DIM));

        #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
        for (int t = 0; t < BATCH; ++t) {
            for (int kh = 0; kh < T_KV_HEADS; ++kh) {
                const int len = pos + t + 1;
                const float* kc = k_cache.data() + static_cast<size_t>(kh) * MAX_POS * T_HEAD_DIM;
                const float* vc = v_cache.data() + static_cast<size_t>(kh) * MAX_POS * T_HEAD_DIM;
                const float* qt = q_buf.data() + static_cast<size_t>(t) * T_HIDDEN + kh * T_Q_PER_KV * T_HEAD_DIM;
                float* out_t = attn_out.data() + static_cast<size_t>(t) * T_HIDDEN + kh * T_Q_PER_KV * T_HEAD_DIM;

                const size_t item_off = (static_cast<size_t>(t) * T_KV_HEADS + kh) * T_Q_PER_KV * MAX_POS;
                float* s_base = ws.attn_scores.data() + item_off;

                const float* q0 = qt + 0 * T_HEAD_DIM;
                const float* q1 = qt + 1 * T_HEAD_DIM;
                const float* q2 = qt + 2 * T_HEAD_DIM;
                const float* q3 = qt + 3 * T_HEAD_DIM;
                const float* q4 = qt + 4 * T_HEAD_DIM;

                float max_s[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
                for (int p = 0; p < len; ++p) {
                    const float* kp = kc + static_cast<size_t>(p) * T_HEAD_DIM;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f), a4 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < T_HEAD_DIM; d += 4) {
                        float32x4_t kv = vld1q_f32(kp + d);
                        a0 = vfmaq_f32(a0, kv, vld1q_f32(q0 + d));
                        a1 = vfmaq_f32(a1, kv, vld1q_f32(q1 + d));
                        a2 = vfmaq_f32(a2, kv, vld1q_f32(q2 + d));
                        a3 = vfmaq_f32(a3, kv, vld1q_f32(q3 + d));
                        a4 = vfmaq_f32(a4, kv, vld1q_f32(q4 + d));
                    }
                    float d0 = vaddvq_f32(a0) * scale; s_base[0 * MAX_POS + p] = d0; if (d0 > max_s[0]) max_s[0] = d0;
                    float d1 = vaddvq_f32(a1) * scale; s_base[1 * MAX_POS + p] = d1; if (d1 > max_s[1]) max_s[1] = d1;
                    float d2 = vaddvq_f32(a2) * scale; s_base[2 * MAX_POS + p] = d2; if (d2 > max_s[2]) max_s[2] = d2;
                    float d3 = vaddvq_f32(a3) * scale; s_base[3 * MAX_POS + p] = d3; if (d3 > max_s[3]) max_s[3] = d3;
                    float d4 = vaddvq_f32(a4) * scale; s_base[4 * MAX_POS + p] = d4; if (d4 > max_s[4]) max_s[4] = d4;
                }
                for (int qg = 0; qg < T_Q_PER_KV; ++qg) {
                    float* row = s_base + qg * MAX_POS;
                    float m = max_s[qg], sum_e = 0.0f;
                    for (int p = 0; p < len; ++p) { float e = std::exp(row[p] - m); row[p] = e; sum_e += e; }
                    float inv_sum = 1.0f / sum_e;
                    for (int p = 0; p < len; ++p) row[p] *= inv_sum;
                }
                float* o0 = out_t + 0 * T_HEAD_DIM;
                float* o1 = out_t + 1 * T_HEAD_DIM;
                float* o2 = out_t + 2 * T_HEAD_DIM;
                float* o3 = out_t + 3 * T_HEAD_DIM;
                float* o4 = out_t + 4 * T_HEAD_DIM;
                std::fill(out_t, out_t + T_Q_PER_KV * T_HEAD_DIM, 0.0f);
                for (int p = 0; p < len; ++p) {
                    const float* vp = vc + static_cast<size_t>(p) * T_HEAD_DIM;
                    float32x4_t w0 = vdupq_n_f32(s_base[0 * MAX_POS + p]);
                    float32x4_t w1 = vdupq_n_f32(s_base[1 * MAX_POS + p]);
                    float32x4_t w2 = vdupq_n_f32(s_base[2 * MAX_POS + p]);
                    float32x4_t w3 = vdupq_n_f32(s_base[3 * MAX_POS + p]);
                    float32x4_t w4 = vdupq_n_f32(s_base[4 * MAX_POS + p]);
                    for (int d = 0; d < T_HEAD_DIM; d += 4) {
                        float32x4_t vv = vld1q_f32(vp + d);
                        vst1q_f32(o0 + d, vfmaq_f32(vld1q_f32(o0 + d), w0, vv));
                        vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), w1, vv));
                        vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), w2, vv));
                        vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), w3, vv));
                        vst1q_f32(o4 + d, vfmaq_f32(vld1q_f32(o4 + d), w4, vv));
                    }
                }
            }
        }
    }

    template <int BATCH>
    void step_bn(float* hidden, int pos, int threads, MatmulWorkspace& ws) {
        for (int t = 0; t < BATCH; ++t) {
            rms_norm(hidden + t * T_HIDDEN, input_norm.data(), normed.data() + t * T_HIDDEN, T_HIDDEN);
        }
        int4_matmul_bn<BATCH>(q_proj.blocks(), normed.data(), q_buf.data(), T_HIDDEN, T_HIDDEN, threads, ws);
        int4_matmul_bn<BATCH>(k_proj.blocks(), normed.data(), k_buf.data(), T_HIDDEN, T_KV_DIM, threads, ws);
        int4_matmul_bn<BATCH>(v_proj.blocks(), normed.data(), v_buf.data(), T_HIDDEN, T_KV_DIM, threads, ws);
        for (int t = 0; t < BATCH; ++t) {
            float* qt = q_buf.data() + t * T_HIDDEN;
            float* kt = k_buf.data() + t * T_KV_DIM;
            float* vt = v_buf.data() + t * T_KV_DIM;
            for (int i = 0; i < T_HIDDEN; ++i) qt[i] += q_bias[i];
            for (int i = 0; i < T_KV_DIM; ++i) { kt[i] += k_bias[i]; vt[i] += v_bias[i]; }
            apply_rope(qt, T_Q_HEADS, T_HEAD_DIM, pos + t, inv_freq);
            apply_rope(kt, T_KV_HEADS, T_HEAD_DIM, pos + t, inv_freq);
            for (int kh = 0; kh < T_KV_HEADS; ++kh) {
                std::memcpy(k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (pos + t)) * T_HEAD_DIM, kt + kh * T_HEAD_DIM, T_HEAD_DIM * sizeof(float));
                std::memcpy(v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (pos + t)) * T_HEAD_DIM, vt + kh * T_HEAD_DIM, T_HEAD_DIM * sizeof(float));
            }
        }
        attend_bn_neon<BATCH>(pos, threads, ws);
        int4_matmul_bn<BATCH>(o_proj.blocks(), attn_out.data(), o_buf.data(), T_HIDDEN, T_HIDDEN, threads, ws);
        for (int i = 0; i < BATCH * T_HIDDEN; ++i) hidden[i] += o_buf[i];

        for (int t = 0; t < BATCH; ++t) {
            rms_norm(hidden + t * T_HIDDEN, post_norm.data(), normed.data() + t * T_HIDDEN, T_HIDDEN);
        }
        int4_matmul_bn<BATCH>(gate_proj.blocks(), normed.data(), gate_buf.data(), T_HIDDEN, T_INTER, threads, ws);
        int4_matmul_bn<BATCH>(up_proj.blocks(), normed.data(), up_buf.data(), T_HIDDEN, T_INTER, threads, ws);
        for (int i = 0; i < BATCH * T_INTER; ++i) {
            float g = gate_buf[i];
            gate_buf[i] = (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * up_buf[i];
        }
        int4_matmul_bn<BATCH>(down_proj.blocks(), gate_buf.data(), mlp_buf.data(), T_INTER, T_HIDDEN, threads, ws);
        for (int i = 0; i < BATCH * T_HIDDEN; ++i) hidden[i] += mlp_buf[i];
    }
};

struct HeadModel {
    MappedFile weights;
    std::vector<float> norm;
    std::vector<float> normed;
    std::vector<float> logits;
    std::vector<int> valid_ids;

    HeadModel(const std::string& dir, const std::string& valid_ids_path)
        : weights(dir + "/lm_head_int4.bin", static_cast<size_t>(T_VOCAB) * (T_HIDDEN / BLOCK) * sizeof(Block)),
          norm(load_f32_vec(dir + "/norm_fp32.bin", T_HIDDEN)),
          normed(SPEC_W * T_HIDDEN),
          logits(SPEC_W * T_VOCAB),
          valid_ids(read_ints(valid_ids_path)) {}

    int argmax_row(int r) const {
        const float* row = logits.data() + static_cast<size_t>(r) * T_VOCAB;
        float best = -INFINITY;
        int best_id = 0;
        for (int id : valid_ids) {
            float v = row[id];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite target logit");
            if (v > best) { best = v; best_id = id; }
        }
        return best_id;
    }

    int predict_b1(const float* hidden, int threads, MatmulWorkspace& ws) {
        rms_norm(hidden, norm.data(), normed.data(), T_HIDDEN);
        int4_matmul_bn<1>(weights.blocks(), normed.data(), logits.data(), T_HIDDEN, T_VOCAB, threads, ws);
        return argmax_row(0);
    }

    // Early-stopping 6-row head: run b4 first (~56ms); run b2 (~30ms) only if rows 0..3 all match.
    void verify_m6_early(
        const float* hidden_6,
        const std::vector<int>& cands,
        int threads,
        MatmulWorkspace& ws,
        int& accepted_out,
        int& next_tok_out,
        bool& ended_out,
        int& head_rows_eval_out
    ) {
        for (int t = 0; t < 4; ++t) {
            rms_norm(hidden_6 + t * T_HIDDEN, norm.data(), normed.data() + t * T_HIDDEN, T_HIDDEN);
        }
        int4_matmul_bn<4>(weights.blocks(), normed.data(), logits.data(), T_HIDDEN, T_VOCAB, threads, ws);
        head_rows_eval_out = 4;

        accepted_out = 0;
        ended_out = false;
        next_tok_out = 0;
        for (int i = 0; i < 4; ++i) {
            int pred = argmax_row(i);
            next_tok_out = pred;
            if (pred != cands[i + 1]) return;
            ++accepted_out;
            if (is_stop(pred)) { ended_out = true; return; }
        }

        // All first 4 proposals matched; evaluate rows 4..5
        for (int t = 0; t < 2; ++t) {
            rms_norm(hidden_6 + (4 + t) * T_HIDDEN, norm.data(), normed.data() + t * T_HIDDEN, T_HIDDEN);
        }
        int4_matmul_bn<2>(weights.blocks(), normed.data(), logits.data(), T_HIDDEN, T_VOCAB, threads, ws);
        head_rows_eval_out = 6;

        for (int i = 4; i < SPEC_W; ++i) {
            int pred = argmax_row(i - 4);
            next_tok_out = pred;
            if (i == SPEC_K || pred != cands[i + 1]) return;
            ++accepted_out;
            if (is_stop(pred)) { ended_out = true; return; }
        }
    }
};

// ---------- 0.5B CPU Draft Engine (MAX_POS = 4096) ----------
struct DraftLayer {
    MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
    std::vector<float> k_cache, v_cache;

    explicit DraftLayer(const std::string& dir)
        : q_proj(dir + "/q_proj.bin", static_cast<size_t>(D_HIDDEN) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          k_proj(dir + "/k_proj.bin", static_cast<size_t>(D_KV_DIM) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          v_proj(dir + "/v_proj.bin", static_cast<size_t>(D_KV_DIM) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          o_proj(dir + "/o_proj.bin", static_cast<size_t>(D_HIDDEN) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          gate_proj(dir + "/gate_proj.bin", static_cast<size_t>(D_INTER) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          up_proj(dir + "/up_proj.bin", static_cast<size_t>(D_INTER) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          down_proj(dir + "/down_proj.bin", static_cast<size_t>(D_HIDDEN) * (D_INTER / BLOCK) * sizeof(Block)),
          input_norm(load_f32_vec(dir + "/input_layernorm_weight.bin", D_HIDDEN)),
          post_norm(load_f32_vec(dir + "/post_attention_layernorm_weight.bin", D_HIDDEN)),
          q_bias(load_f32_vec(dir + "/self_attn_q_proj_bias.bin", D_HIDDEN)),
          k_bias(load_f32_vec(dir + "/self_attn_k_proj_bias.bin", D_KV_DIM)),
          v_bias(load_f32_vec(dir + "/self_attn_v_proj_bias.bin", D_KV_DIM)),
          k_cache(static_cast<size_t>(D_KV_HEADS) * MAX_POS * D_HEAD_DIM, 0.0f),
          v_cache(static_cast<size_t>(D_KV_HEADS) * MAX_POS * D_HEAD_DIM, 0.0f) {}
};

struct DraftEngine {
    MappedFile embed;
    MappedFile lm_head;
    std::vector<float> final_norm;
    std::vector<int> valid_ids;
    std::vector<std::unique_ptr<DraftLayer>> layers;
    std::vector<float> inv_freq;
    MatmulWorkspace ws;
    std::vector<float> normed, q_buf, k_buf, v_buf, attn_out, o_buf, gate_buf, up_buf, mlp_buf, probs, logits;
    int pos = 0;

    DraftEngine(const std::string& model_dir, const std::string& embed_path, const std::string& valid_ids_path)
        : embed(embed_path, static_cast<size_t>(D_VOCAB) * D_HIDDEN * 2),
          lm_head(model_dir + "/lm_head_int4.bin", static_cast<size_t>(D_VOCAB) * (D_HIDDEN / BLOCK) * sizeof(Block)),
          final_norm(load_f32_vec(model_dir + "/norm_fp32.bin", D_HIDDEN)),
          valid_ids(read_ints(valid_ids_path)),
          inv_freq(D_HEAD_DIM / 2),
          ws(4, D_INTER, MAX_POS),
          normed(4 * D_HIDDEN), q_buf(4 * D_HIDDEN), k_buf(4 * D_KV_DIM), v_buf(4 * D_KV_DIM),
          attn_out(4 * D_HIDDEN), o_buf(4 * D_HIDDEN), gate_buf(4 * D_INTER),
          up_buf(4 * D_INTER), mlp_buf(4 * D_HIDDEN), probs(MAX_POS), logits(D_VOCAB) {
        for (int l = 0; l < D_LAYERS; ++l) {
            layers.push_back(std::make_unique<DraftLayer>(model_dir + "/layer_" + std::to_string(l)));
        }
        for (int i = 0; i < D_HEAD_DIM / 2; ++i) {
            inv_freq[i] = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * i) / D_HEAD_DIM);
        }
    }

    void reset() { pos = 0; }
    void rollback(int new_pos) { pos = new_pos; }

    void embed_token(int token, float* out) const {
        const uint16_t* row = embed.u16() + static_cast<size_t>(token) * D_HIDDEN;
        for (int i = 0; i < D_HIDDEN; ++i) out[i] = bf16_to_f32(row[i]);
    }

    void attend_one(DraftLayer& lyr, int pos_t, const float* q_t, float* out_t) {
        const int len = pos_t + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D_HEAD_DIM));
        for (int kh = 0; kh < D_KV_HEADS; ++kh) {
            const float* kc = lyr.k_cache.data() + static_cast<size_t>(kh) * MAX_POS * D_HEAD_DIM;
            const float* vc = lyr.v_cache.data() + static_cast<size_t>(kh) * MAX_POS * D_HEAD_DIM;
            for (int qg = 0; qg < D_Q_PER_KV; ++qg) {
                int qh = kh * D_Q_PER_KV + qg;
                const float* qh_ptr = q_t + qh * D_HEAD_DIM;
                float max_s = -INFINITY;
                for (int p = 0; p < len; ++p) {
                    const float* kp = kc + static_cast<size_t>(p) * D_HEAD_DIM;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int d = 0; d < D_HEAD_DIM; d += 4) {
                        acc = vfmaq_f32(acc, vld1q_f32(kp + d), vld1q_f32(qh_ptr + d));
                    }
                    float s = vaddvq_f32(acc) * scale;
                    probs[p] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int p = 0; p < len; ++p) { float e = std::exp(probs[p] - max_s); probs[p] = e; sum_e += e; }
                float inv_s = 1.0f / sum_e;
                float* oh_ptr = out_t + qh * D_HEAD_DIM;
                std::fill(oh_ptr, oh_ptr + D_HEAD_DIM, 0.0f);
                for (int p = 0; p < len; ++p) {
                    float32x4_t w = vdupq_n_f32(probs[p] * inv_s);
                    const float* vp = vc + static_cast<size_t>(p) * D_HEAD_DIM;
                    for (int d = 0; d < D_HEAD_DIM; d += 4) {
                        vst1q_f32(oh_ptr + d, vfmaq_f32(vld1q_f32(oh_ptr + d), w, vld1q_f32(vp + d)));
                    }
                }
            }
        }
    }

    template <int BATCH>
    void step_bn(float* hidden, int p0, int threads) {
        for (auto& lp : layers) {
            DraftLayer& l = *lp;
            for (int t = 0; t < BATCH; ++t) {
                rms_norm(hidden + t * D_HIDDEN, l.input_norm.data(), normed.data() + t * D_HIDDEN, D_HIDDEN);
            }
            int4_matmul_bn<BATCH>(l.q_proj.blocks(), normed.data(), q_buf.data(), D_HIDDEN, D_HIDDEN, threads, ws);
            int4_matmul_bn<BATCH>(l.k_proj.blocks(), normed.data(), k_buf.data(), D_HIDDEN, D_KV_DIM, threads, ws);
            int4_matmul_bn<BATCH>(l.v_proj.blocks(), normed.data(), v_buf.data(), D_HIDDEN, D_KV_DIM, threads, ws);
            for (int t = 0; t < BATCH; ++t) {
                float* qt = q_buf.data() + t * D_HIDDEN;
                float* kt = k_buf.data() + t * D_KV_DIM;
                float* vt = v_buf.data() + t * D_KV_DIM;
                for (int i = 0; i < D_HIDDEN; ++i) qt[i] += l.q_bias[i];
                for (int i = 0; i < D_KV_DIM; ++i) { kt[i] += l.k_bias[i]; vt[i] += l.v_bias[i]; }
                apply_rope(qt, D_Q_HEADS, D_HEAD_DIM, p0 + t, inv_freq);
                apply_rope(kt, D_KV_HEADS, D_HEAD_DIM, p0 + t, inv_freq);
                for (int kh = 0; kh < D_KV_HEADS; ++kh) {
                    std::memcpy(l.k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (p0 + t)) * D_HEAD_DIM, kt + kh * D_HEAD_DIM, D_HEAD_DIM * sizeof(float));
                    std::memcpy(l.v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (p0 + t)) * D_HEAD_DIM, vt + kh * D_HEAD_DIM, D_HEAD_DIM * sizeof(float));
                }
                attend_one(l, p0 + t, qt, attn_out.data() + t * D_HIDDEN);
            }
            int4_matmul_bn<BATCH>(l.o_proj.blocks(), attn_out.data(), o_buf.data(), D_HIDDEN, D_HIDDEN, threads, ws);
            for (int i = 0; i < BATCH * D_HIDDEN; ++i) hidden[i] += o_buf[i];

            for (int t = 0; t < BATCH; ++t) {
                rms_norm(hidden + t * D_HIDDEN, l.post_norm.data(), normed.data() + t * D_HIDDEN, D_HIDDEN);
            }
            int4_matmul_bn<BATCH>(l.gate_proj.blocks(), normed.data(), gate_buf.data(), D_HIDDEN, D_INTER, threads, ws);
            int4_matmul_bn<BATCH>(l.up_proj.blocks(), normed.data(), up_buf.data(), D_HIDDEN, D_INTER, threads, ws);
            for (int i = 0; i < BATCH * D_INTER; ++i) {
                float g = gate_buf[i];
                gate_buf[i] = (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * up_buf[i];
            }
            int4_matmul_bn<BATCH>(l.down_proj.blocks(), gate_buf.data(), mlp_buf.data(), D_INTER, D_HIDDEN, threads, ws);
            for (int i = 0; i < BATCH * D_HIDDEN; ++i) hidden[i] += mlp_buf[i];
        }
    }

    int predict(const float* hidden, int threads) {
        rms_norm(hidden, final_norm.data(), normed.data(), D_HIDDEN);
        int4_matmul_bn<1>(lm_head.blocks(), normed.data(), logits.data(), D_HIDDEN, D_VOCAB, threads, ws);
        float best = -INFINITY;
        int best_id = 0;
        for (int id : valid_ids) {
            float v = logits[id];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite draft logit");
            if (v > best) { best = v; best_id = id; }
        }
        return best_id;
    }

    int prefill(const std::vector<int>& ids, int threads) {
        reset();
        size_t i = 0;
        std::vector<float> h4(4 * D_HIDDEN);
        while (i + 4 <= ids.size()) {
            for (int t = 0; t < 4; ++t) embed_token(ids[i + t], h4.data() + t * D_HIDDEN);
            step_bn<4>(h4.data(), pos, threads);
            pos += 4;
            i += 4;
        }
        std::vector<float> h1(D_HIDDEN);
        while (i < ids.size()) {
            embed_token(ids[i], h1.data());
            step_bn<1>(h1.data(), pos, threads);
            pos += 1;
            ++i;
            if (i == ids.size()) return predict(h1.data(), threads);
        }
        return predict(h4.data() + 3 * D_HIDDEN, threads);
    }

    int decode(int token, bool cache_only, int threads) {
        if (pos >= MAX_POS) throw std::runtime_error("Draft MAX_POS exceeded");
        std::vector<float> h1(D_HIDDEN);
        embed_token(token, h1.data());
        step_bn<1>(h1.data(), pos, threads);
        pos += 1;
        if (cache_only) return 0;
        return predict(h1.data(), threads);
    }
};

// ---------- NPU Aliased 38-Layer Session ----------
struct DeviceBuffer {
    void* p = nullptr;
    size_t n = 0;

    explicit DeviceBuffer(size_t bytes) : n(bytes) {
        ck(axclrtMalloc(&p, n, AXCL_MEM_MALLOC_HUGE_FIRST), "axclrtMalloc");
    }
    ~DeviceBuffer() {
        if (p) axclrtFree(p);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void zero() { ck(axclrtMemset(p, 0, n), "axclrtMemset"); }
    void put(const void* src, size_t bytes, size_t off = 0) {
        if (off + bytes > n) throw std::runtime_error("put bounds");
        ck(axclrtMemcpy(static_cast<char*>(p) + off, src, bytes, AXCL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }
    void get(void* dst, size_t bytes, size_t off = 0) const {
        if (off + bytes > n) throw std::runtime_error("get bounds");
        ck(axclrtMemcpy(dst, static_cast<const char*>(p) + off, bytes, AXCL_MEMCPY_DEVICE_TO_HOST), "D2H");
    }
};

void d2d_slice(DeviceBuffer& dst, size_t dst_off, const DeviceBuffer& src, size_t src_off, size_t bytes) {
    if (dst_off + bytes > dst.n || src_off + bytes > src.n) throw std::runtime_error("d2d_slice bounds");
    ck(axclrtMemcpy(
           static_cast<char*>(dst.p) + dst_off,
           static_cast<const char*>(src.p) + src_off,
           bytes,
           AXCL_MEMCPY_DEVICE_TO_DEVICE),
       "D2D");
}

struct ModelOwner {
    uint64_t id = 0;
    uint64_t ctx = 0;
    bool loaded = false;
    axclrtEngineIOInfo info = nullptr;
    int32_t num_groups = 0;

    ~ModelOwner() {
        if (info && loaded) axclrtEngineDestroyIOInfo(info);
        if (loaded) axclrtEngineUnload(id);
    }

    void load(const std::string& path) {
        ck(axclrtEngineLoadFromFile(path.c_str(), &id), "LoadFromFile");
        loaded = true;
        ck(axclrtEngineCreateContext(id, &ctx), "CreateContext");
        ck(axclrtEngineGetIOInfo(id, &info), "GetIOInfo");
        ck(axclrtEngineGetShapeGroupsCount(info, &num_groups), "GetShapeGroupsCount");
    }
};

struct AliasedSession {
    const ModelOwner* owner = nullptr;
    uint32_t group = 0;
    axclrtEngineIO io = nullptr;
    std::vector<std::unique_ptr<DeviceBuffer>> owned_in;
    std::vector<std::unique_ptr<DeviceBuffer>> owned_out;
    std::vector<size_t> in_sizes, out_sizes;
    std::unordered_map<std::string, uint32_t> in_map, out_map;

    AliasedSession(
        const ModelOwner& m,
        uint32_t g,
        AliasedSession* kv_source,
        AliasedSession* shared_l0,
        AliasedSession* prev_layer_same_group
    ) : owner(&m), group(g) {
        ck(axclrtEngineCreateIO(owner->info, &io), "CreateIO");
        uint32_t n_in = axclrtEngineGetNumInputs(owner->info);
        owned_in.resize(n_in);
        in_sizes.resize(n_in);
        for (uint32_t i = 0; i < n_in; ++i) {
            const char* cname = axclrtEngineGetInputNameByIndex(owner->info, i);
            size_t sz = axclrtEngineGetInputSizeByIndex(owner->info, group, i);
            if (!cname || !sz) throw std::runtime_error("Invalid NPU input");
            std::string name(cname);
            in_map[name] = i;
            in_sizes[i] = sz;
            if (kv_source && (name == "K_cache" || name == "V_cache")) {
                DeviceBuffer& src = kv_source->in(name);
                if (sz > src.n) throw std::runtime_error("Alias KV overflow");
                ck(axclrtEngineSetInputBufferByIndex(io, i, src.p, sz), "BindAliasKV");
            } else if (shared_l0 && (name == "indices" || name == "mask")) {
                DeviceBuffer& src = shared_l0->in(name);
                if (sz != src.n) throw std::runtime_error("Shared idx/mask size mismatch");
                ck(axclrtEngineSetInputBufferByIndex(io, i, src.p, sz), "BindSharedIdxMask");
            } else if (prev_layer_same_group && name == "input") {
                DeviceBuffer& src = prev_layer_same_group->out("output");
                if (sz != src.n) throw std::runtime_error("Chained input size mismatch");
                ck(axclrtEngineSetInputBufferByIndex(io, i, src.p, sz), "BindChainedInput");
            } else {
                owned_in[i] = std::make_unique<DeviceBuffer>(sz);
                ck(axclrtEngineSetInputBufferByIndex(io, i, owned_in[i]->p, sz), "BindOwnedIn");
            }
        }
        uint32_t n_out = axclrtEngineGetNumOutputs(owner->info);
        owned_out.resize(n_out);
        out_sizes.resize(n_out);
        for (uint32_t i = 0; i < n_out; ++i) {
            const char* cname = axclrtEngineGetOutputNameByIndex(owner->info, i);
            size_t sz = axclrtEngineGetOutputSizeByIndex(owner->info, group, i);
            if (!cname || !sz) throw std::runtime_error("Invalid NPU output");
            std::string name(cname);
            out_map[name] = i;
            out_sizes[i] = sz;
            owned_out[i] = std::make_unique<DeviceBuffer>(sz);
            ck(axclrtEngineSetOutputBufferByIndex(io, i, owned_out[i]->p, sz), "BindOwnedOut");
        }
    }

    ~AliasedSession() { detach(); }
    void detach() {
        if (io) {
            axclrtEngineDestroyIO(io);
            io = nullptr;
        }
    }

    DeviceBuffer& in(const std::string& name) {
        auto& ptr = owned_in[in_map.at(name)];
        if (!ptr) throw std::runtime_error("Unowned input accessed directly: " + name);
        return *ptr;
    }
    DeviceBuffer& out(const std::string& name) { return *owned_out[out_map.at(name)]; }
    size_t in_bytes(const std::string& name) const { return in_sizes[in_map.at(name)]; }
    void run() { ck(axclrtEngineExecute(owner->id, owner->ctx, group, io), "Execute"); }
};

struct Trace {
    std::string run_id;
    std::vector<int> prompt_ids;
    std::vector<int> target_ids;
};

std::vector<Trace> load_traces(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open traces: " + path);
    std::vector<Trace> traces;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream s1(line);
        Trace tr;
        int np = 0, nt = 0;
        if (!(s1 >> tr.run_id >> np >> nt)) throw std::runtime_error("Bad trace header");
        std::string p_line, t_line;
        if (!std::getline(f, p_line) || !std::getline(f, t_line)) throw std::runtime_error("Truncated trace");
        std::istringstream sp(p_line), st(t_line);
        int x;
        while (sp >> x) tr.prompt_ids.push_back(x);
        while (st >> x) tr.target_ids.push_back(x);
        traces.push_back(std::move(tr));
    }
    return traces;
}

class Full14BM6Engine {
public:
    MappedFile emb;
    std::vector<std::unique_ptr<ModelOwner>> npu_owners;
    std::vector<std::vector<std::unique_ptr<AliasedSession>>> npu_groups; // [group][layer]
    std::vector<int> group_caps; // [group]
    std::vector<std::unique_ptr<TailLayer>> cpu_tail; // 10 layers: 38..47
    HeadModel head;
    DraftEngine draft;
    MatmulWorkspace ws;
    int pos = 0;

    Full14BM6Engine(const std::string& npu_dir)
        : emb("models/qwen_coder_14b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin",
              static_cast<size_t>(T_VOCAB) * T_HIDDEN * 2),
          head("models/cpu_head_int4", "benchmarks/m60/valid_ids_14b.txt"),
          draft("models/cpu_draft_05b_int4",
                "models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin",
                "benchmarks/m60/valid_ids_05b.txt"),
          ws(SPEC_W, T_INTER, static_cast<size_t>(SPEC_W) * T_KV_HEADS * T_Q_PER_KV * MAX_POS) {
        for (int l = 38; l <= 41; ++l) {
            cpu_tail.push_back(std::make_unique<TailLayer>(
                "models/cpu_layers_int4_38_41/layer_" + std::to_string(l)));
        }
        for (int l = 42; l <= 47; ++l) {
            cpu_tail.push_back(std::make_unique<TailLayer>(
                "models/cpu_layers_int4/layer_" + std::to_string(l)));
        }

        int cmm0 = query_cmm_mib();
        for (int l = 0; l < T_NPU_LAYERS; ++l) {
            auto mo = std::make_unique<ModelOwner>();
            mo->load(npu_dir + "/qwen2_p" + std::to_string(SPEC_W) + "_l" + std::to_string(l) + "_together.axmodel");
            if (mo->num_groups != 5) {
                throw std::runtime_error("Expected 5 shape groups on layer " + std::to_string(l));
            }
            npu_owners.push_back(std::move(mo));
        }
        int cmm_loaded = query_cmm_mib();

        npu_groups.resize(5);
        for (int g = 0; g < 5; ++g) {
            for (int l = 0; l < T_NPU_LAYERS; ++l) {
                AliasedSession* kv_src = (g >= 2) ? npu_groups[0][l].get() : nullptr;
                AliasedSession* sh_l0 = (l > 0) ? npu_groups[g][0].get() : nullptr;
                AliasedSession* prev_l = (l > 0) ? npu_groups[g][l - 1].get() : nullptr;
                npu_groups[g].push_back(std::make_unique<AliasedSession>(
                    *npu_owners[l], g, kv_src, sh_l0, prev_l));
            }
        }
        const size_t slot_bytes = T_KV_DIM * 2;
        group_caps = {
            static_cast<int>(npu_groups[0][0]->in_bytes("K_cache") / slot_bytes),
            0,
            static_cast<int>(npu_groups[2][0]->in_bytes("K_cache") / slot_bytes),
            static_cast<int>(npu_groups[3][0]->in_bytes("K_cache") / slot_bytes),
            static_cast<int>(npu_groups[4][0]->in_bytes("K_cache") / slot_bytes),
        };
        int cmm_aliased = query_cmm_mib();
        std::cout << "M62_INIT cmm_idle=" << cmm0
                  << " cmm_loaded=" << cmm_loaded
                  << " cmm_aliased=" << cmm_aliased
                  << " caps=[" << group_caps[0] << "," << group_caps[1] << ","
                  << group_caps[2] << "," << group_caps[3] << "," << group_caps[4] << "]\n";
        if (cmm_aliased >= 7040) throw std::runtime_error("CMM exceeded 7040 MiB!");
        reset();
    }

    ~Full14BM6Engine() { detach_all(); }
    void detach_all() {
        for (int g = 4; g >= 0; --g) {
            for (auto& s : npu_groups[g]) if (s) s->detach();
        }
    }

    void reset() {
        pos = 0;
        for (auto& l : cpu_tail) l->reset();
        for (int l = 0; l < T_NPU_LAYERS; ++l) {
            npu_groups[0][l]->in("K_cache").zero();
            npu_groups[0][l]->in("V_cache").zero();
            npu_groups[1][l]->in("K_cache").zero();
            npu_groups[1][l]->in("V_cache").zero();
        }
        draft.reset();
    }

    int pick_m6_group(int p) const {
        if (p == 0) return 1;
        if (p <= group_caps[2]) return 2;
        if (p <= group_caps[3]) return 3;
        if (p <= group_caps[4]) return 4;
        return -1;
    }

    void run_npu_b1(int token, int p, float* out_f32) {
        const size_t slot_bytes = T_KV_DIM * 2;
        uint32_t idx = static_cast<uint32_t>(p);
        std::vector<uint16_t> mask(T_KV_LEN + 1, BF16_MASK_NEG);
        std::fill(mask.begin(), mask.begin() + p, 0);
        mask.back() = 0;
        const uint16_t* row = emb.u16() + static_cast<size_t>(token) * T_HIDDEN;

        auto& g0 = npu_groups[0];
        g0[0]->in("indices").put(&idx, 4);
        g0[0]->in("mask").put(mask.data(), mask.size() * 2);
        g0[0]->in("input").put(row, T_HIDDEN * 2);
        for (int l = 0; l < T_NPU_LAYERS; ++l) {
            g0[l]->run();
            d2d_slice(g0[l]->in("K_cache"), static_cast<size_t>(p) * slot_bytes, g0[l]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(g0[l]->in("V_cache"), static_cast<size_t>(p) * slot_bytes, g0[l]->out("V_cache_out"), 0, slot_bytes);
        }
        std::vector<uint16_t> out_bf16(T_HIDDEN);
        g0.back()->out("output").get(out_bf16.data(), T_HIDDEN * 2);
        for (int i = 0; i < T_HIDDEN; ++i) out_f32[i] = bf16_to_f32(out_bf16[i]);
    }

    void run_npu_b6(int g, const std::vector<int>& tokens, int p, float* out_f32) {
        const int cap = group_caps[g];
        const int stride = cap + SPEC_W;
        std::vector<uint32_t> indices(SPEC_W);
        std::vector<uint16_t> mask(SPEC_W * stride, BF16_MASK_NEG);
        std::vector<uint16_t> inp(SPEC_W * T_HIDDEN, 0);
        for (int r = 0; r < SPEC_W; ++r) {
            indices[r] = static_cast<uint32_t>(p + r);
            if (cap > 0) std::fill(mask.begin() + r * stride, mask.begin() + r * stride + p, 0);
            std::fill(mask.begin() + r * stride + cap, mask.begin() + r * stride + cap + r + 1, 0);
            if (r < static_cast<int>(tokens.size())) {
                const uint16_t* row = emb.u16() + static_cast<size_t>(tokens[r]) * T_HIDDEN;
                std::memcpy(inp.data() + static_cast<size_t>(r) * T_HIDDEN, row, T_HIDDEN * 2);
            }
        }
        auto& grp = npu_groups[g];
        grp[0]->in("indices").put(indices.data(), indices.size() * 4);
        grp[0]->in("mask").put(mask.data(), mask.size() * 2);
        grp[0]->in("input").put(inp.data(), inp.size() * 2);
        for (int l = 0; l < T_NPU_LAYERS; ++l) grp[l]->run();

        std::vector<uint16_t> out_bf16(SPEC_W * T_HIDDEN);
        grp.back()->out("output").get(out_bf16.data(), out_bf16.size() * 2);
        for (size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = bf16_to_f32(out_bf16[i]);
    }

    void commit_npu_b6(int g, int p, int count) {
        const size_t slot_bytes = T_KV_DIM * 2;
        const size_t bytes = static_cast<size_t>(count) * slot_bytes;
        const size_t dst_off = static_cast<size_t>(p) * slot_bytes;
        for (int l = 0; l < T_NPU_LAYERS; ++l) {
            d2d_slice(npu_groups[0][l]->in("K_cache"), dst_off, npu_groups[g][l]->out("K_cache_out"), 0, bytes);
            d2d_slice(npu_groups[0][l]->in("V_cache"), dst_off, npu_groups[g][l]->out("V_cache_out"), 0, bytes);
        }
    }

    // Chunked-6 prefill across the entire 4K context
    int prefill(const std::vector<int>& ids, double& target_ms_out, double& draft_ms_out) {
        reset();
        auto t0 = std::chrono::steady_clock::now();
        size_t i = 0;
        std::vector<float> h6(SPEC_W * T_HIDDEN);
        std::vector<float> h1(T_HIDDEN);
        bool last_was_b6 = false;

        while (i + SPEC_W <= ids.size()) {
            int g = pick_m6_group(pos);
            if (g < 0) break;
            std::vector<int> chunk(ids.begin() + i, ids.begin() + i + SPEC_W);
            run_npu_b6(g, chunk, pos, h6.data());
            commit_npu_b6(g, pos, SPEC_W);
            for (auto& layer : cpu_tail) layer->step_bn<SPEC_W>(h6.data(), pos, 4, ws);
            pos += SPEC_W;
            i += SPEC_W;
            last_was_b6 = true;
        }
        while (i < ids.size()) {
            run_npu_b1(ids[i], pos, h1.data());
            for (auto& layer : cpu_tail) layer->step_bn<1>(h1.data(), pos, 2, ws);
            pos += 1;
            ++i;
            last_was_b6 = false;
        }
        const float* last_h = last_was_b6 ? (h6.data() + (SPEC_W - 1) * T_HIDDEN) : h1.data();
        int pending = head.predict_b1(last_h, 2, ws);
        target_ms_out = ms_since(t0);

        auto td0 = std::chrono::steady_clock::now();
        (void)draft.prefill(ids, 2);
        draft_ms_out = ms_since(td0);
        return pending;
    }

    struct GenStats {
        std::vector<int> tokens;
        double target_prefill_ms = 0.0;
        double draft_prefill_ms = 0.0;
        double decode_ms = 0.0;
        double draft_ms = 0.0;
        double npu_ms = 0.0;
        double commit_ms = 0.0;
        double cpu_tail_ms = 0.0;
        double cpu_head_ms = 0.0;
        int cycles = 0;
        int accepted = 0;
        int proposed = 0;
        int head_rows = 0;
    };

    GenStats generate_speculative(const std::vector<int>& prompt, int limit) {
        GenStats st;
        int pending = prefill(prompt, st.target_prefill_ms, st.draft_prefill_ms);
        int dp = 0;
        bool ready = false;
        std::vector<float> h6(SPEC_W * T_HIDDEN);
        std::vector<float> h1(T_HIDDEN);

        auto t_gen0 = std::chrono::steady_clock::now();
        while (static_cast<int>(st.tokens.size()) < limit && !is_stop(pending) && pos < T_KV_LEN) {
            int g = (pos <= group_caps[4] && pos + SPEC_W <= T_KV_LEN) ? pick_m6_group(pos) : -1;
            if (g < 0 || pending >= D_VOCAB) {
                st.tokens.push_back(pending);
                if (static_cast<int>(st.tokens.size()) >= limit) break;
                auto tn0 = std::chrono::steady_clock::now();
                run_npu_b1(pending, pos, h1.data());
                st.npu_ms += ms_since(tn0);
                auto tt0 = std::chrono::steady_clock::now();
                for (auto& layer : cpu_tail) layer->step_bn<1>(h1.data(), pos, 2, ws);
                st.cpu_tail_ms += ms_since(tt0);
                pos += 1;
                auto th0 = std::chrono::steady_clock::now();
                pending = head.predict_b1(h1.data(), 2, ws);
                st.cpu_head_ms += ms_since(th0);
                continue;
            }

            ++st.cycles;
            const int prefix = pos;
            auto td0 = std::chrono::steady_clock::now();
            if (!ready) dp = draft.decode(pending, false, 2);
            std::vector<int> cands;
            cands.reserve(SPEC_W);
            cands.push_back(pending);
            for (int i = 0; i < SPEC_K; ++i) {
                cands.push_back(dp);
                if (i + 1 < SPEC_K) dp = draft.decode(dp, false, 2);
            }
            st.draft_ms += ms_since(td0);
            st.proposed += SPEC_K;

            auto tn0 = std::chrono::steady_clock::now();
            run_npu_b6(g, cands, pos, h6.data());
            st.npu_ms += ms_since(tn0);

            auto tt0 = std::chrono::steady_clock::now();
            for (auto& layer : cpu_tail) layer->step_bn<SPEC_W>(h6.data(), pos, 4, ws);
            st.cpu_tail_ms += ms_since(tt0);

            int acc = 0, next_tok = 0, hrows = 0;
            bool ended = false;
            auto th0 = std::chrono::steady_clock::now();
            head.verify_m6_early(h6.data(), cands, 4, ws, acc, next_tok, ended, hrows);
            st.cpu_head_ms += ms_since(th0);
            st.head_rows += hrows;
            st.accepted += acc;

            auto tc0 = std::chrono::steady_clock::now();
            commit_npu_b6(g, pos, acc + 1);
            st.commit_ms += ms_since(tc0);
            pos += acc + 1;

            for (int i = 0; i <= acc; ++i) {
                if (!is_stop(cands[i]) && static_cast<int>(st.tokens.size()) < limit) {
                    st.tokens.push_back(cands[i]);
                }
            }
            if (ended || static_cast<int>(st.tokens.size()) >= limit) break;
            pending = next_tok;
            if (is_stop(pending)) break;

            auto td1 = std::chrono::steady_clock::now();
            if (acc == SPEC_K) {
                (void)draft.decode(cands[SPEC_K], true, 2);
                ready = false;
            } else if (pending < D_VOCAB) {
                draft.rollback(prefix + acc + 1);
                dp = draft.decode(pending, false, 2);
                ready = true;
            }
            st.draft_ms += ms_since(td1);
        }
        st.decode_ms = ms_since(t_gen0);
        return st;
    }
};

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("Non-finite diff");
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

int run_self_test_cpu() {
    std::cout << "=== M62 CPU-ONLY SELF-TEST (0 MiB CMM) ===\n";
    MatmulWorkspace ws(SPEC_W, T_INTER, static_cast<size_t>(SPEC_W) * T_KV_HEADS * T_Q_PER_KV * MAX_POS);
    std::vector<std::unique_ptr<TailLayer>> tail;
    for (int l = 38; l <= 41; ++l) {
        tail.push_back(std::make_unique<TailLayer>("models/cpu_layers_int4_38_41/layer_" + std::to_string(l)));
    }
    for (int l = 42; l <= 47; ++l) {
        tail.push_back(std::make_unique<TailLayer>("models/cpu_layers_int4/layer_" + std::to_string(l)));
    }
    HeadModel head("models/cpu_head_int4", "benchmarks/m60/valid_ids_14b.txt");

    std::vector<float> x(SPEC_W * T_HIDDEN);
    for (int t = 0; t < SPEC_W; ++t) {
        for (int i = 0; i < T_HIDDEN; ++i) x[t * T_HIDDEN + i] = 0.25f * std::sin(0.017f * (i + 1) + 0.7f * (t + 1));
    }

    // Check layer 38 step_b6 vs 6x step_b1 at pos=64
    std::vector<float> h1 = x, h6 = x;
    for (int t = 0; t < SPEC_W; ++t) tail[0]->step_bn<1>(h1.data() + t * T_HIDDEN, 64 + t, 4, ws);
    tail[0]->reset();
    tail[0]->step_bn<SPEC_W>(h6.data(), 64, 4, ws);
    float l38_diff = max_abs_diff(h1.data(), h6.data(), h1.size());
    std::cout << "SELF_TEST layer38 b1_vs_b6 max_abs_diff=" << l38_diff << "\n";
    if (l38_diff > 1e-4f) return 2;

    // Check head b4+b2 early-verify consistency vs 6x b1
    std::vector<int> preds_b1(SPEC_W);
    for (int t = 0; t < SPEC_W; ++t) preds_b1[t] = head.predict_b1(x.data() + t * T_HIDDEN, 4, ws);
    std::vector<int> cands = {0, preds_b1[0], preds_b1[1], preds_b1[2], preds_b1[3], preds_b1[4]};
    int acc = 0, next_tok = 0, hrows = 0;
    bool ended = false;
    auto th0 = std::chrono::steady_clock::now();
    head.verify_m6_early(x.data(), cands, 4, ws, acc, next_tok, ended, hrows);
    double head_full6_ms = ms_since(th0);
    std::cout << "SELF_TEST head_m6_early all_match acc=" << acc << " next=" << next_tok
              << " expected=" << preds_b1[5] << " rows=" << hrows << " ms=" << head_full6_ms << "\n";
    if (acc != 5 || next_tok != preds_b1[5] || hrows != 6) return 3;

    // Check early exit at row 1 (cands[2] mismatch)
    cands[2] = preds_b1[1] + 1;
    head.verify_m6_early(x.data(), cands, 4, ws, acc, next_tok, ended, hrows);
    std::cout << "SELF_TEST head_m6_early mismatch1 acc=" << acc << " rows=" << hrows << "\n";
    if (acc != 1 || next_tok != preds_b1[1] || hrows != 4) return 4;

    // Time 10-layer tail b6 at pos=64 and pos=512
    for (int pos : {64, 512}) {
        double ms = 0.0;
        for (int it = -1; it < 3; ++it) {
            std::vector<float> buf = x;
            auto t0 = std::chrono::steady_clock::now();
            for (auto& l : tail) l->step_bn<SPEC_W>(buf.data(), pos, 4, ws);
            double dt = ms_since(t0);
            if (it >= 0) ms += dt;
        }
        std::cout << "CPU_TAIL_10L_b6 pos=" << pos << " ms=" << (ms / 3.0) << "\n";
    }

    // Check 4K DraftEngine on m60b_traces
    DraftEngine draft("models/cpu_draft_05b_int4",
                      "models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin",
                      "benchmarks/m60/valid_ids_05b.txt");
    auto traces = load_traces("benchmarks/m60/m60b_traces.txt");
    double tp = 0.0;
    auto td0 = std::chrono::steady_clock::now();
    int ptok = draft.prefill(traces[0].prompt_ids, 2);
    tp = ms_since(td0);
    std::cout << "DRAFT_4K p1 prefill=" << tp << " ms first_tok=" << ptok
              << " ref_first=" << traces[0].target_ids[0] << "\n";
    std::cout << "SELF_TEST_CPU_PASS\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "--benchmark";
    std::string npu_dir = "models/m62_14b_38l_m6_ctx4096";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test-cpu") mode = "--self-test-cpu";
        else if (a == "--benchmark") mode = "--benchmark";
        else if (a == "--npu-dir" && i + 1 < argc) npu_dir = argv[++i];
    }

    std::cout << std::fixed << std::setprecision(3);
    if (mode == "--self-test-cpu") {
        try {
            return run_self_test_cpu();
        } catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << "\n";
            return 1;
        }
    }

    bool axcl_inited = false, engine_inited = false;
    int rc = 0;
    try {
        ck(axclInit(nullptr), "axclInit");
        axcl_inited = true;
        axclrtDeviceList dl{};
        ck(axclrtGetDeviceList(&dl), "GetDeviceList");
        if (!dl.num) throw std::runtime_error("No AXCL device");
        ck(axclrtSetDevice(dl.devices[0]), "SetDevice");
        ck(axclrtEngineInit(AXCL_VNPU_DISABLE), "EngineInit");
        engine_inited = true;

        {
            Full14BM6Engine engine(npu_dir);
            auto traces = load_traces("benchmarks/m60/m60b_traces.txt");

            long long tot_vis = 0, tot_cycles = 0, tot_acc = 0, tot_prop = 0, tot_hrows = 0;
            double tot_dec_ms = 0.0, tot_tprefill_ms = 0.0, tot_dprefill_ms = 0.0;
            double tot_npu_ms = 0.0, tot_commit_ms = 0.0, tot_tail_ms = 0.0, tot_head_ms = 0.0, tot_draft_ms = 0.0;
            long long tot_prompt_toks = 0;

            for (const auto& tr : traces) {
                auto st = engine.generate_speculative(tr.prompt_ids, 256);
                std::vector<int> ref_vis(tr.target_ids.begin(), tr.target_ids.end() - 1);
                bool exact = (st.tokens == ref_vis);
                double tps = st.tokens.size() * 1000.0 / st.decode_ms;
                double pp_tps = tr.prompt_ids.size() * 1000.0 / (st.target_prefill_ms + st.draft_prefill_ms);
                std::cout << "TRACE " << tr.run_id
                          << " prompt=" << tr.prompt_ids.size()
                          << " vis=" << st.tokens.size()
                          << " exact_42_6=" << (exact ? "YES" : "NO")
                          << " pp_s=" << ((st.target_prefill_ms + st.draft_prefill_ms) / 1000.0)
                          << " (" << pp_tps << " tok/s)"
                          << " dec_s=" << (st.decode_ms / 1000.0)
                          << " dec_tok_s=" << tps
                          << " cycles=" << st.cycles
                          << " acc=" << st.accepted << "/" << st.proposed
                          << " (" << (st.proposed ? 100.0 * st.accepted / st.proposed : 0.0) << "%)\n";
                if (!exact) {
                    std::cout << "  GOT_IDS:";
                    for (int id : st.tokens) std::cout << " " << id;
                    std::cout << "\n";
                }
                tot_vis += static_cast<long long>(st.tokens.size());
                tot_cycles += st.cycles;
                tot_acc += st.accepted;
                tot_prop += st.proposed;
                tot_hrows += st.head_rows;
                tot_dec_ms += st.decode_ms;
                tot_tprefill_ms += st.target_prefill_ms;
                tot_dprefill_ms += st.draft_prefill_ms;
                tot_npu_ms += st.npu_ms;
                tot_commit_ms += st.commit_ms;
                tot_tail_ms += st.cpu_tail_ms;
                tot_head_ms += st.cpu_head_ms;
                tot_draft_ms += st.draft_ms;
                tot_prompt_toks += static_cast<long long>(tr.prompt_ids.size());
            }

            std::cout << "\n=== 5-PROMPT AGGREGATE ===\n";
            std::cout << "TOTAL_PROMPT=" << tot_prompt_toks
                      << " target_prefill_s=" << (tot_tprefill_ms / 1000.0)
                      << " total_prefill_s=" << ((tot_tprefill_ms + tot_dprefill_ms) / 1000.0)
                      << " pp_tok_s=" << (tot_prompt_toks * 1000.0 / (tot_tprefill_ms + tot_dprefill_ms)) << "\n";
            std::cout << "TOTAL_VIS=" << tot_vis
                      << " dec_s=" << (tot_dec_ms / 1000.0)
                      << " DEC_TOK_S=" << (tot_vis * 1000.0 / tot_dec_ms)
                      << " cycles=" << tot_cycles
                      << " vis/cyc=" << (static_cast<double>(tot_vis) / tot_cycles)
                      << " acc=" << tot_acc << "/" << tot_prop
                      << " (" << (100.0 * tot_acc / tot_prop) << "%)\n";
            std::cout << "AVG_CYCLE_MS total=" << (tot_dec_ms / tot_cycles)
                      << " npu=" << (tot_npu_ms / tot_cycles)
                      << " commit=" << (tot_commit_ms / tot_cycles)
                      << " tail=" << (tot_tail_ms / tot_cycles)
                      << " head=" << (tot_head_ms / tot_cycles)
                      << " (avg_rows=" << (static_cast<double>(tot_hrows) / tot_cycles) << ")"
                      << " draft=" << (tot_draft_ms / tot_cycles) << "\n";

            // Reset reproducibility on p1
            auto r1 = engine.generate_speculative(traces[0].prompt_ids, 256);
            auto r2 = engine.generate_speculative(traces[0].prompt_ids, 256);
            std::cout << "RESET_REPRO=" << (r1.tokens == r2.tokens ? "PASS" : "FAIL") << "\n";

            // Long prompt tests: ~512 tokens and ~1500 tokens (built by repeating a realistic coding context + question)
            for (int target_plen : {512, 1500}) {
                std::vector<int> long_p = traces[4].prompt_ids; // 43-tok LRU cache prompt base
                // Insert repeating code context tokens before the final assistant header (last 3 tokens of prompt)
                std::vector<int> body(traces[4].target_ids.begin(), traces[4].target_ids.end() - 1);
                std::vector<int> prefix(traces[4].prompt_ids.begin(), traces[4].prompt_ids.end() - 3);
                std::vector<int> suffix(traces[4].prompt_ids.end() - 3, traces[4].prompt_ids.end());
                std::vector<int> lp = prefix;
                while (static_cast<int>(lp.size() + suffix.size()) < target_plen) {
                    for (int t : body) {
                        if (static_cast<int>(lp.size() + suffix.size()) >= target_plen) break;
                        lp.push_back(t);
                    }
                }
                lp.insert(lp.end(), suffix.begin(), suffix.end());
                auto lst = engine.generate_speculative(lp, 96);
                std::cout << "LONG_CTX prompt=" << lp.size()
                          << " pp_s=" << ((lst.target_prefill_ms + lst.draft_prefill_ms) / 1000.0)
                          << " pp_tok_s=" << (lp.size() * 1000.0 / (lst.target_prefill_ms + lst.draft_prefill_ms))
                          << " vis=" << lst.tokens.size()
                          << " dec_s=" << (lst.decode_ms / 1000.0)
                          << " dec_tok_s=" << (lst.tokens.size() * 1000.0 / lst.decode_ms)
                          << " acc=" << lst.accepted << "/" << lst.proposed
                          << " (" << (lst.proposed ? 100.0 * lst.accepted / lst.proposed : 0.0) << "%)\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        rc = 1;
    }
    if (engine_inited) axclrtEngineFinalize();
    if (axcl_inited) axclFinalize();
    return rc;
}

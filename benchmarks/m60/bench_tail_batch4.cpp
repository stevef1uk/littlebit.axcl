#include <arm_neon.h>
#include <omp.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int LAYERS_START = 42;
constexpr int LAYERS_END = 48;
constexpr int NUM_TAIL_LAYERS = LAYERS_END - LAYERS_START; // 6
constexpr int HIDDEN = 5120;
constexpr int INTERMEDIATE = 13824;
constexpr int Q_HEADS = 40;
constexpr int KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int KV_DIM = KV_HEADS * HEAD_DIM; // 1024
constexpr int Q_PER_KV = Q_HEADS / KV_HEADS; // 5
constexpr int VOCAB = 152064;
constexpr int BLOCK = 32;
constexpr float EPSILON = 1e-6f;
constexpr float ROPE_THETA = 1000000.0f;
constexpr int MAX_POS = 1023;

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
            throw std::runtime_error(
                path + ": expected " + std::to_string(expected_bytes) +
                " bytes, got " + std::to_string(size));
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
    MappedFile(MappedFile&& o) noexcept : data(o.data), size(o.size) {
        o.data = nullptr;
        o.size = 0;
    }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) {
            if (data) munmap(const_cast<uint8_t*>(data), size);
            data = o.data;
            size = o.size;
            o.data = nullptr;
            o.size = 0;
        }
        return *this;
    }

    const Block* blocks() const { return reinterpret_cast<const Block*>(data); }
};

std::vector<float> load_f32_vec(const std::string& path, size_t expected_len) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open f32: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    if (sz != expected_len * sizeof(float)) {
        throw std::runtime_error(path + ": unexpected f32 size " + std::to_string(sz));
    }
    f.seekg(0);
    std::vector<float> v(expected_len);
    if (!f.read(reinterpret_cast<char*>(v.data()), sz)) {
        throw std::runtime_error("Failed reading: " + path);
    }
    return v;
}

inline void rms_norm(const float* x, const float* w, float* out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + EPSILON);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline void quantize_row(
    const float* input, int8_t* q_out, float* scales_out, int in_features
) {
    const int blocks = in_features / BLOCK;
    for (int b = 0; b < blocks; ++b) {
        const float* in_b = input + b * BLOCK;
        float maximum = 0.0f;
        for (int j = 0; j < BLOCK; ++j) {
            maximum = std::max(maximum, std::abs(in_b[j]));
        }
        float scale = std::max(maximum / 127.0f, 1e-12f);
        scales_out[b] = scale;
        float inv_scale = 1.0f / scale;
        for (int j = 0; j < BLOCK; ++j) {
            int q = static_cast<int>(std::nearbyint(in_b[j] * inv_scale));
            // Match exact division rounding of cpu_matvec_int4.cpp if needed,
            // wait: let's use in_b[j] / scale for bit-exact match with control!
            (void)inv_scale;
            q = static_cast<int>(std::nearbyint(in_b[j] / scale));
            q_out[b * BLOCK + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

struct MatmulWorkspace {
    std::vector<int8_t> qx;
    std::vector<float> scales;

    explicit MatmulWorkspace(int max_batch, int max_in)
        : qx(static_cast<size_t>(max_batch) * max_in),
          scales(static_cast<size_t>(max_batch) * (max_in / BLOCK)) {}
};

void int4_matvec_b1(
    const Block* weights,
    const float* input,
    float* output,
    int in_features,
    int out_features,
    int threads,
    MatmulWorkspace& ws
) {
    const int blocks = in_features / BLOCK;
    int8_t* x = ws.qx.data();
    float* scales = ws.scales.data();
    quantize_row(input, x, scales, in_features);

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int row = 0; row < out_features; ++row) {
        float sum = 0.0f;
        const Block* w = weights + static_cast<size_t>(row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            uint8x16_t packed = vld1q_u8(w[b].q);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), offset);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
            const int8_t* a = x + b * BLOCK;
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, lo, vld1q_s8(a));
            acc = vdotq_s32(acc, hi, vld1q_s8(a + 16));
            sum += static_cast<float>(vaddvq_s32(acc)) * w[b].scale * scales[b];
        }
        output[row] = sum;
    }
}

void int4_matmul_b4(
    const Block* weights,
    const float* inputs, // [4, in_features]
    float* outputs,      // [4, out_features]
    int in_features,
    int out_features,
    int threads,
    MatmulWorkspace& ws
) {
    const int blocks = in_features / BLOCK;
    for (int t = 0; t < 4; ++t) {
        quantize_row(
            inputs + static_cast<size_t>(t) * in_features,
            ws.qx.data() + static_cast<size_t>(t) * in_features,
            ws.scales.data() + static_cast<size_t>(t) * blocks,
            in_features
        );
    }

    const int8_t* x0 = ws.qx.data();
    const int8_t* x1 = x0 + in_features;
    const int8_t* x2 = x1 + in_features;
    const int8_t* x3 = x2 + in_features;
    const float* s0 = ws.scales.data();
    const float* s1 = s0 + blocks;
    const float* s2 = s1 + blocks;
    const float* s3 = s2 + blocks;

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int row = 0; row < out_features; ++row) {
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const Block* w = weights + static_cast<size_t>(row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            uint8x16_t packed = vld1q_u8(w[b].q);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), offset);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
            const float ws_b = w[b].scale;
            const int off = b * BLOCK;

            int32x4_t acc0 = vdupq_n_s32(0);
            acc0 = vdotq_s32(acc0, lo, vld1q_s8(x0 + off));
            acc0 = vdotq_s32(acc0, hi, vld1q_s8(x0 + off + 16));
            sum0 += static_cast<float>(vaddvq_s32(acc0)) * ws_b * s0[b];

            int32x4_t acc1 = vdupq_n_s32(0);
            acc1 = vdotq_s32(acc1, lo, vld1q_s8(x1 + off));
            acc1 = vdotq_s32(acc1, hi, vld1q_s8(x1 + off + 16));
            sum1 += static_cast<float>(vaddvq_s32(acc1)) * ws_b * s1[b];

            int32x4_t acc2 = vdupq_n_s32(0);
            acc2 = vdotq_s32(acc2, lo, vld1q_s8(x2 + off));
            acc2 = vdotq_s32(acc2, hi, vld1q_s8(x2 + off + 16));
            sum2 += static_cast<float>(vaddvq_s32(acc2)) * ws_b * s2[b];

            int32x4_t acc3 = vdupq_n_s32(0);
            acc3 = vdotq_s32(acc3, lo, vld1q_s8(x3 + off));
            acc3 = vdotq_s32(acc3, hi, vld1q_s8(x3 + off + 16));
            sum3 += static_cast<float>(vaddvq_s32(acc3)) * ws_b * s3[b];
        }
        outputs[0 * static_cast<size_t>(out_features) + row] = sum0;
        outputs[1 * static_cast<size_t>(out_features) + row] = sum1;
        outputs[2 * static_cast<size_t>(out_features) + row] = sum2;
        outputs[3 * static_cast<size_t>(out_features) + row] = sum3;
    }
}

struct TailLayer {
    int layer_idx = 0;
    MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
    std::vector<float> inv_freq;
    std::vector<float> k_cache; // [KV_HEADS, MAX_POS, HEAD_DIM]
    std::vector<float> v_cache;

    // Reusable per-step scratch buffers (up to batch 4)
    std::vector<float> normed, q_buf, k_buf, v_buf, attn_out, o_buf, gate_buf, up_buf, mlp_buf, probs;

    explicit TailLayer(const std::string& dir, int idx)
        : layer_idx(idx),
          q_proj(dir + "/q_proj.bin", static_cast<size_t>(HIDDEN) * (HIDDEN / BLOCK) * sizeof(Block)),
          k_proj(dir + "/k_proj.bin", static_cast<size_t>(KV_DIM) * (HIDDEN / BLOCK) * sizeof(Block)),
          v_proj(dir + "/v_proj.bin", static_cast<size_t>(KV_DIM) * (HIDDEN / BLOCK) * sizeof(Block)),
          o_proj(dir + "/o_proj.bin", static_cast<size_t>(HIDDEN) * (HIDDEN / BLOCK) * sizeof(Block)),
          gate_proj(dir + "/gate_proj.bin", static_cast<size_t>(INTERMEDIATE) * (HIDDEN / BLOCK) * sizeof(Block)),
          up_proj(dir + "/up_proj.bin", static_cast<size_t>(INTERMEDIATE) * (HIDDEN / BLOCK) * sizeof(Block)),
          down_proj(dir + "/down_proj.bin", static_cast<size_t>(HIDDEN) * (INTERMEDIATE / BLOCK) * sizeof(Block)),
          input_norm(load_f32_vec(dir + "/input_layernorm_weight.bin", HIDDEN)),
          post_norm(load_f32_vec(dir + "/post_attention_layernorm_weight.bin", HIDDEN)),
          q_bias(load_f32_vec(dir + "/self_attn_q_proj_bias.bin", HIDDEN)),
          k_bias(load_f32_vec(dir + "/self_attn_k_proj_bias.bin", KV_DIM)),
          v_bias(load_f32_vec(dir + "/self_attn_v_proj_bias.bin", KV_DIM)),
          inv_freq(HEAD_DIM / 2),
          k_cache(static_cast<size_t>(KV_HEADS) * MAX_POS * HEAD_DIM, 0.0f),
          v_cache(static_cast<size_t>(KV_HEADS) * MAX_POS * HEAD_DIM, 0.0f),
          normed(4 * HIDDEN),
          q_buf(4 * HIDDEN),
          k_buf(4 * KV_DIM),
          v_buf(4 * KV_DIM),
          attn_out(4 * HIDDEN),
          o_buf(4 * HIDDEN),
          gate_buf(4 * INTERMEDIATE),
          up_buf(4 * INTERMEDIATE),
          mlp_buf(4 * HIDDEN),
          probs(MAX_POS) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            inv_freq[i] = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * i) / HEAD_DIM);
        }
    }

    void apply_rope(float* vec, int num_heads, int pos) const {
        const int half = HEAD_DIM / 2;
        for (int i = 0; i < half; ++i) {
            float angle = static_cast<float>(pos) * inv_freq[i];
            float c = std::cos(angle);
            float s = std::sin(angle);
            for (int h = 0; h < num_heads; ++h) {
                float* hd = vec + h * HEAD_DIM;
                float f = hd[i];
                float sec = hd[i + half];
                hd[i] = f * c - sec * s;
                hd[i + half] = f * s + sec * c;
            }
        }
    }

    void attend_one(int t, int pos_t, const float* q_t, float* out_t) {
        const int len = pos_t + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        (void)t;
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            const float* kc = k_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
            const float* vc = v_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
            for (int qg = 0; qg < Q_PER_KV; ++qg) {
                int qh = kh * Q_PER_KV + qg;
                const float* qh_ptr = q_t + qh * HEAD_DIM;
                float max_score = -INFINITY;
                for (int p = 0; p < len; ++p) {
                    const float* kp = kc + p * HEAD_DIM;
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qh_ptr[d] * kp[d];
                    float s = dot * scale;
                    probs[p] = s;
                    if (s > max_score) max_score = s;
                }
                float sum_exp = 0.0f;
                for (int p = 0; p < len; ++p) {
                    float e = std::exp(probs[p] - max_score);
                    probs[p] = e;
                    sum_exp += e;
                }
                float inv_sum = 1.0f / sum_exp;
                float* oh_ptr = out_t + qh * HEAD_DIM;
                std::fill(oh_ptr, oh_ptr + HEAD_DIM, 0.0f);
                for (int p = 0; p < len; ++p) {
                    float w = probs[p] * inv_sum;
                    const float* vp = vc + p * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) oh_ptr[d] += w * vp[d];
                }
            }
        }
    }

    void step_b1(float* hidden, int pos, int threads, MatmulWorkspace& ws) {
        rms_norm(hidden, input_norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(q_proj.blocks(), normed.data(), q_buf.data(), HIDDEN, HIDDEN, threads, ws);
        int4_matvec_b1(k_proj.blocks(), normed.data(), k_buf.data(), HIDDEN, KV_DIM, threads, ws);
        int4_matvec_b1(v_proj.blocks(), normed.data(), v_buf.data(), HIDDEN, KV_DIM, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) q_buf[i] += q_bias[i];
        for (int i = 0; i < KV_DIM; ++i) {
            k_buf[i] += k_bias[i];
            v_buf[i] += v_bias[i];
        }
        apply_rope(q_buf.data(), Q_HEADS, pos);
        apply_rope(k_buf.data(), KV_HEADS, pos);
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            std::memcpy(
                k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + pos) * HEAD_DIM,
                k_buf.data() + kh * HEAD_DIM,
                HEAD_DIM * sizeof(float)
            );
            std::memcpy(
                v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + pos) * HEAD_DIM,
                v_buf.data() + kh * HEAD_DIM,
                HEAD_DIM * sizeof(float)
            );
        }
        attend_one(0, pos, q_buf.data(), attn_out.data());
        int4_matvec_b1(o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) hidden[i] += o_buf[i];

        rms_norm(hidden, post_norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        int4_matvec_b1(up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        for (int i = 0; i < INTERMEDIATE; ++i) {
            float g = gate_buf[i];
            float cg = std::clamp(g, -80.0f, 80.0f);
            float silu = g / (1.0f + std::exp(-cg));
            gate_buf[i] = silu * up_buf[i];
        }
        int4_matvec_b1(down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) hidden[i] += mlp_buf[i];
    }

    void step_b4(float* hidden, int pos, int threads, MatmulWorkspace& ws) {
        for (int t = 0; t < 4; ++t) {
            rms_norm(hidden + t * HIDDEN, input_norm.data(), normed.data() + t * HIDDEN, HIDDEN);
        }
        int4_matmul_b4(q_proj.blocks(), normed.data(), q_buf.data(), HIDDEN, HIDDEN, threads, ws);
        int4_matmul_b4(k_proj.blocks(), normed.data(), k_buf.data(), HIDDEN, KV_DIM, threads, ws);
        int4_matmul_b4(v_proj.blocks(), normed.data(), v_buf.data(), HIDDEN, KV_DIM, threads, ws);
        for (int t = 0; t < 4; ++t) {
            float* qt = q_buf.data() + t * HIDDEN;
            float* kt = k_buf.data() + t * KV_DIM;
            float* vt = v_buf.data() + t * KV_DIM;
            for (int i = 0; i < HIDDEN; ++i) qt[i] += q_bias[i];
            for (int i = 0; i < KV_DIM; ++i) {
                kt[i] += k_bias[i];
                vt[i] += v_bias[i];
            }
            apply_rope(qt, Q_HEADS, pos + t);
            apply_rope(kt, KV_HEADS, pos + t);
            for (int kh = 0; kh < KV_HEADS; ++kh) {
                std::memcpy(
                    k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (pos + t)) * HEAD_DIM,
                    kt + kh * HEAD_DIM,
                    HEAD_DIM * sizeof(float)
                );
                std::memcpy(
                    v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (pos + t)) * HEAD_DIM,
                    vt + kh * HEAD_DIM,
                    HEAD_DIM * sizeof(float)
                );
            }
            attend_one(t, pos + t, qt, attn_out.data() + t * HIDDEN);
        }
        int4_matmul_b4(o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
        for (int i = 0; i < 4 * HIDDEN; ++i) hidden[i] += o_buf[i];

        for (int t = 0; t < 4; ++t) {
            rms_norm(hidden + t * HIDDEN, post_norm.data(), normed.data() + t * HIDDEN, HIDDEN);
        }
        int4_matmul_b4(gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        int4_matmul_b4(up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        for (int i = 0; i < 4 * INTERMEDIATE; ++i) {
            float g = gate_buf[i];
            float cg = std::clamp(g, -80.0f, 80.0f);
            float silu = g / (1.0f + std::exp(-cg));
            gate_buf[i] = silu * up_buf[i];
        }
        int4_matmul_b4(down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
        for (int i = 0; i < 4 * HIDDEN; ++i) hidden[i] += mlp_buf[i];
    }

    void seed_kv(int pos) {
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            for (int p = 0; p < pos; ++p) {
                float* kp = k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + p) * HEAD_DIM;
                float* vp = v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + p) * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    kp[d] = 0.05f * std::sin(0.01f * (p + 1) + 0.1f * (kh + 1) + 0.03f * d);
                    vp[d] = 0.05f * std::cos(0.01f * (p + 1) + 0.1f * (kh + 1) + 0.03f * d);
                }
            }
        }
    }
};

struct HeadModel {
    MappedFile weights;
    std::vector<float> norm;
    std::vector<float> normed;

    explicit HeadModel(const std::string& dir)
        : weights(dir + "/lm_head_int4.bin", static_cast<size_t>(VOCAB) * (HIDDEN / BLOCK) * sizeof(Block)),
          norm(load_f32_vec(dir + "/norm_fp32.bin", HIDDEN)),
          normed(4 * HIDDEN) {}

    void run_b1(const float* hidden, float* logits, int threads, MatmulWorkspace& ws) {
        rms_norm(hidden, norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(weights.blocks(), normed.data(), logits, HIDDEN, VOCAB, threads, ws);
    }

    void run_b4(const float* hidden, float* logits, int threads, MatmulWorkspace& ws) {
        for (int t = 0; t < 4; ++t) {
            rms_norm(hidden + t * HIDDEN, norm.data(), normed.data() + t * HIDDEN, HIDDEN);
        }
        int4_matmul_b4(weights.blocks(), normed.data(), logits, HIDDEN, VOCAB, threads, ws);
    }
};

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::abs(a[i] - b[i]);
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            throw std::runtime_error("Non-finite value detected in diff");
        }
        if (d > m) m = d;
    }
    return m;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main() {
    try {
        std::vector<std::unique_ptr<TailLayer>> layers;
        for (int l = LAYERS_START; l < LAYERS_END; ++l) {
            layers.push_back(std::make_unique<TailLayer>(
                "models/cpu_layers_int4/layer_" + std::to_string(l), l));
        }
        HeadModel head("models/cpu_head_int4");
        MatmulWorkspace ws(4, INTERMEDIATE);

        // Deterministic 4-token test inputs
        std::vector<float> x_init(4 * HIDDEN);
        for (int t = 0; t < 4; ++t) {
            for (int i = 0; i < HIDDEN; ++i) {
                x_init[t * HIDDEN + i] = 0.25f * std::sin(0.017f * (i + 1) + 0.7f * (t + 1));
            }
        }

        // Self-test 1: single projection
        {
            std::vector<float> out_b1(4 * HIDDEN), out_b4(4 * HIDDEN);
            for (int t = 0; t < 4; ++t) {
                int4_matvec_b1(layers[0]->q_proj.blocks(), x_init.data() + t * HIDDEN,
                               out_b1.data() + t * HIDDEN, HIDDEN, HIDDEN, 2, ws);
            }
            int4_matmul_b4(layers[0]->q_proj.blocks(), x_init.data(), out_b4.data(),
                           HIDDEN, HIDDEN, 2, ws);
            float diff = max_abs_diff(out_b1.data(), out_b4.data(), out_b1.size());
            std::cout << "SELF_TEST projection max_abs_diff=" << diff << "\n";
            if (diff > 1e-5f) return 2;
        }

        // Self-test 2: full layer 42 step at pos=64
        {
            const int pos = 64;
            std::vector<float> h1 = x_init, h4 = x_init;
            layers[0]->seed_kv(pos);
            for (int t = 0; t < 4; ++t) {
                layers[0]->step_b1(h1.data() + t * HIDDEN, pos + t, 2, ws);
            }
            layers[0]->seed_kv(pos);
            layers[0]->step_b4(h4.data(), pos, 2, ws);
            float diff = max_abs_diff(h1.data(), h4.data(), h1.size());
            std::cout << "SELF_TEST layer42 max_abs_diff=" << diff << "\n";
            if (diff > 1e-5f) return 3;
        }

        // Self-test 3: head
        {
            std::vector<float> l1(4 * VOCAB), l4(4 * VOCAB);
            for (int t = 0; t < 4; ++t) {
                head.run_b1(x_init.data() + t * HIDDEN, l1.data() + t * VOCAB, 2, ws);
            }
            head.run_b4(x_init.data(), l4.data(), 2, ws);
            float diff = max_abs_diff(l1.data(), l4.data(), l1.size());
            std::cout << "SELF_TEST head max_abs_diff=" << diff << "\n";
            if (diff > 1e-5f) return 4;
        }

        std::cout << std::fixed << std::setprecision(3);

        for (int threads : {2, 4}) {
            std::cout << "\n=== Threads=" << threads << " ===\n";
            for (int pos : {64, 512}) {
                // Warmup + 5 timed iterations: 6 layers batch=1 (per 1 token and 4 sequential tokens)
                auto bench_b1 = [&](int iters) {
                    double total = 0.0;
                    for (int it = -1; it < iters; ++it) {
                        for (auto& l : layers) l->seed_kv(pos);
                        std::vector<float> h = x_init;
                        auto t0 = std::chrono::steady_clock::now();
                        for (int t = 0; t < 4; ++t) {
                            for (auto& l : layers) {
                                l->step_b1(h.data() + t * HIDDEN, pos + t, threads, ws);
                            }
                        }
                        double dt = ms_since(t0);
                        if (it >= 0) total += dt;
                    }
                    return total / iters; // ms for 4 sequential tokens
                };

                auto bench_b4 = [&](int iters) {
                    double total = 0.0;
                    for (int it = -1; it < iters; ++it) {
                        for (auto& l : layers) l->seed_kv(pos);
                        std::vector<float> h = x_init;
                        auto t0 = std::chrono::steady_clock::now();
                        for (auto& l : layers) {
                            l->step_b4(h.data(), pos, threads, ws);
                        }
                        double dt = ms_since(t0);
                        if (it >= 0) total += dt;
                    }
                    return total / iters; // ms for batch=4
                };

                double b1_4tok_ms = bench_b1(5);
                double b1_1tok_ms = b1_4tok_ms / 4.0;
                double b4_4tok_ms = bench_b4(5);
                double b4_per_tok_ms = b4_4tok_ms / 4.0;
                std::cout << "Tail6 pos=" << pos
                          << ": b1_1tok=" << b1_1tok_ms << " ms (4seq=" << b1_4tok_ms << " ms)"
                          << ", b4_total=" << b4_4tok_ms << " ms (" << b4_per_tok_ms << " ms/tok)"
                          << ", speedup=" << (b1_4tok_ms / b4_4tok_ms) << "x\n";

                if (pos == 64) {
                    std::cout << "  Extrapolated b4_total (linear by layer count):";
                    for (int nl : {6, 8, 10, 14}) {
                        std::cout << " " << nl << "L=" << (b4_4tok_ms * nl / 6.0) << "ms";
                    }
                    std::cout << "\n";
                }
            }

            // Head benchmark
            std::vector<float> logits(4 * VOCAB);
            double head_b1_ms = 0.0;
            for (int it = -1; it < 5; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                head.run_b1(x_init.data(), logits.data(), threads, ws);
                double dt = ms_since(t0);
                if (it >= 0) head_b1_ms += dt;
            }
            head_b1_ms /= 5.0;

            double head_b4_ms = 0.0;
            for (int it = -1; it < 5; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                head.run_b4(x_init.data(), logits.data(), threads, ws);
                double dt = ms_since(t0);
                if (it >= 0) head_b4_ms += dt;
            }
            head_b4_ms /= 5.0;

            std::cout << "Head: b1=" << head_b1_ms << " ms/tok (4seq=" << (4.0 * head_b1_ms) << " ms)"
                      << ", b4_total=" << head_b4_ms << " ms (" << (head_b4_ms / 4.0) << " ms/tok)"
                      << ", speedup=" << ((4.0 * head_b1_ms) / head_b4_ms) << "x\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

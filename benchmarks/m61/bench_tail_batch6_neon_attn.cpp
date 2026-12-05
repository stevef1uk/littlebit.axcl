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
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int B = 6;
constexpr int LAYERS_START = 42;
constexpr int LAYERS_END = 48;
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
constexpr int MAX_POS = 4096;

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
            throw std::runtime_error(path + ": size mismatch");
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
    std::vector<float> attn_scores; // B * KV_HEADS * Q_PER_KV * MAX_POS

    explicit MatmulWorkspace(int max_batch, int max_in)
        : qx(static_cast<size_t>(max_batch) * max_in),
          scales(static_cast<size_t>(max_batch) * (max_in / BLOCK)),
          attn_scores(static_cast<size_t>(max_batch) * KV_HEADS * Q_PER_KV * MAX_POS) {}
};

void int4_matvec_b1(
    const Block* weights, const float* input, float* output,
    int in_features, int out_features, int threads, MatmulWorkspace& ws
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

void int4_matmul_b6(
    const Block* weights, const float* inputs, float* outputs,
    int in_features, int out_features, int threads, MatmulWorkspace& ws
) {
    const int blocks = in_features / BLOCK;
    for (int t = 0; t < B; ++t) {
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
    const int8_t* x4 = x3 + in_features;
    const int8_t* x5 = x4 + in_features;
    const float* s0 = ws.scales.data();
    const float* s1 = s0 + blocks;
    const float* s2 = s1 + blocks;
    const float* s3 = s2 + blocks;
    const float* s4 = s3 + blocks;
    const float* s5 = s4 + blocks;

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int row = 0; row < out_features; ++row) {
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, sum4 = 0.0f, sum5 = 0.0f;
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

            int32x4_t acc4 = vdupq_n_s32(0);
            acc4 = vdotq_s32(acc4, lo, vld1q_s8(x4 + off));
            acc4 = vdotq_s32(acc4, hi, vld1q_s8(x4 + off + 16));
            sum4 += static_cast<float>(vaddvq_s32(acc4)) * ws_b * s4[b];

            int32x4_t acc5 = vdupq_n_s32(0);
            acc5 = vdotq_s32(acc5, lo, vld1q_s8(x5 + off));
            acc5 = vdotq_s32(acc5, hi, vld1q_s8(x5 + off + 16));
            sum5 += static_cast<float>(vaddvq_s32(acc5)) * ws_b * s5[b];
        }
        outputs[0 * static_cast<size_t>(out_features) + row] = sum0;
        outputs[1 * static_cast<size_t>(out_features) + row] = sum1;
        outputs[2 * static_cast<size_t>(out_features) + row] = sum2;
        outputs[3 * static_cast<size_t>(out_features) + row] = sum3;
        outputs[4 * static_cast<size_t>(out_features) + row] = sum4;
        outputs[5 * static_cast<size_t>(out_features) + row] = sum5;
    }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct TailLayer {
    MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
    std::vector<float> inv_freq, k_cache, v_cache;
    std::vector<float> normed, q_buf, k_buf, v_buf, attn_out, o_buf, gate_buf, up_buf, mlp_buf;

    explicit TailLayer(const std::string& dir)
        : q_proj(dir + "/q_proj.bin", static_cast<size_t>(HIDDEN) * (HIDDEN / BLOCK) * sizeof(Block)),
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
          normed(B * HIDDEN), q_buf(B * HIDDEN), k_buf(B * KV_DIM), v_buf(B * KV_DIM),
          attn_out(B * HIDDEN), o_buf(B * HIDDEN), gate_buf(B * INTERMEDIATE),
          up_buf(B * INTERMEDIATE), mlp_buf(B * HIDDEN) {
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

    void attend_one_neon(int pos_t, const float* q_t, float* out_t, MatmulWorkspace& ws) {
        const int len = pos_t + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            const float* kc = k_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
            const float* vc = v_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
            const float* qt = q_t + kh * Q_PER_KV * HEAD_DIM;
            float* out_kh = out_t + kh * Q_PER_KV * HEAD_DIM;
            float* s_base = ws.attn_scores.data() + static_cast<size_t>(kh) * Q_PER_KV * MAX_POS;

            const float* q0 = qt + 0 * HEAD_DIM;
            const float* q1 = qt + 1 * HEAD_DIM;
            const float* q2 = qt + 2 * HEAD_DIM;
            const float* q3 = qt + 3 * HEAD_DIM;
            const float* q4 = qt + 4 * HEAD_DIM;

            float max_s[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int p = 0; p < len; ++p) {
                const float* kp = kc + static_cast<size_t>(p) * HEAD_DIM;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f), a4 = vdupq_n_f32(0.0f);
                for (int d = 0; d < HEAD_DIM; d += 4) {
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
            for (int qg = 0; qg < Q_PER_KV; ++qg) {
                float* row = s_base + qg * MAX_POS;
                float m = max_s[qg], sum_e = 0.0f;
                for (int p = 0; p < len; ++p) { float e = std::exp(row[p] - m); row[p] = e; sum_e += e; }
                float inv_sum = 1.0f / sum_e;
                for (int p = 0; p < len; ++p) row[p] *= inv_sum;
            }
            float* o0 = out_kh + 0 * HEAD_DIM;
            float* o1 = out_kh + 1 * HEAD_DIM;
            float* o2 = out_kh + 2 * HEAD_DIM;
            float* o3 = out_kh + 3 * HEAD_DIM;
            float* o4 = out_kh + 4 * HEAD_DIM;
            std::fill(out_kh, out_kh + Q_PER_KV * HEAD_DIM, 0.0f);
            for (int p = 0; p < len; ++p) {
                const float* vp = vc + static_cast<size_t>(p) * HEAD_DIM;
                float32x4_t w0 = vdupq_n_f32(s_base[0 * MAX_POS + p]);
                float32x4_t w1 = vdupq_n_f32(s_base[1 * MAX_POS + p]);
                float32x4_t w2 = vdupq_n_f32(s_base[2 * MAX_POS + p]);
                float32x4_t w3 = vdupq_n_f32(s_base[3 * MAX_POS + p]);
                float32x4_t w4 = vdupq_n_f32(s_base[4 * MAX_POS + p]);
                for (int d = 0; d < HEAD_DIM; d += 4) {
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

    void attend_b6_neon(int pos, int threads, MatmulWorkspace& ws) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));

        #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
        for (int t = 0; t < B; ++t) {
            for (int kh = 0; kh < KV_HEADS; ++kh) {
                const int len = pos + t + 1;
                const float* kc = k_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
                const float* vc = v_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
                const float* qt = q_buf.data() + static_cast<size_t>(t) * HIDDEN + kh * Q_PER_KV * HEAD_DIM;
                float* out_t = attn_out.data() + static_cast<size_t>(t) * HIDDEN + kh * Q_PER_KV * HEAD_DIM;

                const size_t item_off = (static_cast<size_t>(t) * KV_HEADS + kh) * Q_PER_KV * MAX_POS;
                float* s_base = ws.attn_scores.data() + item_off;

                const float* q0 = qt + 0 * HEAD_DIM;
                const float* q1 = qt + 1 * HEAD_DIM;
                const float* q2 = qt + 2 * HEAD_DIM;
                const float* q3 = qt + 3 * HEAD_DIM;
                const float* q4 = qt + 4 * HEAD_DIM;

                float max_s[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
                for (int p = 0; p < len; ++p) {
                    const float* kp = kc + static_cast<size_t>(p) * HEAD_DIM;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f), a4 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < HEAD_DIM; d += 4) {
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
                for (int qg = 0; qg < Q_PER_KV; ++qg) {
                    float* row = s_base + qg * MAX_POS;
                    float m = max_s[qg], sum_e = 0.0f;
                    for (int p = 0; p < len; ++p) { float e = std::exp(row[p] - m); row[p] = e; sum_e += e; }
                    float inv_sum = 1.0f / sum_e;
                    for (int p = 0; p < len; ++p) row[p] *= inv_sum;
                }
                float* o0 = out_t + 0 * HEAD_DIM;
                float* o1 = out_t + 1 * HEAD_DIM;
                float* o2 = out_t + 2 * HEAD_DIM;
                float* o3 = out_t + 3 * HEAD_DIM;
                float* o4 = out_t + 4 * HEAD_DIM;
                std::fill(out_t, out_t + Q_PER_KV * HEAD_DIM, 0.0f);
                for (int p = 0; p < len; ++p) {
                    const float* vp = vc + static_cast<size_t>(p) * HEAD_DIM;
                    float32x4_t w0 = vdupq_n_f32(s_base[0 * MAX_POS + p]);
                    float32x4_t w1 = vdupq_n_f32(s_base[1 * MAX_POS + p]);
                    float32x4_t w2 = vdupq_n_f32(s_base[2 * MAX_POS + p]);
                    float32x4_t w3 = vdupq_n_f32(s_base[3 * MAX_POS + p]);
                    float32x4_t w4 = vdupq_n_f32(s_base[4 * MAX_POS + p]);
                    for (int d = 0; d < HEAD_DIM; d += 4) {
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

    void step_b1(float* hidden, int pos, int threads, MatmulWorkspace& ws) {
        rms_norm(hidden, input_norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(q_proj.blocks(), normed.data(), q_buf.data(), HIDDEN, HIDDEN, threads, ws);
        int4_matvec_b1(k_proj.blocks(), normed.data(), k_buf.data(), HIDDEN, KV_DIM, threads, ws);
        int4_matvec_b1(v_proj.blocks(), normed.data(), v_buf.data(), HIDDEN, KV_DIM, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) q_buf[i] += q_bias[i];
        for (int i = 0; i < KV_DIM; ++i) { k_buf[i] += k_bias[i]; v_buf[i] += v_bias[i]; }
        apply_rope(q_buf.data(), Q_HEADS, pos);
        apply_rope(k_buf.data(), KV_HEADS, pos);
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            std::memcpy(k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + pos) * HEAD_DIM, k_buf.data() + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
            std::memcpy(v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + pos) * HEAD_DIM, v_buf.data() + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
        }
        attend_one_neon(pos, q_buf.data(), attn_out.data(), ws);
        int4_matvec_b1(o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) hidden[i] += o_buf[i];

        rms_norm(hidden, post_norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        int4_matvec_b1(up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        for (int i = 0; i < INTERMEDIATE; ++i) {
            float g = gate_buf[i];
            gate_buf[i] = (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * up_buf[i];
        }
        int4_matvec_b1(down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) hidden[i] += mlp_buf[i];
    }

    void step_b6(float* hidden, int pos, int threads, MatmulWorkspace& ws, double& attn_ms, double& gemm_ms) {
        auto tg0 = std::chrono::steady_clock::now();
        for (int t = 0; t < B; ++t) rms_norm(hidden + t * HIDDEN, input_norm.data(), normed.data() + t * HIDDEN, HIDDEN);
        int4_matmul_b6(q_proj.blocks(), normed.data(), q_buf.data(), HIDDEN, HIDDEN, threads, ws);
        int4_matmul_b6(k_proj.blocks(), normed.data(), k_buf.data(), HIDDEN, KV_DIM, threads, ws);
        int4_matmul_b6(v_proj.blocks(), normed.data(), v_buf.data(), HIDDEN, KV_DIM, threads, ws);
        for (int t = 0; t < B; ++t) {
            float* qt = q_buf.data() + t * HIDDEN;
            float* kt = k_buf.data() + t * KV_DIM;
            float* vt = v_buf.data() + t * KV_DIM;
            for (int i = 0; i < HIDDEN; ++i) qt[i] += q_bias[i];
            for (int i = 0; i < KV_DIM; ++i) { kt[i] += k_bias[i]; vt[i] += v_bias[i]; }
            apply_rope(qt, Q_HEADS, pos + t);
            apply_rope(kt, KV_HEADS, pos + t);
            for (int kh = 0; kh < KV_HEADS; ++kh) {
                std::memcpy(k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (pos + t)) * HEAD_DIM, kt + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
                std::memcpy(v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (pos + t)) * HEAD_DIM, vt + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
            }
        }
        gemm_ms += ms_since(tg0);

        auto ta0 = std::chrono::steady_clock::now();
        attend_b6_neon(pos, threads, ws);
        attn_ms += ms_since(ta0);

        auto tg1 = std::chrono::steady_clock::now();
        int4_matmul_b6(o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
        for (int i = 0; i < B * HIDDEN; ++i) hidden[i] += o_buf[i];

        for (int t = 0; t < B; ++t) rms_norm(hidden + t * HIDDEN, post_norm.data(), normed.data() + t * HIDDEN, HIDDEN);
        int4_matmul_b6(gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        int4_matmul_b6(up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        for (int i = 0; i < B * INTERMEDIATE; ++i) {
            float g = gate_buf[i];
            gate_buf[i] = (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * up_buf[i];
        }
        int4_matmul_b6(down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
        for (int i = 0; i < B * HIDDEN; ++i) hidden[i] += mlp_buf[i];
        gemm_ms += ms_since(tg1);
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
          normed(B * HIDDEN) {}

    void run_b1(const float* hidden, float* logits, int threads, MatmulWorkspace& ws) {
        rms_norm(hidden, norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(weights.blocks(), normed.data(), logits, HIDDEN, VOCAB, threads, ws);
    }

    void run_b6(const float* hidden, float* logits, int threads, MatmulWorkspace& ws) {
        for (int t = 0; t < B; ++t) rms_norm(hidden + t * HIDDEN, norm.data(), normed.data() + t * HIDDEN, HIDDEN);
        int4_matmul_b6(weights.blocks(), normed.data(), logits, HIDDEN, VOCAB, threads, ws);
    }
};

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("Non-finite value");
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

} // namespace

int main() {
    try {
        std::vector<std::unique_ptr<TailLayer>> layers;
        for (int l = LAYERS_START; l < LAYERS_END; ++l) {
            layers.push_back(std::make_unique<TailLayer>("models/cpu_layers_int4/layer_" + std::to_string(l)));
        }
        HeadModel head("models/cpu_head_int4");
        MatmulWorkspace ws(B, INTERMEDIATE);

        std::vector<float> x_init(B * HIDDEN);
        for (int t = 0; t < B; ++t) {
            for (int i = 0; i < HIDDEN; ++i) {
                x_init[t * HIDDEN + i] = 0.25f * std::sin(0.017f * (i + 1) + 0.7f * (t + 1));
            }
        }

        for (int pos : {64, 512}) {
            std::vector<float> h1 = x_init, h6 = x_init;
            layers[0]->seed_kv(pos);
            for (int t = 0; t < B; ++t) layers[0]->step_b1(h1.data() + t * HIDDEN, pos + t, 4, ws);
            layers[0]->seed_kv(pos);
            double da = 0.0, dg = 0.0;
            layers[0]->step_b6(h6.data(), pos, 4, ws, da, dg);
            float diff = max_abs_diff(h1.data(), h6.data(), h1.size());
            std::cout << "SELF_TEST layer42 pos=" << pos << " max_abs_diff=" << diff << "\n";
            if (diff > 1e-4f) return 2;
        }
        {
            std::vector<float> l1(B * VOCAB), l6(B * VOCAB);
            for (int t = 0; t < B; ++t) head.run_b1(x_init.data() + t * HIDDEN, l1.data() + t * VOCAB, 4, ws);
            head.run_b6(x_init.data(), l6.data(), 4, ws);
            float diff = max_abs_diff(l1.data(), l6.data(), l1.size());
            std::cout << "SELF_TEST head max_abs_diff=" << diff << "\n";
            if (diff > 1e-5f) return 3;
        }

        std::cout << std::fixed << std::setprecision(3);
        const int threads = 4;
        for (int pos : {64, 512, 1024, 2048}) {
            double total_ms = 0.0, attn_ms = 0.0, gemm_ms = 0.0;
            for (int it = -1; it < 5; ++it) {
                for (auto& l : layers) l->seed_kv(pos);
                std::vector<float> h = x_init;
                double it_a = 0.0, it_g = 0.0;
                auto t0 = std::chrono::steady_clock::now();
                for (auto& l : layers) l->step_b6(h.data(), pos, threads, ws, it_a, it_g);
                double dt = ms_since(t0);
                if (it >= 0) { total_ms += dt; attn_ms += it_a; gemm_ms += it_g; }
            }
            total_ms /= 5.0; attn_ms /= 5.0; gemm_ms /= 5.0;
            std::cout << "Tail6_NEON_b6 pos=" << pos
                      << " total=" << total_ms << " ms (" << (total_ms / B) << " ms/tok)"
                      << " attn=" << attn_ms << " ms gemm+other=" << gemm_ms << " ms"
                      << " | extrap: 8L=" << (total_ms * 8.0 / 6.0)
                      << "ms 9L=" << (total_ms * 9.0 / 6.0)
                      << "ms 10L=" << (total_ms * 10.0 / 6.0)
                      << "ms 14L=" << (total_ms * 14.0 / 6.0) << "ms\n";
        }
        std::vector<float> logits(B * VOCAB);
        double head_b6_ms = 0.0;
        for (int it = -1; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            head.run_b6(x_init.data(), logits.data(), threads, ws);
            double dt = ms_since(t0);
            if (it >= 0) head_b6_ms += dt;
        }
        head_b6_ms /= 5.0;
        std::cout << "Head_b6 total=" << head_b6_ms << " ms (" << (head_b6_ms / B) << " ms/tok)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

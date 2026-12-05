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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int NUM_LAYERS = 24;
constexpr int HIDDEN = 896;
constexpr int INTERMEDIATE = 4864;
constexpr int Q_HEADS = 14;
constexpr int KV_HEADS = 2;
constexpr int HEAD_DIM = 64;
constexpr int KV_DIM = KV_HEADS * HEAD_DIM; // 128
constexpr int Q_PER_KV = Q_HEADS / KV_HEADS; // 7
constexpr int VOCAB = 151936;
constexpr int BLOCK = 32;
constexpr float EPSILON = 1e-6f;
constexpr float ROPE_THETA = 1000000.0f;
constexpr int MAX_POS = 2048;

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
            throw std::runtime_error(path + ": expected " + std::to_string(expected_bytes));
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
    if (sz != expected_len * sizeof(float)) throw std::runtime_error(path + ": unexpected size");
    f.seekg(0);
    std::vector<float> v(expected_len);
    if (!f.read(reinterpret_cast<char*>(v.data()), sz)) throw std::runtime_error("Failed reading: " + path);
    return v;
}

std::vector<int> read_ints(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open ints: " + path);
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

    explicit MatmulWorkspace(int max_batch, int max_in)
        : qx(static_cast<size_t>(max_batch) * max_in),
          scales(static_cast<size_t>(max_batch) * (max_in / BLOCK)) {}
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

    #pragma omp parallel for schedule(static) num_threads(threads) if(out_features * blocks > 4096)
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
    const Block* weights, const float* inputs, float* outputs,
    int in_features, int out_features, int threads, MatmulWorkspace& ws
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

    #pragma omp parallel for schedule(static) num_threads(threads) if(out_features * blocks > 4096)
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

struct DraftLayer {
    MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
    std::vector<float> k_cache, v_cache;

    explicit DraftLayer(const std::string& dir)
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
          k_cache(static_cast<size_t>(KV_HEADS) * MAX_POS * HEAD_DIM, 0.0f),
          v_cache(static_cast<size_t>(KV_HEADS) * MAX_POS * HEAD_DIM, 0.0f) {}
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
        : embed(embed_path, static_cast<size_t>(VOCAB) * HIDDEN * 2),
          lm_head(model_dir + "/lm_head_int4.bin", static_cast<size_t>(VOCAB) * (HIDDEN / BLOCK) * sizeof(Block)),
          final_norm(load_f32_vec(model_dir + "/norm_fp32.bin", HIDDEN)),
          valid_ids(read_ints(valid_ids_path)),
          inv_freq(HEAD_DIM / 2),
          ws(4, INTERMEDIATE),
          normed(4 * HIDDEN), q_buf(4 * HIDDEN), k_buf(4 * KV_DIM), v_buf(4 * KV_DIM),
          attn_out(4 * HIDDEN), o_buf(4 * HIDDEN), gate_buf(4 * INTERMEDIATE),
          up_buf(4 * INTERMEDIATE), mlp_buf(4 * HIDDEN), probs(MAX_POS), logits(VOCAB) {
        for (int l = 0; l < NUM_LAYERS; ++l) {
            layers.push_back(std::make_unique<DraftLayer>(model_dir + "/layer_" + std::to_string(l)));
        }
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            inv_freq[i] = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * i) / HEAD_DIM);
        }
    }

    void reset() { pos = 0; }
    void rollback(int new_pos) { pos = new_pos; }

    void embed_token(int token, float* out) const {
        const uint16_t* row = embed.u16() + static_cast<size_t>(token) * HIDDEN;
        for (int i = 0; i < HIDDEN; ++i) {
            uint32_t u = static_cast<uint32_t>(row[i]) << 16;
            std::memcpy(&out[i], &u, 4);
        }
    }

    void apply_rope(float* vec, int num_heads, int p) const {
        const int half = HEAD_DIM / 2;
        for (int i = 0; i < half; ++i) {
            float angle = static_cast<float>(p) * inv_freq[i];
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

    void attend_one(DraftLayer& lyr, int pos_t, const float* q_t, float* out_t) {
        const int len = pos_t + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            const float* kc = lyr.k_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
            const float* vc = lyr.v_cache.data() + static_cast<size_t>(kh) * MAX_POS * HEAD_DIM;
            for (int qg = 0; qg < Q_PER_KV; ++qg) {
                int qh = kh * Q_PER_KV + qg;
                const float* qh_ptr = q_t + qh * HEAD_DIM;
                float max_s = -INFINITY;
                for (int p = 0; p < len; ++p) {
                    const float* kp = kc + p * HEAD_DIM;
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qh_ptr[d] * kp[d];
                    float s = dot * scale;
                    probs[p] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_exp = 0.0f;
                for (int p = 0; p < len; ++p) {
                    float e = std::exp(probs[p] - max_s);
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

    void step_b1(float* hidden, int p, int threads) {
        for (auto& lp : layers) {
            DraftLayer& l = *lp;
            rms_norm(hidden, l.input_norm.data(), normed.data(), HIDDEN);
            int4_matvec_b1(l.q_proj.blocks(), normed.data(), q_buf.data(), HIDDEN, HIDDEN, threads, ws);
            int4_matvec_b1(l.k_proj.blocks(), normed.data(), k_buf.data(), HIDDEN, KV_DIM, threads, ws);
            int4_matvec_b1(l.v_proj.blocks(), normed.data(), v_buf.data(), HIDDEN, KV_DIM, threads, ws);
            for (int i = 0; i < HIDDEN; ++i) q_buf[i] += l.q_bias[i];
            for (int i = 0; i < KV_DIM; ++i) {
                k_buf[i] += l.k_bias[i];
                v_buf[i] += l.v_bias[i];
            }
            apply_rope(q_buf.data(), Q_HEADS, p);
            apply_rope(k_buf.data(), KV_HEADS, p);
            for (int kh = 0; kh < KV_HEADS; ++kh) {
                std::memcpy(l.k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + p) * HEAD_DIM,
                            k_buf.data() + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
                std::memcpy(l.v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + p) * HEAD_DIM,
                            v_buf.data() + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
            }
            attend_one(l, p, q_buf.data(), attn_out.data());
            int4_matvec_b1(l.o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
            for (int i = 0; i < HIDDEN; ++i) hidden[i] += o_buf[i];

            rms_norm(hidden, l.post_norm.data(), normed.data(), HIDDEN);
            int4_matvec_b1(l.gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
            int4_matvec_b1(l.up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
            for (int i = 0; i < INTERMEDIATE; ++i) {
                float g = gate_buf[i];
                float silu = g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)));
                gate_buf[i] = silu * up_buf[i];
            }
            int4_matvec_b1(l.down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
            for (int i = 0; i < HIDDEN; ++i) hidden[i] += mlp_buf[i];
        }
    }

    void step_b4(float* hidden, int p0, int threads) {
        for (auto& lp : layers) {
            DraftLayer& l = *lp;
            for (int t = 0; t < 4; ++t) {
                rms_norm(hidden + t * HIDDEN, l.input_norm.data(), normed.data() + t * HIDDEN, HIDDEN);
            }
            int4_matmul_b4(l.q_proj.blocks(), normed.data(), q_buf.data(), HIDDEN, HIDDEN, threads, ws);
            int4_matmul_b4(l.k_proj.blocks(), normed.data(), k_buf.data(), HIDDEN, KV_DIM, threads, ws);
            int4_matmul_b4(l.v_proj.blocks(), normed.data(), v_buf.data(), HIDDEN, KV_DIM, threads, ws);
            for (int t = 0; t < 4; ++t) {
                float* qt = q_buf.data() + t * HIDDEN;
                float* kt = k_buf.data() + t * KV_DIM;
                float* vt = v_buf.data() + t * KV_DIM;
                for (int i = 0; i < HIDDEN; ++i) qt[i] += l.q_bias[i];
                for (int i = 0; i < KV_DIM; ++i) {
                    kt[i] += l.k_bias[i];
                    vt[i] += l.v_bias[i];
                }
                apply_rope(qt, Q_HEADS, p0 + t);
                apply_rope(kt, KV_HEADS, p0 + t);
                for (int kh = 0; kh < KV_HEADS; ++kh) {
                    std::memcpy(l.k_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (p0 + t)) * HEAD_DIM,
                                kt + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
                    std::memcpy(l.v_cache.data() + (static_cast<size_t>(kh) * MAX_POS + (p0 + t)) * HEAD_DIM,
                                vt + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
                }
                attend_one(l, p0 + t, qt, attn_out.data() + t * HIDDEN);
            }
            int4_matmul_b4(l.o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
            for (int i = 0; i < 4 * HIDDEN; ++i) hidden[i] += o_buf[i];

            for (int t = 0; t < 4; ++t) {
                rms_norm(hidden + t * HIDDEN, l.post_norm.data(), normed.data() + t * HIDDEN, HIDDEN);
            }
            int4_matmul_b4(l.gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
            int4_matmul_b4(l.up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
            for (int i = 0; i < 4 * INTERMEDIATE; ++i) {
                float g = gate_buf[i];
                float silu = g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)));
                gate_buf[i] = silu * up_buf[i];
            }
            int4_matmul_b4(l.down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
            for (int i = 0; i < 4 * HIDDEN; ++i) hidden[i] += mlp_buf[i];
        }
    }

    int predict(const float* hidden, int threads) {
        rms_norm(hidden, final_norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(lm_head.blocks(), normed.data(), logits.data(), HIDDEN, VOCAB, threads, ws);
        float best = -INFINITY;
        int best_id = 0;
        for (int id : valid_ids) {
            float v = logits[id];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite logit");
            if (v > best) { best = v; best_id = id; }
        }
        return best_id;
    }

    int prefill(const std::vector<int>& ids, int threads) {
        reset();
        size_t i = 0;
        std::vector<float> h4(4 * HIDDEN);
        while (i + 4 <= ids.size()) {
            for (int t = 0; t < 4; ++t) embed_token(ids[i + t], h4.data() + t * HIDDEN);
            step_b4(h4.data(), pos, threads);
            pos += 4;
            i += 4;
        }
        std::vector<float> h1(HIDDEN);
        while (i < ids.size()) {
            embed_token(ids[i], h1.data());
            step_b1(h1.data(), pos, threads);
            pos += 1;
            ++i;
            if (i == ids.size()) return predict(h1.data(), threads);
        }
        return predict(h4.data() + 3 * HIDDEN, threads);
    }

    int decode(int token, bool cache_only, int threads) {
        std::vector<float> h1(HIDDEN);
        embed_token(token, h1.data());
        step_b1(h1.data(), pos, threads);
        pos += 1;
        if (cache_only) return 0;
        return predict(h1.data(), threads);
    }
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
        if (static_cast<int>(tr.prompt_ids.size()) != np || static_cast<int>(tr.target_ids.size()) != nt) {
            throw std::runtime_error("Trace length mismatch for " + tr.run_id);
        }
        traces.push_back(std::move(tr));
    }
    return traces;
}

bool is_stop(int t) { return t == 151643 || t == 151645; }

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main() {
    try {
        auto traces = load_traces("benchmarks/m60/m60b_traces.txt");
        DraftEngine engine(
            "models/cpu_draft_05b_int4",
            "models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin",
            "benchmarks/m60/valid_ids_05b.txt"
        );
        const int threads = 2;
        std::cout << std::fixed << std::setprecision(3);

        for (int k : {3, 5, 7}) {
            std::cout << "\n=== Speculative Width m" << (k + 1) << " (k=" << k << " proposals/cycle) ===\n";
            long long tot_emitted_all = 0, tot_emitted_vis = 0, tot_cycles = 0;
            long long tot_accepted = 0, tot_proposed = 0;
            long long tot_full_calls = 0, tot_cache_calls = 0;
            double tot_draft_ms = 0.0;

            for (const auto& tr : traces) {
                auto tp0 = std::chrono::steady_clock::now();
                (void)engine.prefill(tr.prompt_ids, threads);
                double prefill_ms = ms_since(tp0);

                const int M = static_cast<int>(tr.target_ids.size());
                int idx = 0;
                int pending = tr.target_ids[0];
                int dp = 0;
                bool ready = false;
                std::vector<int> emitted;
                long long cycles = 0, accepted_sum = 0, proposed_sum = 0;
                long long full_calls = 0, cache_calls = 0;

                auto td0 = std::chrono::steady_clock::now();
                while (idx < M && !is_stop(pending)) {
                    ++cycles;
                    int prefix = static_cast<int>(tr.prompt_ids.size()) + idx;
                    if (!ready) {
                        dp = engine.decode(pending, false, threads);
                        ++full_calls;
                    }
                    std::vector<int> cands;
                    cands.reserve(k + 1);
                    cands.push_back(pending);
                    for (int i = 0; i < k; ++i) {
                        cands.push_back(dp);
                        if (i + 1 < k) {
                            dp = engine.decode(dp, false, threads);
                            ++full_calls;
                        }
                    }
                    proposed_sum += k;

                    int accepted = 0;
                    int next_tok = 0;
                    bool ended = false;
                    for (int i = 0; i < k; ++i) {
                        int target_pos = idx + 1 + i;
                        if (target_pos >= M) {
                            ended = true;
                            break;
                        }
                        next_tok = tr.target_ids[target_pos];
                        if (next_tok != cands[i + 1]) break;
                        ++accepted;
                        if (is_stop(next_tok)) {
                            ended = true;
                            break;
                        }
                    }
                    if (!ended && accepted == k) {
                        int bonus_pos = idx + 1 + k;
                        if (bonus_pos >= M) {
                            ended = true;
                        } else {
                            next_tok = tr.target_ids[bonus_pos];
                        }
                    }

                    accepted_sum += accepted;
                    for (int i = 0; i <= accepted; ++i) emitted.push_back(cands[i]);
                    idx += accepted + 1;
                    if (ended || idx >= M) {
                        if (ended && idx < M && is_stop(tr.target_ids[idx])) {
                            emitted.push_back(tr.target_ids[idx]);
                            ++idx;
                        }
                        break;
                    }
                    pending = next_tok;
                    if (is_stop(pending)) {
                        emitted.push_back(pending);
                        ++idx;
                        break;
                    }
                    if (accepted == k) {
                        (void)engine.decode(cands[k], true, threads);
                        ++cache_calls;
                        ready = false;
                    } else {
                        engine.rollback(prefix + accepted + 1);
                        dp = engine.decode(pending, false, threads);
                        ++full_calls;
                        ready = true;
                    }
                }
                double draft_ms = ms_since(td0);
                if (emitted != tr.target_ids) {
                    std::cerr << "TRACE MISMATCH on " << tr.run_id
                              << " emitted=" << emitted.size() << " target=" << tr.target_ids.size() << "\n";
                    return 3;
                }
                long long vis = static_cast<long long>(emitted.size()) - (is_stop(emitted.back()) ? 1 : 0);
                std::cout << tr.run_id
                          << " prompt=" << tr.prompt_ids.size()
                          << " vis=" << vis
                          << " cycles=" << cycles
                          << " vis/cyc=" << (static_cast<double>(vis) / cycles)
                          << " acc=" << accepted_sum << "/" << proposed_sum
                          << " (" << (100.0 * accepted_sum / proposed_sum) << "%)"
                          << " draft_ms/cyc=" << (draft_ms / cycles)
                          << " prefill_ms=" << prefill_ms << "\n";

                tot_emitted_all += static_cast<long long>(emitted.size());
                tot_emitted_vis += vis;
                tot_cycles += cycles;
                tot_accepted += accepted_sum;
                tot_proposed += proposed_sum;
                tot_full_calls += full_calls;
                tot_cache_calls += cache_calls;
                tot_draft_ms += draft_ms;
            }
            std::cout << "EXACT_TRACE_MATCH=PASS"
                      << " | TOTAL vis=" << tot_emitted_vis
                      << " total_incl_eos=" << tot_emitted_all
                      << " cycles=" << tot_cycles
                      << " vis/cyc=" << (static_cast<double>(tot_emitted_vis) / tot_cycles)
                      << " all/cyc=" << (static_cast<double>(tot_emitted_all) / tot_cycles)
                      << " acc=" << tot_accepted << "/" << tot_proposed
                      << " (" << (100.0 * tot_accepted / tot_proposed) << "%)"
                      << " full_calls=" << tot_full_calls
                      << " cache_calls=" << tot_cache_calls
                      << " draft_ms/cyc=" << (tot_draft_ms / tot_cycles) << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

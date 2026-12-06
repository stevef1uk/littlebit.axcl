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
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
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

// Qwen2.5-Coder-7B-Instruct Target constants (full 28L on NPU, 8K m6)
constexpr int T_LAYERS = 28;
constexpr int T_HIDDEN = 3584;
constexpr int T_KV_HEADS = 4;
constexpr int T_HEAD_DIM = 128;
constexpr int T_KV_DIM = T_KV_HEADS * T_HEAD_DIM; // 512
constexpr int T_VOCAB = 152064;
constexpr int T_KV_LEN = 8191;
constexpr int MAX_POS = 8192;
constexpr int NUM_GROUPS = 6;

// 0.5B Draft constants (CPU NEON INT4)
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

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) {
    g_stop = 1;
}

void install_signals() {
    struct sigaction sa {};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART so stdin read unblocks on signal
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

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

// ---------- 0.5B CPU Draft Engine (MAX_POS = 8192) ----------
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

// ---------- NPU Helpers & Full 28-Layer + Head Engine ----------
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

struct NpuHead {
    ModelOwner owner;
    std::unique_ptr<AliasedSession> sess;
    std::vector<int> valid_ids;
    std::vector<uint16_t> logits_bf16;

    NpuHead(const std::string& model_path, const std::string& valid_ids_path)
        : valid_ids(read_ints(valid_ids_path)), logits_bf16(T_VOCAB) {
        owner.load(model_path);
        sess = std::make_unique<AliasedSession>(owner, 0, nullptr, nullptr, nullptr);
        if (sess->in_bytes("input") != static_cast<size_t>(T_HIDDEN) * 2) {
            throw std::runtime_error("Unexpected post head input size: " + std::to_string(sess->in_bytes("input")));
        }
        if (sess->out("output").n != static_cast<size_t>(T_VOCAB) * 2) {
            throw std::runtime_error("Unexpected post head output size: " + std::to_string(sess->out("output").n));
        }
    }

    ~NpuHead() { detach(); }
    void detach() {
        if (sess) sess->detach();
    }

    int predict_row(const DeviceBuffer& hidden_buf, size_t row_idx) {
        d2d_slice(sess->in("input"), 0, hidden_buf, row_idx * T_HIDDEN * 2, T_HIDDEN * 2);
        sess->run();
        sess->out("output").get(logits_bf16.data(), static_cast<size_t>(T_VOCAB) * 2);
        float best = -INFINITY;
        int best_id = 0;
        for (int id : valid_ids) {
            float v = bf16_to_f32(logits_bf16[id]);
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite target logit");
            if (v > best) { best = v; best_id = id; }
        }
        return best_id;
    }

    void verify_m6_early(
        const DeviceBuffer& h6_buf,
        const std::vector<int>& cands,
        int& acc,
        int& next_tok,
        bool& ended,
        int& head_rows
    ) {
        acc = 0;
        next_tok = 0;
        ended = false;
        head_rows = 0;
        for (int r = 0; r < SPEC_W; ++r) {
            int pred = predict_row(h6_buf, static_cast<size_t>(r));
            ++head_rows;
            if (r == SPEC_K || pred != cands[r + 1]) {
                next_tok = pred;
                break;
            }
            ++acc;
            if (is_stop(pred)) {
                ended = true;
                break;
            }
        }
    }
};

class Full7BM6Engine {
public:
    MappedFile emb;
    std::vector<std::unique_ptr<ModelOwner>> npu_owners;
    std::vector<std::vector<std::unique_ptr<AliasedSession>>> npu_groups;
    std::vector<int> group_caps;
    std::unique_ptr<NpuHead> head;
    DraftEngine draft;
    int cmm_idle = 0;
    int cmm_loaded = 0;
    int cmm_aliased = 0;
    int pos = 0;

    explicit Full7BM6Engine(const std::string& npu_dir)
        : emb(npu_dir + "/model.embed_tokens.weight.bfloat16.bin",
              static_cast<size_t>(T_VOCAB) * T_HIDDEN * 2),
          draft("models/cpu_draft_05b_int4",
                "models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin",
                "benchmarks/m60/valid_ids_05b.txt") {
        cmm_idle = query_cmm_mib();
        for (int l = 0; l < T_LAYERS; ++l) {
            auto mo = std::make_unique<ModelOwner>();
            mo->load(npu_dir + "/qwen2_p" + std::to_string(SPEC_W) + "_l" + std::to_string(l) + "_together.axmodel");
            if (mo->num_groups != NUM_GROUPS) {
                throw std::runtime_error("Expected 6 shape groups on layer " + std::to_string(l));
            }
            npu_owners.push_back(std::move(mo));
        }
        head = std::make_unique<NpuHead>(npu_dir + "/qwen2_post.axmodel", "benchmarks/m60/valid_ids_14b.txt");
        cmm_loaded = query_cmm_mib();

        npu_groups.resize(NUM_GROUPS);
        for (int g = 0; g < NUM_GROUPS; ++g) {
            for (int l = 0; l < T_LAYERS; ++l) {
                AliasedSession* kv_src = (g >= 2) ? npu_groups[0][l].get() : nullptr;
                AliasedSession* sh_l0 = (l > 0) ? npu_groups[g][0].get() : nullptr;
                AliasedSession* prev_l = (l > 0) ? npu_groups[g][l - 1].get() : nullptr;
                npu_groups[g].push_back(std::make_unique<AliasedSession>(
                    *npu_owners[l], g, kv_src, sh_l0, prev_l));
            }
        }
        const size_t slot_bytes = T_KV_DIM * 2;
        group_caps.resize(NUM_GROUPS);
        for (int g = 0; g < NUM_GROUPS; ++g) {
            group_caps[g] = (g == 1) ? 0 : static_cast<int>(npu_groups[g][0]->in_bytes("K_cache") / slot_bytes);
        }
        cmm_aliased = query_cmm_mib();
        if (cmm_aliased >= 7040) throw std::runtime_error("CMM exceeded 7040 MiB!");
        reset();
    }

    ~Full7BM6Engine() { detach_all(); }
    void detach_all() {
        if (head) head->detach();
        for (int g = NUM_GROUPS - 1; g >= 0; --g) {
            for (auto& s : npu_groups[g]) if (s) s->detach();
        }
    }

    void reset() {
        pos = 0;
        for (int l = 0; l < T_LAYERS; ++l) {
            npu_groups[0][l]->in("K_cache").zero();
            npu_groups[0][l]->in("V_cache").zero();
            npu_groups[1][l]->in("K_cache").zero();
            npu_groups[1][l]->in("V_cache").zero();
        }
        draft.reset();
    }

    int pick_m6_group(int p) const {
        if (p == 0) return 1;
        for (int g = 2; g < NUM_GROUPS; ++g) {
            if (p <= group_caps[g]) return g;
        }
        return -1;
    }

    void run_npu_b1(int token, int p) {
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
        for (int l = 0; l < T_LAYERS; ++l) {
            g0[l]->run();
            d2d_slice(g0[l]->in("K_cache"), static_cast<size_t>(p) * slot_bytes, g0[l]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(g0[l]->in("V_cache"), static_cast<size_t>(p) * slot_bytes, g0[l]->out("V_cache_out"), 0, slot_bytes);
        }
    }

    void run_npu_b6(int g, const std::vector<int>& tokens, int p) {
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
        for (int l = 0; l < T_LAYERS; ++l) grp[l]->run();
    }

    void commit_npu_b6(int g, int p, int count) {
        const size_t slot_bytes = T_KV_DIM * 2;
        const size_t bytes = static_cast<size_t>(count) * slot_bytes;
        const size_t dst_off = static_cast<size_t>(p) * slot_bytes;
        for (int l = 0; l < T_LAYERS; ++l) {
            d2d_slice(npu_groups[0][l]->in("K_cache"), dst_off, npu_groups[g][l]->out("K_cache_out"), 0, bytes);
            d2d_slice(npu_groups[0][l]->in("V_cache"), dst_off, npu_groups[g][l]->out("V_cache_out"), 0, bytes);
        }
    }

    int prefill(const std::vector<int>& ids, double& target_ms_out, double& draft_ms_out) {
        reset();
        auto t0 = std::chrono::steady_clock::now();
        size_t i = 0;
        int last_g = 0;
        bool last_was_b6 = false;

        while (i + SPEC_W <= ids.size()) {
            int g = pick_m6_group(pos);
            if (g < 0 || pos + SPEC_W > T_KV_LEN) break;
            std::vector<int> chunk(ids.begin() + i, ids.begin() + i + SPEC_W);
            run_npu_b6(g, chunk, pos);
            commit_npu_b6(g, pos, SPEC_W);
            pos += SPEC_W;
            i += SPEC_W;
            last_g = g;
            last_was_b6 = true;
        }
        while (i < ids.size()) {
            if (pos >= T_KV_LEN) throw std::runtime_error("Target KV capacity exceeded in prefill");
            run_npu_b1(ids[i], pos);
            pos += 1;
            ++i;
            last_was_b6 = false;
        }
        int pending = last_was_b6
            ? head->predict_row(npu_groups[last_g].back()->out("output"), SPEC_W - 1)
            : head->predict_row(npu_groups[0].back()->out("output"), 0);
        target_ms_out = ms_since(t0);

        auto td0 = std::chrono::steady_clock::now();
        (void)draft.prefill(ids, 4);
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
        double head_ms = 0.0;
        int cycles = 0;
        int accepted = 0;
        int proposed = 0;
        int head_rows = 0;
    };

    GenStats generate_speculative(
        const std::vector<int>& prompt,
        int limit,
        const std::function<void(const std::vector<int>&)>& on_chunk = nullptr
    ) {
        GenStats st;
        int pending = prefill(prompt, st.target_prefill_ms, st.draft_prefill_ms);
        int dp = 0;
        bool ready = false;

        auto t_gen0 = std::chrono::steady_clock::now();
        while (!g_stop && static_cast<int>(st.tokens.size()) < limit && !is_stop(pending) && pos < T_KV_LEN) {
            int g = (pos <= group_caps[NUM_GROUPS - 1] && pos + SPEC_W <= T_KV_LEN) ? pick_m6_group(pos) : -1;
            if (g < 0 || pending >= D_VOCAB) {
                st.tokens.push_back(pending);
                if (on_chunk) on_chunk({pending});
                if (static_cast<int>(st.tokens.size()) >= limit) break;
                auto tn0 = std::chrono::steady_clock::now();
                run_npu_b1(pending, pos);
                st.npu_ms += ms_since(tn0);
                pos += 1;
                auto th0 = std::chrono::steady_clock::now();
                pending = head->predict_row(npu_groups[0].back()->out("output"), 0);
                st.head_ms += ms_since(th0);
                st.head_rows += 1;
                continue;
            }

            ++st.cycles;
            const int prefix = pos;
            auto td0 = std::chrono::steady_clock::now();
            if (!ready) dp = draft.decode(pending, false, 4);
            std::vector<int> cands;
            cands.reserve(SPEC_W);
            cands.push_back(pending);
            for (int i = 0; i < SPEC_K; ++i) {
                cands.push_back(dp);
                if (i + 1 < SPEC_K) dp = draft.decode(dp, false, 4);
            }
            st.draft_ms += ms_since(td0);
            st.proposed += SPEC_K;

            auto tn0 = std::chrono::steady_clock::now();
            run_npu_b6(g, cands, pos);
            st.npu_ms += ms_since(tn0);

            int acc = 0, next_tok = 0, hrows = 0;
            bool ended = false;
            auto th0 = std::chrono::steady_clock::now();
            head->verify_m6_early(npu_groups[g].back()->out("output"), cands, acc, next_tok, ended, hrows);
            st.head_ms += ms_since(th0);
            st.head_rows += hrows;
            st.accepted += acc;

            auto tc0 = std::chrono::steady_clock::now();
            commit_npu_b6(g, pos, acc + 1);
            st.commit_ms += ms_since(tc0);
            pos += acc + 1;

            std::vector<int> emitted;
            for (int i = 0; i <= acc; ++i) {
                if (!is_stop(cands[i]) && static_cast<int>(st.tokens.size()) < limit) {
                    st.tokens.push_back(cands[i]);
                    emitted.push_back(cands[i]);
                }
            }
            if (!emitted.empty() && on_chunk) on_chunk(emitted);
            if (ended || static_cast<int>(st.tokens.size()) >= limit) break;
            pending = next_tok;
            if (is_stop(pending)) break;

            auto td1 = std::chrono::steady_clock::now();
            if (acc == SPEC_K) {
                (void)draft.decode(cands[SPEC_K], true, 4);
                ready = false;
            } else if (pending < D_VOCAB) {
                draft.rollback(prefix + acc + 1);
                dp = draft.decode(pending, false, 4);
                ready = true;
            }
            st.draft_ms += ms_since(td1);
        }
        st.decode_ms = ms_since(t_gen0);
        return st;
    }
};

void emit_done_json(const Full7BM6Engine::GenStats& st, size_t prompt_tokens) {
    const double prompt_eval_ms = st.target_prefill_ms + st.draft_prefill_ms;
    const double prompt_tok_s = prompt_eval_ms > 0.0 ? (prompt_tokens * 1000.0 / prompt_eval_ms) : 0.0;
    const double decode_tok_s = st.decode_ms > 0.0 ? (st.tokens.size() * 1000.0 / st.decode_ms) : 0.0;
    const double tok_per_cyc = st.cycles > 0 ? (static_cast<double>(st.tokens.size()) / st.cycles) : 0.0;
    const double accept_pct = st.proposed > 0 ? (100.0 * st.accepted / st.proposed) : 0.0;
    const double avg_total = st.cycles > 0 ? (st.decode_ms / st.cycles) : 0.0;
    const double avg_npu = st.cycles > 0 ? (st.npu_ms / st.cycles) : 0.0;
    const double avg_commit = st.cycles > 0 ? (st.commit_ms / st.cycles) : 0.0;
    const double avg_head = st.cycles > 0 ? (st.head_ms / st.cycles) : 0.0;
    const double avg_draft = st.cycles > 0 ? (st.draft_ms / st.cycles) : 0.0;

    std::cout << "DONE {"
              << "\"prompt_tokens\":" << prompt_tokens
              << ",\"completion_tokens\":" << st.tokens.size()
              << ",\"target_prefill_ms\":" << st.target_prefill_ms
              << ",\"draft_prefill_ms\":" << st.draft_prefill_ms
              << ",\"prompt_eval_ms\":" << prompt_eval_ms
              << ",\"prompt_tok_s\":" << prompt_tok_s
              << ",\"decode_ms\":" << st.decode_ms
              << ",\"decode_tok_s\":" << decode_tok_s
              << ",\"cycles\":" << st.cycles
              << ",\"tokens_per_cycle\":" << tok_per_cyc
              << ",\"draft_accepted\":" << st.accepted
              << ",\"draft_proposed\":" << st.proposed
              << ",\"draft_accept_pct\":" << accept_pct
              << ",\"avg_cycle_ms\":{"
              << "\"total\":" << avg_total
              << ",\"npu\":" << avg_npu
              << ",\"commit\":" << avg_commit
              << ",\"cpu_tail\":0.000"
              << ",\"npu_head\":" << avg_head
              << ",\"draft\":" << avg_draft
              << "}}\n"
              << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    std::string npu_dir = "models/m63_7b_28l_m6_ctx8192";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--npu-dir" && i + 1 < argc) npu_dir = argv[++i];
    }

    install_signals();
    std::cout << std::fixed << std::setprecision(3);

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
            Full7BM6Engine engine(npu_dir);
            std::cout << "READY {"
                      << "\"cmm_idle\":" << engine.cmm_idle
                      << ",\"cmm_loaded\":" << engine.cmm_loaded
                      << ",\"cmm_aliased\":" << engine.cmm_aliased
                      << ",\"max_context\":" << T_KV_LEN
                      << ",\"caps\":[";
            for (int g = 0; g < NUM_GROUPS; ++g) std::cout << (g ? "," : "") << engine.group_caps[g];
            std::cout << "]}\n" << std::flush;

            std::string line;
            while (!g_stop && std::getline(std::cin, line)) {
                if (line.empty()) continue;
                std::istringstream iss(line);
                std::string cmd;
                iss >> cmd;
                if (cmd == "QUIT") break;
                if (cmd != "GEN") {
                    std::cout << "ERROR unknown command: " << cmd << "\n" << std::flush;
                    continue;
                }
                int max_tokens = 0;
                if (!(iss >> max_tokens) || max_tokens < 1 || max_tokens > 4096) {
                    std::cout << "ERROR invalid max_tokens (expected 1..4096)\n" << std::flush;
                    continue;
                }
                std::vector<int> prompt;
                int tid = 0;
                bool bad_tok = false;
                while (iss >> tid) {
                    if (tid < 0 || tid >= T_VOCAB) {
                        bad_tok = true;
                        break;
                    }
                    prompt.push_back(tid);
                }
                if (bad_tok || prompt.empty() || prompt.size() > 8176) {
                    std::cout << "ERROR invalid prompt token count/range (expected 1..8176)\n" << std::flush;
                    continue;
                }
                try {
                    auto st = engine.generate_speculative(prompt, max_tokens, [](const std::vector<int>& chunk) {
                        std::cout << "CHUNK";
                        for (int id : chunk) std::cout << " " << id;
                        std::cout << "\n" << std::flush;
                    });
                    emit_done_json(st, prompt.size());
                } catch (const std::exception& e) {
                    std::cout << "ERROR " << e.what() << "\n" << std::flush;
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        std::cout << "ERROR " << e.what() << "\n" << std::flush;
        rc = 1;
    }
    if (engine_inited) axclrtEngineFinalize();
    if (axcl_inited) axclFinalize();
    if (rc == 0) std::cout << "BYE\n" << std::flush;
    return rc;
}

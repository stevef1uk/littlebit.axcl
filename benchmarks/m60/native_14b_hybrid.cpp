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
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int LAYERS = 48;
constexpr int RESIDENT_LAYERS = 42;
constexpr int HIDDEN = 5120;
constexpr int INTERMEDIATE = 13824;
constexpr int Q_HEADS = 40;
constexpr int KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int KV_DIM = KV_HEADS * HEAD_DIM; // 1024
constexpr int Q_PER_KV = Q_HEADS / KV_HEADS; // 5
constexpr int VOCAB = 152064;
constexpr int KV_LEN = 1023;
constexpr int PREFILL = 128;
constexpr int BLOCK = 32;
constexpr float EPSILON = 1e-6f;
constexpr float ROPE_THETA = 1000000.0f;
constexpr uint16_t BF16_MASK_NEG = 0xC780; // -65536.0 in BF16

void ck(axclError e, const char* what) {
    if (e != 0) throw std::runtime_error(std::string(what) + ": error " + std::to_string(e));
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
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

    const Block* blocks() const { return reinterpret_cast<const Block*>(data); }
    const uint16_t* u16() const { return reinterpret_cast<const uint16_t*>(data); }
};

std::vector<float> load_f32_vec(const std::string& path, size_t expected_len) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open f32: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    if (sz != expected_len * sizeof(float)) {
        throw std::runtime_error(path + ": unexpected size " + std::to_string(sz));
    }
    f.seekg(0);
    std::vector<float> v(expected_len);
    if (!f.read(reinterpret_cast<char*>(v.data()), sz)) {
        throw std::runtime_error("Failed reading: " + path);
    }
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
    void put(const void* src, size_t bytes) {
        if (bytes > n) throw std::runtime_error("put bounds");
        ck(axclrtMemcpy(p, src, bytes, AXCL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }
    void get(void* dst, size_t bytes) const {
        if (bytes > n) throw std::runtime_error("get bounds");
        ck(axclrtMemcpy(dst, p, bytes, AXCL_MEMCPY_DEVICE_TO_HOST), "D2H");
    }
};

void d2d_slice(DeviceBuffer& dst, size_t dst_off, const DeviceBuffer& src, size_t src_off, size_t bytes) {
    if (dst_off + bytes > dst.n || src_off + bytes > src.n) {
        throw std::runtime_error("d2d_slice bounds");
    }
    ck(axclrtMemcpy(
           static_cast<char*>(dst.p) + dst_off,
           static_cast<const char*>(src.p) + src_off,
           bytes,
           AXCL_MEMCPY_DEVICE_TO_DEVICE),
       "D2D");
}

struct NpuSession {
    uint64_t id = 0;
    uint64_t ctx = 0;
    bool loaded = false;
    uint32_t group = 0;
    axclrtEngineIOInfo info = nullptr;
    axclrtEngineIO io = nullptr;

    std::vector<std::unique_ptr<DeviceBuffer>> in_bufs;
    std::vector<std::unique_ptr<DeviceBuffer>> out_bufs;
    std::unordered_map<std::string, uint32_t> in_map;
    std::unordered_map<std::string, uint32_t> out_map;

    ~NpuSession() {
        detach();
        if (info && loaded) axclrtEngineDestroyIOInfo(info);
        if (loaded) axclrtEngineUnload(id);
    }

    void detach() {
        if (io) {
            axclrtEngineDestroyIO(io);
            io = nullptr;
        }
    }

    void load(const std::string& path) {
        ck(axclrtEngineLoadFromFile(path.c_str(), &id), "LoadFromFile");
        loaded = true;
        ck(axclrtEngineCreateContext(id, &ctx), "CreateContext");
        ck(axclrtEngineGetIOInfo(id, &info), "GetIOInfo");
        allocate();
    }

    void borrow(const NpuSession& owner, uint32_t g) {
        id = owner.id;
        ctx = owner.ctx;
        info = owner.info;
        loaded = false;
        group = g;
        allocate();
    }

    void allocate() {
        ck(axclrtEngineCreateIO(info, &io), "CreateIO");
        uint32_t n_in = axclrtEngineGetNumInputs(info);
        in_bufs.reserve(n_in);
        for (uint32_t i = 0; i < n_in; ++i) {
            const char* name = axclrtEngineGetInputNameByIndex(info, i);
            size_t sz = axclrtEngineGetInputSizeByIndex(info, group, i);
            if (!name || !sz) throw std::runtime_error("Invalid NPU input tensor");
            in_map[name] = i;
            in_bufs.push_back(std::make_unique<DeviceBuffer>(sz));
            ck(axclrtEngineSetInputBufferByIndex(io, i, in_bufs.back()->p, sz), "SetInputBuffer");
        }
        uint32_t n_out = axclrtEngineGetNumOutputs(info);
        out_bufs.reserve(n_out);
        for (uint32_t i = 0; i < n_out; ++i) {
            const char* name = axclrtEngineGetOutputNameByIndex(info, i);
            size_t sz = axclrtEngineGetOutputSizeByIndex(info, group, i);
            if (!name || !sz) throw std::runtime_error("Invalid NPU output tensor");
            out_map[name] = i;
            out_bufs.push_back(std::make_unique<DeviceBuffer>(sz));
            ck(axclrtEngineSetOutputBufferByIndex(io, i, out_bufs.back()->p, sz), "SetOutputBuffer");
        }
    }

    uint32_t in_index(const std::string& name) const {
        auto it = in_map.find(name);
        if (it == in_map.end()) throw std::runtime_error("Missing input: " + name);
        return it->second;
    }

    uint32_t out_index(const std::string& name) const {
        auto it = out_map.find(name);
        if (it == out_map.end()) throw std::runtime_error("Missing output: " + name);
        return it->second;
    }

    void check_input(const std::string& name, int expected_dtype, size_t expected_bytes) const {
        uint32_t idx = in_index(name);
        axclrtEngineDataType dt{};
        ck(axclrtEngineGetInputDataType(info, idx, &dt), "GetInputDataType");
        if (static_cast<int>(dt) != expected_dtype || in_bufs[idx]->n != expected_bytes) {
            throw std::runtime_error(
                "Input contract mismatch for " + name + ": dtype=" + std::to_string(int(dt)) +
                " bytes=" + std::to_string(in_bufs[idx]->n));
        }
    }

    void check_output(const std::string& name, int expected_dtype, size_t expected_bytes) const {
        uint32_t idx = out_index(name);
        axclrtEngineDataType dt{};
        ck(axclrtEngineGetOutputDataType(info, idx, &dt), "GetOutputDataType");
        if (static_cast<int>(dt) != expected_dtype || out_bufs[idx]->n != expected_bytes) {
            throw std::runtime_error(
                "Output contract mismatch for " + name + ": dtype=" + std::to_string(int(dt)) +
                " bytes=" + std::to_string(out_bufs[idx]->n));
        }
    }

    void bind_input(const std::string& name, const DeviceBuffer& buf) {
        uint32_t idx = in_index(name);
        if (in_bufs[idx]->n != buf.n) {
            throw std::runtime_error("bind_input size mismatch for " + name);
        }
        ck(axclrtEngineSetInputBufferByIndex(io, idx, buf.p, buf.n), "BindSharedInput");
    }

    DeviceBuffer& in(const std::string& name) { return *in_bufs[in_index(name)]; }
    DeviceBuffer& out(const std::string& name) { return *out_bufs[out_index(name)]; }
    const DeviceBuffer& out(const std::string& name) const { return *out_bufs[out_index(name)]; }

    void run() { ck(axclrtEngineExecute(id, ctx, group, io), "axclrtEngineExecute"); }
};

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

struct TailLayer {
    MappedFile q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
    std::vector<float> input_norm, post_norm, q_bias, k_bias, v_bias;
    std::vector<float> inv_freq, k_cache, v_cache;
    std::vector<float> normed, q_buf, k_buf, v_buf, attn_out, o_buf, gate_buf, up_buf, mlp_buf, probs;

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
          k_cache(static_cast<size_t>(KV_HEADS) * KV_LEN * HEAD_DIM, 0.0f),
          v_cache(static_cast<size_t>(KV_HEADS) * KV_LEN * HEAD_DIM, 0.0f),
          normed(HIDDEN), q_buf(HIDDEN), k_buf(KV_DIM), v_buf(KV_DIM),
          attn_out(HIDDEN), o_buf(HIDDEN), gate_buf(INTERMEDIATE),
          up_buf(INTERMEDIATE), mlp_buf(HIDDEN), probs(KV_LEN) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            inv_freq[i] = 1.0f / std::pow(ROPE_THETA, static_cast<float>(2 * i) / HEAD_DIM);
        }
    }

    void reset() {
        std::fill(k_cache.begin(), k_cache.end(), 0.0f);
        std::fill(v_cache.begin(), v_cache.end(), 0.0f);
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

    void step(float* hidden, int pos, int threads, MatmulWorkspace& ws, double& attn_ms, double& mlp_ms) {
        auto ta0 = std::chrono::steady_clock::now();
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
            std::memcpy(k_cache.data() + (static_cast<size_t>(kh) * KV_LEN + pos) * HEAD_DIM,
                        k_buf.data() + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
            std::memcpy(v_cache.data() + (static_cast<size_t>(kh) * KV_LEN + pos) * HEAD_DIM,
                        v_buf.data() + kh * HEAD_DIM, HEAD_DIM * sizeof(float));
        }
        const int len = pos + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            const float* kc = k_cache.data() + static_cast<size_t>(kh) * KV_LEN * HEAD_DIM;
            const float* vc = v_cache.data() + static_cast<size_t>(kh) * KV_LEN * HEAD_DIM;
            for (int qg = 0; qg < Q_PER_KV; ++qg) {
                int qh = kh * Q_PER_KV + qg;
                const float* qh_ptr = q_buf.data() + qh * HEAD_DIM;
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
                float* oh_ptr = attn_out.data() + qh * HEAD_DIM;
                std::fill(oh_ptr, oh_ptr + HEAD_DIM, 0.0f);
                for (int p = 0; p < len; ++p) {
                    float w = probs[p] * inv_sum;
                    const float* vp = vc + p * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) oh_ptr[d] += w * vp[d];
                }
            }
        }
        int4_matvec_b1(o_proj.blocks(), attn_out.data(), o_buf.data(), HIDDEN, HIDDEN, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) hidden[i] += o_buf[i];
        attn_ms += ms_since(ta0);

        auto tm0 = std::chrono::steady_clock::now();
        rms_norm(hidden, post_norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(gate_proj.blocks(), normed.data(), gate_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        int4_matvec_b1(up_proj.blocks(), normed.data(), up_buf.data(), HIDDEN, INTERMEDIATE, threads, ws);
        for (int i = 0; i < INTERMEDIATE; ++i) {
            float g = gate_buf[i];
            float silu = g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)));
            gate_buf[i] = silu * up_buf[i];
        }
        int4_matvec_b1(down_proj.blocks(), gate_buf.data(), mlp_buf.data(), INTERMEDIATE, HIDDEN, threads, ws);
        for (int i = 0; i < HIDDEN; ++i) hidden[i] += mlp_buf[i];
        mlp_ms += ms_since(tm0);
    }
};

struct HeadModel {
    MappedFile weights;
    std::vector<float> norm;
    std::vector<float> normed;

    explicit HeadModel(const std::string& dir)
        : weights(dir + "/lm_head_int4.bin", static_cast<size_t>(VOCAB) * (HIDDEN / BLOCK) * sizeof(Block)),
          norm(load_f32_vec(dir + "/norm_fp32.bin", HIDDEN)),
          normed(HIDDEN) {}

    void run(const float* hidden, float* logits, int threads, MatmulWorkspace& ws) {
        rms_norm(hidden, norm.data(), normed.data(), HIDDEN);
        int4_matvec_b1(weights.blocks(), normed.data(), logits, HIDDEN, VOCAB, threads, ws);
    }
};

struct DecodeTimings {
    double h2d_ms = 0.0;
    double npu_exec_ms = 0.0;
    double npu_kv_d2d_ms = 0.0;
    double d2h_ms = 0.0;
    double cpu_tail_attn_ms = 0.0;
    double cpu_tail_mlp_ms = 0.0;
    double cpu_head_ms = 0.0;
};

struct Hybrid14B {
    MappedFile emb;
    std::vector<int> valid_ids;
    std::vector<std::unique_ptr<NpuSession>> npu_decode;
    std::vector<std::unique_ptr<NpuSession>> npu_prefill;
    std::vector<std::unique_ptr<TailLayer>> cpu_tail;
    HeadModel head;
    MatmulWorkspace ws;
    std::vector<float> logits;
    int threads = 2;
    int position = 0;

    Hybrid14B(const std::string& model_dir, const std::string& valid_ids_path, int n_threads)
        : emb(model_dir + "/model.embed_tokens.weight.bfloat16.bin", static_cast<size_t>(VOCAB) * HIDDEN * 2),
          valid_ids(read_ints(valid_ids_path)),
          head("models/cpu_head_int4"),
          ws(1, INTERMEDIATE),
          logits(VOCAB),
          threads(n_threads) {
        for (int l = RESIDENT_LAYERS; l < LAYERS; ++l) {
            cpu_tail.push_back(std::make_unique<TailLayer>("models/cpu_layers_int4/layer_" + std::to_string(l)));
        }
        try {
            for (int l = 0; l < RESIDENT_LAYERS; ++l) {
                auto dec = std::make_unique<NpuSession>();
                dec->load(model_dir + "/qwen2_p128_l" + std::to_string(l) + "_together.axmodel");
                dec->check_input("K_cache", 14, static_cast<size_t>(KV_LEN) * KV_DIM * 2);
                dec->check_input("V_cache", 14, static_cast<size_t>(KV_LEN) * KV_DIM * 2);
                dec->check_input("indices", 8, 4);
                dec->check_input("input", 14, HIDDEN * 2);
                dec->check_input("mask", 14, (KV_LEN + 1) * 2);
                dec->check_output("K_cache_out", 14, KV_DIM * 2);
                dec->check_output("V_cache_out", 14, KV_DIM * 2);
                dec->check_output("output", 14, HIDDEN * 2);

                auto pre = std::make_unique<NpuSession>();
                pre->borrow(*dec, 1);
                pre->check_input("indices", 8, PREFILL * 4);
                pre->check_input("input", 14, PREFILL * HIDDEN * 2);
                pre->check_input("mask", 14, PREFILL * PREFILL * 2);
                pre->check_output("K_cache_out", 14, PREFILL * KV_DIM * 2);
                pre->check_output("V_cache_out", 14, PREFILL * KV_DIM * 2);
                pre->check_output("output", 14, PREFILL * HIDDEN * 2);

                npu_decode.push_back(std::move(dec));
                npu_prefill.push_back(std::move(pre));
            }
            for (int l = 1; l < RESIDENT_LAYERS; ++l) {
                npu_decode[l]->bind_input("indices", npu_decode[0]->in("indices"));
                npu_decode[l]->bind_input("mask", npu_decode[0]->in("mask"));
                npu_decode[l]->bind_input("input", npu_decode[l - 1]->out("output"));

                npu_prefill[l]->bind_input("indices", npu_prefill[0]->in("indices"));
                npu_prefill[l]->bind_input("mask", npu_prefill[0]->in("mask"));
                npu_prefill[l]->bind_input("input", npu_prefill[l - 1]->out("output"));
            }
            reset();
        } catch (...) {
            detach_all();
            throw;
        }
    }

    void detach_all() {
        for (auto& s : npu_prefill) if (s) s->detach();
        for (auto& s : npu_decode) if (s) s->detach();
    }

    ~Hybrid14B() { detach_all(); }

    void reset() {
        position = 0;
        for (auto& l : cpu_tail) l->reset();
        for (auto& p : npu_prefill) {
            p->in("K_cache").zero();
            p->in("V_cache").zero();
        }
        for (auto& d : npu_decode) {
            d->in("K_cache").zero();
            d->in("V_cache").zero();
        }
    }

    int predict(const float* hidden) {
        head.run(hidden, logits.data(), threads, ws);
        float best = -INFINITY;
        int best_id = 0;
        for (int id : valid_ids) {
            float v = logits[id];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite logit");
            if (v > best) {
                best = v;
                best_id = id;
            }
        }
        return best_id;
    }

    int prefill(const std::vector<int>& ids) {
        if (ids.empty() || ids.size() > PREFILL) throw std::runtime_error("Prefill size out of 1..128");
        const int count = static_cast<int>(ids.size());
        std::vector<uint16_t> hidden_bf16(PREFILL * HIDDEN, 0);
        for (int i = 0; i < count; ++i) {
            const uint16_t* row = emb.u16() + static_cast<size_t>(ids[i]) * HIDDEN;
            std::memcpy(hidden_bf16.data() + static_cast<size_t>(i) * HIDDEN, row, HIDDEN * 2);
        }
        std::vector<uint32_t> indices(PREFILL);
        for (int i = 0; i < PREFILL; ++i) indices[i] = static_cast<uint32_t>(i);
        std::vector<uint16_t> mask(PREFILL * PREFILL, BF16_MASK_NEG);
        for (int r = 0; r < PREFILL; ++r) {
            for (int c = 0; c <= r; ++c) mask[r * PREFILL + c] = 0;
        }

        npu_prefill[0]->in("indices").put(indices.data(), indices.size() * 4);
        npu_prefill[0]->in("mask").put(mask.data(), mask.size() * 2);
        npu_prefill[0]->in("input").put(hidden_bf16.data(), hidden_bf16.size() * 2);

        const size_t kv_bytes = static_cast<size_t>(count) * KV_DIM * 2;
        for (int l = 0; l < RESIDENT_LAYERS; ++l) {
            npu_prefill[l]->run();
            npu_decode[l]->in("K_cache").zero();
            npu_decode[l]->in("V_cache").zero();
            d2d_slice(npu_decode[l]->in("K_cache"), 0, npu_prefill[l]->out("K_cache_out"), 0, kv_bytes);
            d2d_slice(npu_decode[l]->in("V_cache"), 0, npu_prefill[l]->out("V_cache_out"), 0, kv_bytes);
        }

        std::vector<uint16_t> tail_in_bf16(static_cast<size_t>(count) * HIDDEN);
        npu_prefill.back()->out("output").get(tail_in_bf16.data(), tail_in_bf16.size() * 2);

        std::vector<float> h(HIDDEN);
        double dummy_a = 0.0, dummy_m = 0.0;
        for (int t = 0; t < count; ++t) {
            for (int i = 0; i < HIDDEN; ++i) {
                uint32_t bits = static_cast<uint32_t>(tail_in_bf16[static_cast<size_t>(t) * HIDDEN + i]) << 16;
                std::memcpy(&h[i], &bits, 4);
            }
            for (auto& layer : cpu_tail) layer->step(h.data(), t, threads, ws, dummy_a, dummy_m);
        }
        position = count;
        return predict(h.data());
    }

    int decode(int token, DecodeTimings* tim = nullptr) {
        if (position >= KV_LEN) throw std::runtime_error("Context capacity reached");
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t idx = static_cast<uint32_t>(position);
        std::vector<uint16_t> mask(KV_LEN + 1, BF16_MASK_NEG);
        std::fill(mask.begin(), mask.begin() + position, 0);
        mask.back() = 0;
        const uint16_t* emb_row = emb.u16() + static_cast<size_t>(token) * HIDDEN;

        npu_decode[0]->in("indices").put(&idx, 4);
        npu_decode[0]->in("mask").put(mask.data(), mask.size() * 2);
        npu_decode[0]->in("input").put(emb_row, HIDDEN * 2);
        if (tim) tim->h2d_ms += ms_since(t0);

        const size_t slot_bytes = static_cast<size_t>(KV_DIM) * 2;
        const size_t dst_off = static_cast<size_t>(position) * slot_bytes;
        for (int l = 0; l < RESIDENT_LAYERS; ++l) {
            auto te0 = std::chrono::steady_clock::now();
            npu_decode[l]->run();
            if (tim) tim->npu_exec_ms += ms_since(te0);

            auto td0 = std::chrono::steady_clock::now();
            d2d_slice(npu_decode[l]->in("K_cache"), dst_off, npu_decode[l]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(npu_decode[l]->in("V_cache"), dst_off, npu_decode[l]->out("V_cache_out"), 0, slot_bytes);
            if (tim) tim->npu_kv_d2d_ms += ms_since(td0);
        }

        auto td2h0 = std::chrono::steady_clock::now();
        uint16_t out_bf16[HIDDEN];
        npu_decode.back()->out("output").get(out_bf16, HIDDEN * 2);
        if (tim) tim->d2h_ms += ms_since(td2h0);

        std::vector<float> h(HIDDEN);
        for (int i = 0; i < HIDDEN; ++i) {
            uint32_t bits = static_cast<uint32_t>(out_bf16[i]) << 16;
            std::memcpy(&h[i], &bits, 4);
        }
        double a_ms = 0.0, m_ms = 0.0;
        for (auto& layer : cpu_tail) layer->step(h.data(), position, threads, ws, a_ms, m_ms);
        if (tim) {
            tim->cpu_tail_attn_ms += a_ms;
            tim->cpu_tail_mlp_ms += m_ms;
        }
        position += 1;

        auto th0 = std::chrono::steady_clock::now();
        int next_tok = predict(h.data());
        if (tim) tim->cpu_head_ms += ms_since(th0);
        return next_tok;
    }
};

} // namespace

int main(int argc, char** argv) {
    int threads = 2;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--threads") threads = std::stoi(argv[i + 1]);
    }
    bool axcl_inited = false;
    bool engine_inited = false;
    int rc = 0;
    try {
        ck(axclInit(nullptr), "axclInit");
        axcl_inited = true;
        axclrtDeviceList dev_list{};
        ck(axclrtGetDeviceList(&dev_list), "axclrtGetDeviceList");
        if (!dev_list.num) throw std::runtime_error("No AXCL device found");
        ck(axclrtSetDevice(dev_list.devices[0]), "axclrtSetDevice");
        ck(axclrtEngineInit(AXCL_VNPU_DISABLE), "axclrtEngineInit");
        engine_inited = true;

        Hybrid14B model("models/qwen_coder_14b_s4_ctx1024", "benchmarks/m60/valid_ids_14b.txt", threads);
        std::cout << std::fixed << std::setprecision(3);

        auto prompt_add = read_ints("benchmarks/m60/prompt_add_numbers.ids");
        const std::vector<int> m59c_ref = {
            73594, 12669, 198, 750, 912, 32964, 2877, 11, 293,
            982, 262, 470, 264, 488, 293, 198, 73594, 151645
        };

        auto run_greedy = [&](const std::vector<int>& prompt, int limit, DecodeTimings* tim, double& ttft_s, double& dec_s) {
            model.reset();
            auto tp0 = std::chrono::steady_clock::now();
            int tok = model.prefill(prompt);
            ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

            std::vector<int> out;
            out.push_back(tok);
            auto td0 = std::chrono::steady_clock::now();
            while (static_cast<int>(out.size()) < limit && tok != 151643 && tok != 151645) {
                tok = model.decode(tok, tim);
                out.push_back(tok);
            }
            dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            return out;
        };

        double ttft1 = 0.0, dec1 = 0.0;
        auto r1 = run_greedy(prompt_add, 18, nullptr, ttft1, dec1);
        double ttft2 = 0.0, dec2 = 0.0;
        auto r2 = run_greedy(prompt_add, 18, nullptr, ttft2, dec2);

        std::cout << "THREADS=" << threads << "\n";
        std::cout << "ADD_NUMBERS_RUN1";
        for (int t : r1) std::cout << " " << t;
        std::cout << "\n";
        std::cout << "EXACT_M59C_MATCH=" << (r1 == m59c_ref ? "PASS" : "FAIL") << "\n";
        std::cout << "RESET_REPRO_MATCH=" << (r1 == r2 ? "PASS" : "FAIL") << "\n";
        std::cout << "ADD_NUMBERS_TTFT=" << ttft1 << " s, DECODE_17_STEPS=" << dec1
                  << " s (" << (17.0 / dec1) << " tok/s)\n";

        auto prompt_lru = read_ints("benchmarks/m60/prompt_lru_cache.ids");
        DecodeTimings tim{};
        double ttft3 = 0.0, dec3 = 0.0;
        auto r3 = run_greedy(prompt_lru, 33, &tim, ttft3, dec3);
        int decode_calls = static_cast<int>(r3.size()) - 1;
        double total_ms_per_tok = (dec3 * 1000.0) / decode_calls;
        std::cout << "LRU_CACHE prompt_len=" << prompt_lru.size()
                  << " returned=" << r3.size() << " decode_calls=" << decode_calls
                  << " ttft=" << ttft3 << " s\n";
        std::cout << "DECODE_WALL_MS_PER_TOK=" << total_ms_per_tok
                  << " DECODE_TOK_S=" << (1000.0 / total_ms_per_tok) << "\n";
        std::cout << "PHASE_MS_PER_TOK"
                  << " h2d=" << (tim.h2d_ms / decode_calls)
                  << " npu_exec=" << (tim.npu_exec_ms / decode_calls)
                  << " kv_d2d=" << (tim.npu_kv_d2d_ms / decode_calls)
                  << " d2h=" << (tim.d2h_ms / decode_calls)
                  << " cpu_attn=" << (tim.cpu_tail_attn_ms / decode_calls)
                  << " cpu_mlp=" << (tim.cpu_tail_mlp_ms / decode_calls)
                  << " cpu_head=" << (tim.cpu_head_ms / decode_calls) << "\n";

        if (r1 != m59c_ref || r1 != r2) rc = 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        rc = 1;
    }
    if (engine_inited) axclrtEngineFinalize();
    if (axcl_inited) axclFinalize();
    return rc;
}

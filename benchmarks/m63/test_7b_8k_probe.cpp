#include <axcl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int HIDDEN = 3584;
constexpr int KV_DIM = 512;
constexpr uint16_t BF16_MASK_NEG = 0xC780;

void ck(axclError e, const char* what) {
    if (e != 0) throw std::runtime_error(std::string(what) + ": error " + std::to_string(e));
}

int query_cmm_mib() {
    FILE* fp = popen("/usr/bin/axcl/axcl-smi", "r");
    if (!fp) throw std::runtime_error("popen axcl-smi failed");
    std::string out;
    char buf[512];
    while (fgets(buf, sizeof(buf), fp)) out += buf;
    pclose(fp);
    std::regex re(R"((\d+)\s*MiB\s*/\s*7040\s*MiB)");
    std::smatch m;
    if (!std::regex_search(out, m, re)) throw std::runtime_error("Cannot parse CMM from axcl-smi");
    return std::stoi(m[1].str());
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t rounding = 0x7FFF + ((u >> 16) & 1);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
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
            if (!cname || !sz) throw std::runtime_error("Invalid input");
            std::string name(cname);
            in_map[name] = i;
            in_sizes[i] = sz;

            if (kv_source && (name == "K_cache" || name == "V_cache")) {
                DeviceBuffer& src_buf = kv_source->in(name);
                if (sz > src_buf.n) throw std::runtime_error("Alias KV size exceeds source");
                ck(axclrtEngineSetInputBufferByIndex(io, i, src_buf.p, sz), "BindAliasKV");
            } else if (shared_l0 && (name == "indices" || name == "mask")) {
                DeviceBuffer& src_buf = shared_l0->in(name);
                if (sz != src_buf.n) throw std::runtime_error("Shared buffer size mismatch");
                ck(axclrtEngineSetInputBufferByIndex(io, i, src_buf.p, sz), "BindSharedIdxMask");
            } else if (prev_layer_same_group && name == "input") {
                DeviceBuffer& src_buf = prev_layer_same_group->out("output");
                if (sz != src_buf.n) throw std::runtime_error("Chained input size mismatch");
                ck(axclrtEngineSetInputBufferByIndex(io, i, src_buf.p, sz), "BindChainedInput");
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
            if (!cname || !sz) throw std::runtime_error("Invalid output");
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
        if (!ptr) throw std::runtime_error("Accessed unowned/aliased input directly: " + name);
        return *ptr;
    }
    DeviceBuffer& out(const std::string& name) { return *owned_out[out_map.at(name)]; }
    size_t in_bytes(const std::string& name) const { return in_sizes[in_map.at(name)]; }
    void run() { ck(axclrtEngineExecute(owner->id, owner->ctx, group, io), "Execute"); }
};

double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = bf16_to_f32(a[i]);
        double db = bf16_to_f32(b[i]);
        if (!std::isfinite(da) || !std::isfinite(db)) throw std::runtime_error("Non-finite BF16");
        double d = da - db;
        num += d * d;
        den += db * db;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

size_t bit_diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t cnt = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++cnt;
    }
    return cnt;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: test_kv_alias <probe_dir> <width>\n";
        return 1;
    }
    const std::string dir = argv[1];
    const int width = std::stoi(argv[2]);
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

        int cmm_idle = query_cmm_mib();
        ModelOwner m0, m1;
        m0.load(dir + "/qwen2_p" + std::to_string(width) + "_l0_together.axmodel");
        int cmm_l0 = query_cmm_mib();
        m1.load(dir + "/qwen2_p" + std::to_string(width) + "_l1_together.axmodel");
        int cmm_l1 = query_cmm_mib();

        std::vector<std::unique_ptr<AliasedSession>> g0, g1;
        // Group 0 (owns K_cache / V_cache)
        g0.push_back(std::make_unique<AliasedSession>(m0, 0, nullptr, nullptr, nullptr));
        g1.push_back(std::make_unique<AliasedSession>(m1, 0, nullptr, g0[0].get(), g0[0].get()));

        // Groups 1..num_groups-1: alias K_cache/V_cache to Group 0 for g>=2 (where size <= Group0 KV)
        for (int g = 1; g < m0.num_groups; ++g) {
            bool do_alias = (g >= 2);
            g0.push_back(std::make_unique<AliasedSession>(
                m0, g, do_alias ? g0[0].get() : nullptr, nullptr, nullptr));
            g1.push_back(std::make_unique<AliasedSession>(
                m1, g, do_alias ? g1[0].get() : nullptr, g0.back().get(), g0.back().get()));
        }

        int cmm_aliased = query_cmm_mib();
        double cmm_per_layer = (cmm_aliased - cmm_idle) / 2.0;
        int max_safe_layers = static_cast<int>(std::floor((7040.0 - cmm_idle - 180.0) / cmm_per_layer));
        double proj_28l_head = cmm_idle + 28.0 * cmm_per_layer + 550.0;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "ALIAS_PROBE=" << dir << " width=" << width << " groups=" << m0.num_groups
                  << " CMM_idle=" << cmm_idle << " CMM_load_l1=" << cmm_l1
                  << " CMM_aliased_io=" << cmm_aliased << " (+" << (cmm_aliased - cmm_l1) << " IO)"
                  << " total/layer=" << cmm_per_layer << " MiB"
                  << " proj_28l_plus_550M_head=" << proj_28l_head << " MiB"
                  << " max_safe_npu_layers=" << max_safe_layers
                  << " (cmm_est=" << (cmm_idle + max_safe_layers * cmm_per_layer) << " MiB)\n";

        const int kv_len = static_cast<int>(g0[0]->in_bytes("K_cache") / (KV_DIM * 2));
        const int prefix_len = 16;
        const size_t slot_bytes = KV_DIM * 2;

        // Prefill 16 deterministic tokens via group 0
        g0[0]->in("K_cache").zero();
        g0[0]->in("V_cache").zero();
        g1[0]->in("K_cache").zero();
        g1[0]->in("V_cache").zero();

        for (int p = 0; p < prefix_len; ++p) {
            uint32_t idx = static_cast<uint32_t>(p);
            std::vector<uint16_t> mask(kv_len + 1, BF16_MASK_NEG);
            std::fill(mask.begin(), mask.begin() + p, 0);
            mask.back() = 0;
            std::vector<uint16_t> x(HIDDEN);
            for (int i = 0; i < HIDDEN; ++i) x[i] = f32_to_bf16(0.15f * std::sin(0.03f * (i + 1) + 0.5f * (p + 1)));
            g0[0]->in("indices").put(&idx, 4);
            g0[0]->in("mask").put(mask.data(), mask.size() * 2);
            g0[0]->in("input").put(x.data(), x.size() * 2);
            g0[0]->run();
            g1[0]->run();
            d2d_slice(g0[0]->in("K_cache"), p * slot_bytes, g0[0]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(g0[0]->in("V_cache"), p * slot_bytes, g0[0]->out("V_cache_out"), 0, slot_bytes);
            d2d_slice(g1[0]->in("K_cache"), p * slot_bytes, g1[0]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(g1[0]->in("V_cache"), p * slot_bytes, g1[0]->out("V_cache_out"), 0, slot_bytes);
        }

        // Save exact prefix KV snapshot (slots 0..15)
        std::vector<uint16_t> snap_k0(prefix_len * KV_DIM), snap_v0(prefix_len * KV_DIM);
        std::vector<uint16_t> snap_k1(prefix_len * KV_DIM), snap_v1(prefix_len * KV_DIM);
        g0[0]->in("K_cache").get(snap_k0.data(), prefix_len * slot_bytes);
        g0[0]->in("V_cache").get(snap_v0.data(), prefix_len * slot_bytes);
        g1[0]->in("K_cache").get(snap_k1.data(), prefix_len * slot_bytes);
        g1[0]->in("V_cache").get(snap_v1.data(), prefix_len * slot_bytes);

        std::vector<uint16_t> test_x(width * HIDDEN);
        for (int r = 0; r < width; ++r) {
            for (int i = 0; i < HIDDEN; ++i) {
                test_x[r * HIDDEN + i] = f32_to_bf16(0.15f * std::cos(0.02f * (i + 1) + 0.4f * (r + 1)));
            }
        }

        // Sequential reference on group 0
        std::vector<uint16_t> seq_out(width * HIDDEN), seq_k(width * KV_DIM), seq_v(width * KV_DIM);
        for (int r = 0; r < width; ++r) {
            int p = prefix_len + r;
            uint32_t idx = static_cast<uint32_t>(p);
            std::vector<uint16_t> mask(kv_len + 1, BF16_MASK_NEG);
            std::fill(mask.begin(), mask.begin() + p, 0);
            mask.back() = 0;
            g0[0]->in("indices").put(&idx, 4);
            g0[0]->in("mask").put(mask.data(), mask.size() * 2);
            g0[0]->in("input").put(test_x.data() + r * HIDDEN, HIDDEN * 2);
            g0[0]->run();
            g1[0]->run();
            d2d_slice(g0[0]->in("K_cache"), p * slot_bytes, g0[0]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(g0[0]->in("V_cache"), p * slot_bytes, g0[0]->out("V_cache_out"), 0, slot_bytes);
            d2d_slice(g1[0]->in("K_cache"), p * slot_bytes, g1[0]->out("K_cache_out"), 0, slot_bytes);
            d2d_slice(g1[0]->in("V_cache"), p * slot_bytes, g1[0]->out("V_cache_out"), 0, slot_bytes);
            g1[0]->out("output").get(seq_out.data() + r * HIDDEN, HIDDEN * 2);
            g1[0]->out("K_cache_out").get(seq_k.data() + r * KV_DIM, KV_DIM * 2);
            g1[0]->out("V_cache_out").get(seq_v.data() + r * KV_DIM, KV_DIM * 2);
        }

        // Restore clean prefix (slots 16..end zeroed)
        auto restore_clean = [&]() {
            g0[0]->in("K_cache").zero(); g0[0]->in("V_cache").zero();
            g1[0]->in("K_cache").zero(); g1[0]->in("V_cache").zero();
            g0[0]->in("K_cache").put(snap_k0.data(), prefix_len * slot_bytes);
            g0[0]->in("V_cache").put(snap_v0.data(), prefix_len * slot_bytes);
            g1[0]->in("K_cache").put(snap_k1.data(), prefix_len * slot_bytes);
            g1[0]->in("V_cache").put(snap_v1.data(), prefix_len * slot_bytes);
        };

        std::vector<uint16_t> clean_g2_out, clean_g2_k, clean_g2_v;

        // Test every aliased verification group g >= 2
        for (int g = 2; g < m0.num_groups; ++g) {
            restore_clean();
            int cap = static_cast<int>(g0[g]->in_bytes("K_cache") / slot_bytes);
            std::vector<uint32_t> b_idx(width);
            int stride = cap + width;
            std::vector<uint16_t> b_mask(width * stride, BF16_MASK_NEG);
            for (int r = 0; r < width; ++r) {
                b_idx[r] = static_cast<uint32_t>(prefix_len + r);
                std::fill(b_mask.begin() + r * stride, b_mask.begin() + r * stride + prefix_len, 0);
                std::fill(b_mask.begin() + r * stride + cap, b_mask.begin() + r * stride + cap + r + 1, 0);
            }
            g0[g]->in("indices").put(b_idx.data(), b_idx.size() * 4);
            g0[g]->in("mask").put(b_mask.data(), b_mask.size() * 2);
            g0[g]->in("input").put(test_x.data(), test_x.size() * 2);
            g0[g]->run();
            g1[g]->run();

            std::vector<uint16_t> bout(width * HIDDEN), bk(width * KV_DIM), bv(width * KV_DIM);
            g1[g]->out("output").get(bout.data(), bout.size() * 2);
            g1[g]->out("K_cache_out").get(bk.data(), bk.size() * 2);
            g1[g]->out("V_cache_out").get(bv.data(), bv.size() * 2);

            std::cout << "  TEST_A aliased group=" << g << " cap=" << cap
                      << " rel_l2(out/k/v)=" << rel_l2_bf16(bout, seq_out)
                      << "/" << rel_l2_bf16(bk, seq_k)
                      << "/" << rel_l2_bf16(bv, seq_v) << "\n";

            if (g == 2) {
                clean_g2_out = bout;
                clean_g2_k = bk;
                clean_g2_v = bv;
            }
        }

        // Test B: non-zero masked suffix (slots 16..511 filled with ±2.0 BF16) on aliased group 2
        restore_clean();
        {
            const int cap2 = static_cast<int>(g0[2]->in_bytes("K_cache") / slot_bytes);
            std::vector<uint16_t> poison((cap2 - prefix_len) * KV_DIM);
            for (size_t i = 0; i < poison.size(); ++i) poison[i] = (i & 1) ? 0x4000 : 0xC000;
            g0[0]->in("K_cache").put(poison.data(), poison.size() * 2, prefix_len * slot_bytes);
            g0[0]->in("V_cache").put(poison.data(), poison.size() * 2, prefix_len * slot_bytes);
            g1[0]->in("K_cache").put(poison.data(), poison.size() * 2, prefix_len * slot_bytes);
            g1[0]->in("V_cache").put(poison.data(), poison.size() * 2, prefix_len * slot_bytes);

            g0[2]->run();
            g1[2]->run();

            std::vector<uint16_t> dout(width * HIDDEN), dk(width * KV_DIM), dv(width * KV_DIM);
            g1[2]->out("output").get(dout.data(), dout.size() * 2);
            g1[2]->out("K_cache_out").get(dk.data(), dk.size() * 2);
            g1[2]->out("V_cache_out").get(dv.data(), dv.size() * 2);

            std::vector<uint16_t> post_k0(prefix_len * KV_DIM), post_k1(prefix_len * KV_DIM);
            g0[0]->in("K_cache").get(post_k0.data(), prefix_len * slot_bytes);
            g1[0]->in("K_cache").get(post_k1.data(), prefix_len * slot_bytes);

            size_t bd = bit_diffs(dout, clean_g2_out) + bit_diffs(dk, clean_g2_k) + bit_diffs(dv, clean_g2_v);
            size_t pk_diff = bit_diffs(post_k0, snap_k0) + bit_diffs(post_k1, snap_k1);
            std::cout << "  TEST_B nonzero_suffix_bit_diffs=" << bd
                      << " prefix_immutable_diffs=" << pk_diff
                      << " status=" << (bd == 0 && pk_diff == 0 ? "PASS" : "FAIL") << "\n";
            if (bd != 0 || pk_diff != 0) rc = 2;
        }

        // Timing: zero-copy aliased exec vs exec + commit-only
        const size_t commit_bytes = static_cast<size_t>(width) * slot_bytes;
        for (int g = 2; g < m0.num_groups; ++g) {
            int cap = static_cast<int>(g0[g]->in_bytes("K_cache") / slot_bytes);
            for (int it = 0; it < 3; ++it) { g0[g]->run(); g1[g]->run(); }
            std::vector<double> exec_s, comm_s;
            for (int it = 0; it < 20; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                g0[g]->run(); g1[g]->run();
                exec_s.push_back(ms_since(t0) / 2.0);
            }
            for (int it = 0; it < 20; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                g0[g]->run(); g1[g]->run();
                d2d_slice(g0[0]->in("K_cache"), prefix_len * slot_bytes, g0[g]->out("K_cache_out"), 0, commit_bytes);
                d2d_slice(g0[0]->in("V_cache"), prefix_len * slot_bytes, g0[g]->out("V_cache_out"), 0, commit_bytes);
                d2d_slice(g1[0]->in("K_cache"), prefix_len * slot_bytes, g1[g]->out("K_cache_out"), 0, commit_bytes);
                d2d_slice(g1[0]->in("V_cache"), prefix_len * slot_bytes, g1[g]->out("V_cache_out"), 0, commit_bytes);
                comm_s.push_back(ms_since(t0) / 2.0);
            }
            double em = 0.0, cm = 0.0;
            for (double v : exec_s) em += v;
            for (double v : comm_s) cm += v;
            std::sort(exec_s.begin(), exec_s.end());
            std::sort(comm_s.begin(), comm_s.end());
            std::cout << "  TIMING_ALIASED group=" << g << " cap=" << cap
                      << " exec_ms/layer=" << (em / 20.0) << " (med=" << exec_s[10] << ")"
                      << " exec+commit_ms/layer=" << (cm / 20.0) << " (med=" << comm_s[10] << ")\n";
        }

        for (auto& s : g1) s->detach();
        for (auto& s : g0) s->detach();
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        rc = 1;
    }
    if (engine_inited) axclrtEngineFinalize();
    if (axcl_inited) axclFinalize();
    return rc;
}

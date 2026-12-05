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

constexpr int HIDDEN = 5120;
constexpr int KV_DIM = 1024;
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

struct GroupSession {
    const ModelOwner* owner = nullptr;
    uint32_t group = 0;
    axclrtEngineIO io = nullptr;
    std::vector<std::unique_ptr<DeviceBuffer>> in_bufs, out_bufs;
    std::unordered_map<std::string, uint32_t> in_map, out_map;

    GroupSession(const ModelOwner& m, uint32_t g) : owner(&m), group(g) {
        ck(axclrtEngineCreateIO(owner->info, &io), "CreateIO");
        uint32_t n_in = axclrtEngineGetNumInputs(owner->info);
        for (uint32_t i = 0; i < n_in; ++i) {
            const char* name = axclrtEngineGetInputNameByIndex(owner->info, i);
            size_t sz = axclrtEngineGetInputSizeByIndex(owner->info, group, i);
            if (!name || !sz) throw std::runtime_error("Invalid input tensor");
            in_map[name] = i;
            in_bufs.push_back(std::make_unique<DeviceBuffer>(sz));
            ck(axclrtEngineSetInputBufferByIndex(io, i, in_bufs.back()->p, sz), "SetInputBuffer");
        }
        uint32_t n_out = axclrtEngineGetNumOutputs(owner->info);
        for (uint32_t i = 0; i < n_out; ++i) {
            const char* name = axclrtEngineGetOutputNameByIndex(owner->info, i);
            size_t sz = axclrtEngineGetOutputSizeByIndex(owner->info, group, i);
            if (!name || !sz) throw std::runtime_error("Invalid output tensor");
            out_map[name] = i;
            out_bufs.push_back(std::make_unique<DeviceBuffer>(sz));
            ck(axclrtEngineSetOutputBufferByIndex(io, i, out_bufs.back()->p, sz), "SetOutputBuffer");
        }
    }

    ~GroupSession() { detach(); }
    void detach() {
        if (io) {
            axclrtEngineDestroyIO(io);
            io = nullptr;
        }
    }

    DeviceBuffer& in(const std::string& name) { return *in_bufs[in_map.at(name)]; }
    DeviceBuffer& out(const std::string& name) { return *out_bufs[out_map.at(name)]; }
    const DeviceBuffer& out(const std::string& name) const { return *out_bufs[out_map.at(name)]; }

    void bind_input(const std::string& name, const DeviceBuffer& buf) {
        uint32_t idx = in_map.at(name);
        if (in_bufs[idx]->n != buf.n) throw std::runtime_error("bind size mismatch for " + name);
        ck(axclrtEngineSetInputBufferByIndex(io, idx, buf.p, buf.n), "BindInput");
    }

    void run() { ck(axclrtEngineExecute(owner->id, owner->ctx, group, io), "Execute"); }
};

void check_bf16_finite(const DeviceBuffer& buf, const std::string& label) {
    std::vector<uint16_t> host(buf.n / 2);
    buf.get(host.data(), buf.n);
    for (size_t i = 0; i < host.size(); ++i) {
        if (!std::isfinite(bf16_to_f32(host[i]))) {
            throw std::runtime_error("Non-finite BF16 in " + label);
        }
    }
}

double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) throw std::runtime_error("rel_l2 size mismatch");
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = bf16_to_f32(a[i]);
        double db = bf16_to_f32(b[i]);
        double d = da - db;
        num += d * d;
        den += db * db;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: bench_m61_probe <probe_dir> <width>\n";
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

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "PROBE=" << dir << " width=" << width
                  << " groups=" << m0.num_groups
                  << " CMM_idle=" << cmm_idle
                  << " CMM_l0=" << cmm_l0 << " (+" << (cmm_l0 - cmm_idle) << ")"
                  << " CMM_l1=" << cmm_l1 << " (+" << (cmm_l1 - cmm_l0) << ")\n";

        for (int g = 0; g < m0.num_groups; ++g) {
            std::cout << "  Group " << g << ":";
            uint32_t ni = axclrtEngineGetNumInputs(m0.info);
            for (uint32_t i = 0; i < ni; ++i) {
                axclrtEngineDataType dt{};
                ck(axclrtEngineGetInputDataType(m0.info, i, &dt), "dt");
                std::cout << " IN(" << axclrtEngineGetInputNameByIndex(m0.info, i)
                          << ":" << axclrtEngineGetInputSizeByIndex(m0.info, g, i) << ",dt=" << int(dt) << ")";
            }
            uint32_t no = axclrtEngineGetNumOutputs(m0.info);
            for (uint32_t i = 0; i < no; ++i) {
                axclrtEngineDataType dt{};
                ck(axclrtEngineGetOutputDataType(m0.info, i, &dt), "dt");
                std::cout << " OUT(" << axclrtEngineGetOutputNameByIndex(m0.info, i)
                          << ":" << axclrtEngineGetOutputSizeByIndex(m0.info, g, i) << ",dt=" << int(dt) << ")";
            }
            std::cout << "\n";
        }

        // Create group 0 decode sessions first
        std::vector<std::unique_ptr<GroupSession>> groups0, groups1;
        for (int g = 0; g < m0.num_groups; ++g) {
            groups0.push_back(std::make_unique<GroupSession>(m0, g));
            groups1.push_back(std::make_unique<GroupSession>(m1, g));
            groups1.back()->bind_input("indices", groups0.back()->in("indices"));
            groups1.back()->bind_input("mask", groups0.back()->in("mask"));
            groups1.back()->bind_input("input", groups0.back()->out("output"));
        }

        const int kv_len = static_cast<int>(groups0[0]->in("K_cache").n / (KV_DIM * 2));
        int cmm_after_io = query_cmm_mib();
        std::cout << "  Detected kv_len=" << kv_len
                  << " CMM_after_io=" << cmm_after_io
                  << " (+" << (cmm_after_io - cmm_l1) << " IO, total/layer="
                  << ((cmm_after_io - cmm_idle) / 2.0) << ")\n";

        // Benchmark each group
        int cap512_group = -1;
        for (int g = 0; g < m0.num_groups; ++g) {
            auto& s0 = *groups0[g];
            auto& s1 = *groups1[g];
            s0.in("K_cache").zero();
            s0.in("V_cache").zero();
            s1.in("K_cache").zero();
            s1.in("V_cache").zero();

            const int w = (g == 0) ? 1 : width;
            const int cap = (g == 0) ? kv_len : (s0.in("K_cache").n == HIDDEN * 2 || s0.in("K_cache").n <= KV_DIM * 2 ? 0 : static_cast<int>(s0.in("K_cache").n / (KV_DIM * 2)));
            if (cap == 512 && g > 0) cap512_group = g;

            std::vector<uint32_t> idx(w);
            for (int r = 0; r < w; ++r) idx[r] = (g == 0) ? 64u : static_cast<uint32_t>(64 + r);
            s0.in("indices").put(idx.data(), idx.size() * 4);

            std::vector<uint16_t> mask(s0.in("mask").n / 2, 0);
            s0.in("mask").put(mask.data(), mask.size() * 2);

            std::vector<uint16_t> inp(w * HIDDEN);
            for (size_t i = 0; i < inp.size(); ++i) inp[i] = f32_to_bf16(0.1f * std::sin(0.01f * i));
            s0.in("input").put(inp.data(), inp.size() * 2);

            // Warmup
            for (int it = 0; it < 3; ++it) { s0.run(); s1.run(); }
            check_bf16_finite(s1.out("output"), "output_g" + std::to_string(g));
            check_bf16_finite(s1.out("K_cache_out"), "k_out_g" + std::to_string(g));
            check_bf16_finite(s1.out("V_cache_out"), "v_out_g" + std::to_string(g));

            std::vector<double> exec_samples, full_samples;
            const size_t copy_in_bytes = (g >= 1 && cap > 0) ? static_cast<size_t>(cap) * KV_DIM * 2 : 0;
            const size_t commit_bytes = static_cast<size_t>(w) * KV_DIM * 2;
            for (int it = 0; it < 20; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                s0.run();
                s1.run();
                exec_samples.push_back(ms_since(t0) / 2.0);
            }
            for (int it = 0; it < 20; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                if (g >= 1 && cap > 0) {
                    d2d_slice(s0.in("K_cache"), 0, groups0[0]->in("K_cache"), 0, copy_in_bytes);
                    d2d_slice(s0.in("V_cache"), 0, groups0[0]->in("V_cache"), 0, copy_in_bytes);
                    d2d_slice(s1.in("K_cache"), 0, groups1[0]->in("K_cache"), 0, copy_in_bytes);
                    d2d_slice(s1.in("V_cache"), 0, groups1[0]->in("V_cache"), 0, copy_in_bytes);
                }
                s0.run();
                s1.run();
                d2d_slice(groups0[0]->in("K_cache"), 64 * KV_DIM * 2, s0.out("K_cache_out"), 0, commit_bytes);
                d2d_slice(groups0[0]->in("V_cache"), 64 * KV_DIM * 2, s0.out("V_cache_out"), 0, commit_bytes);
                d2d_slice(groups1[0]->in("K_cache"), 64 * KV_DIM * 2, s1.out("K_cache_out"), 0, commit_bytes);
                d2d_slice(groups1[0]->in("V_cache"), 64 * KV_DIM * 2, s1.out("V_cache_out"), 0, commit_bytes);
                full_samples.push_back(ms_since(t0) / 2.0);
            }
            std::sort(exec_samples.begin(), exec_samples.end());
            std::sort(full_samples.begin(), full_samples.end());
            double exec_mean = 0.0, full_mean = 0.0;
            for (double v : exec_samples) exec_mean += v;
            for (double v : full_samples) full_mean += v;
            exec_mean /= exec_samples.size();
            full_mean /= full_samples.size();

            std::cout << "  TIMING group=" << g << " w=" << w << " cap=" << cap
                      << " exec_ms/layer=" << exec_mean << " (med=" << exec_samples[10] << ")"
                      << " full_d2d_ms/layer=" << full_mean << " (med=" << full_samples[10] << ")"
                      << " finite=PASS\n";
        }

        // Numerical consistency check: sequential group 0 vs batch cap=512
        if (cap512_group > 0) {
            auto& d0 = *groups0[0];
            auto& d1 = *groups1[0];
            auto& b0 = *groups0[cap512_group];
            auto& b1 = *groups1[cap512_group];
            d0.in("K_cache").zero(); d0.in("V_cache").zero();
            d1.in("K_cache").zero(); d1.in("V_cache").zero();
            b0.in("K_cache").zero(); b0.in("V_cache").zero();
            b1.in("K_cache").zero(); b1.in("V_cache").zero();

            const int prefix_len = 16;
            const size_t slot_bytes = KV_DIM * 2;
            for (int p = 0; p < prefix_len; ++p) {
                uint32_t idx = static_cast<uint32_t>(p);
                std::vector<uint16_t> mask(kv_len + 1, BF16_MASK_NEG);
                std::fill(mask.begin(), mask.begin() + p, 0);
                mask.back() = 0;
                std::vector<uint16_t> x(HIDDEN);
                for (int i = 0; i < HIDDEN; ++i) x[i] = f32_to_bf16(0.15f * std::sin(0.03f * (i + 1) + 0.5f * (p + 1)));
                d0.in("indices").put(&idx, 4);
                d0.in("mask").put(mask.data(), mask.size() * 2);
                d0.in("input").put(x.data(), x.size() * 2);
                d0.run();
                d1.run();
                d2d_slice(d0.in("K_cache"), p * slot_bytes, d0.out("K_cache_out"), 0, slot_bytes);
                d2d_slice(d0.in("V_cache"), p * slot_bytes, d0.out("V_cache_out"), 0, slot_bytes);
                d2d_slice(d1.in("K_cache"), p * slot_bytes, d1.out("K_cache_out"), 0, slot_bytes);
                d2d_slice(d1.in("V_cache"), p * slot_bytes, d1.out("V_cache_out"), 0, slot_bytes);
            }

            // Copy prefix KV to batch cap=512 BEFORE sequential steps mutate decode cache
            d2d_slice(b0.in("K_cache"), 0, d0.in("K_cache"), 0, prefix_len * slot_bytes);
            d2d_slice(b0.in("V_cache"), 0, d0.in("V_cache"), 0, prefix_len * slot_bytes);
            d2d_slice(b1.in("K_cache"), 0, d1.in("K_cache"), 0, prefix_len * slot_bytes);
            d2d_slice(b1.in("V_cache"), 0, d1.in("V_cache"), 0, prefix_len * slot_bytes);

            std::vector<uint16_t> test_x(width * HIDDEN);
            for (int r = 0; r < width; ++r) {
                for (int i = 0; i < HIDDEN; ++i) {
                    test_x[r * HIDDEN + i] = f32_to_bf16(0.15f * std::cos(0.02f * (i + 1) + 0.4f * (r + 1)));
                }
            }

            // Sequential reference
            std::vector<uint16_t> seq_out(width * HIDDEN), seq_k(width * KV_DIM), seq_v(width * KV_DIM);
            for (int r = 0; r < width; ++r) {
                int p = prefix_len + r;
                uint32_t idx = static_cast<uint32_t>(p);
                std::vector<uint16_t> mask(kv_len + 1, BF16_MASK_NEG);
                std::fill(mask.begin(), mask.begin() + p, 0);
                mask.back() = 0;
                d0.in("indices").put(&idx, 4);
                d0.in("mask").put(mask.data(), mask.size() * 2);
                d0.in("input").put(test_x.data() + r * HIDDEN, HIDDEN * 2);
                d0.run();
                d1.run();
                d2d_slice(d0.in("K_cache"), p * slot_bytes, d0.out("K_cache_out"), 0, slot_bytes);
                d2d_slice(d0.in("V_cache"), p * slot_bytes, d0.out("V_cache_out"), 0, slot_bytes);
                d2d_slice(d1.in("K_cache"), p * slot_bytes, d1.out("K_cache_out"), 0, slot_bytes);
                d2d_slice(d1.in("V_cache"), p * slot_bytes, d1.out("V_cache_out"), 0, slot_bytes);
                d1.out("output").get(seq_out.data() + r * HIDDEN, HIDDEN * 2);
                d1.out("K_cache_out").get(seq_k.data() + r * KV_DIM, KV_DIM * 2);
                d1.out("V_cache_out").get(seq_v.data() + r * KV_DIM, KV_DIM * 2);
            }

            // Batch width-W run
            std::vector<uint32_t> b_idx(width);
            const int mask_stride = 512 + width;
            std::vector<uint16_t> b_mask(width * mask_stride, BF16_MASK_NEG);
            for (int r = 0; r < width; ++r) {
                b_idx[r] = static_cast<uint32_t>(prefix_len + r);
                std::fill(b_mask.begin() + r * mask_stride, b_mask.begin() + r * mask_stride + prefix_len, 0);
                std::fill(b_mask.begin() + r * mask_stride + 512, b_mask.begin() + r * mask_stride + 512 + r + 1, 0);
            }
            b0.in("indices").put(b_idx.data(), b_idx.size() * 4);
            b0.in("mask").put(b_mask.data(), b_mask.size() * 2);
            b0.in("input").put(test_x.data(), test_x.size() * 2);
            b0.run();
            b1.run();

            std::vector<uint16_t> bat_out(width * HIDDEN), bat_k(width * KV_DIM), bat_v(width * KV_DIM);
            b1.out("output").get(bat_out.data(), bat_out.size() * 2);
            b1.out("K_cache_out").get(bat_k.data(), bat_k.size() * 2);
            b1.out("V_cache_out").get(bat_v.data(), bat_v.size() * 2);

            std::cout << "  CONSISTENCY_CAP512 l1_output_rel_l2=" << rel_l2_bf16(bat_out, seq_out)
                      << " l1_k_rel_l2=" << rel_l2_bf16(bat_k, seq_k)
                      << " l1_v_rel_l2=" << rel_l2_bf16(bat_v, seq_v) << "\n";
        }

        for (auto& g : groups1) g->detach();
        for (auto& g : groups0) g->detach();
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        rc = 1;
    }
    if (engine_inited) axclrtEngineFinalize();
    if (axcl_inited) axclFinalize();
    return rc;
}

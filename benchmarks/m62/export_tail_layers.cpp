#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int BLOCK = 32;
constexpr int HIDDEN = 5120;
constexpr int INTERMEDIATE = 13824;
constexpr int KV_DIM = 1024;

struct Block {
    float scale;
    uint8_t q[16];
};
static_assert(sizeof(Block) == 20, "Block must be 20 bytes");

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    char peek() {
        skip_ws();
        if (i >= s.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return s[i];
    }

    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' got '" + s[i] + "'");
        }
        ++i;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return out;
            if (c == '\\') {
                char e = s[i++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    unsigned cp = std::stoul(s.substr(i, 4), nullptr, 16);
                    i += 4;
                    out.push_back(cp < 128 ? static_cast<char>(cp) : '?');
                } else {
                    throw std::runtime_error("Unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }

    uint64_t parse_uint() {
        skip_ws();
        size_t start = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == start) throw std::runtime_error("Expected integer");
        return std::stoull(s.substr(start, i - start));
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++i;
            if (peek() == '}') { ++i; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { ++i; continue; }
                expect('}');
                return;
            }
        } else if (c == '[') {
            ++i;
            if (peek() == ']') { ++i; return; }
            while (true) {
                skip_value();
                if (peek() == ',') { ++i; continue; }
                expect(']');
                return;
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    std::map<std::string, std::string> parse_weight_map_obj() {
        std::map<std::string, std::string> wm;
        expect('{');
        if (peek() == '}') { ++i; return wm; }
        while (true) {
            std::string k = parse_string();
            expect(':');
            wm[k] = parse_string();
            if (peek() == ',') { ++i; continue; }
            expect('}');
            break;
        }
        return wm;
    }

    std::map<std::string, std::string> parse_index() {
        std::map<std::string, std::string> wm;
        expect('{');
        if (peek() == '}') { ++i; return wm; }
        while (true) {
            std::string k = parse_string();
            expect(':');
            if (k == "weight_map") {
                wm = parse_weight_map_obj();
            } else {
                skip_value();
            }
            if (peek() == ',') { ++i; continue; }
            expect('}');
            break;
        }
        return wm;
    }

    TensorMeta parse_tensor_meta() {
        TensorMeta m;
        expect('{');
        if (peek() != '}') {
            while (true) {
                std::string k = parse_string();
                expect(':');
                if (k == "dtype") {
                    m.dtype = parse_string();
                } else if (k == "shape") {
                    expect('[');
                    if (peek() != ']') {
                        while (true) {
                            m.shape.push_back(static_cast<int64_t>(parse_uint()));
                            if (peek() == ',') { ++i; continue; }
                            expect(']');
                            break;
                        }
                    } else {
                        ++i;
                    }
                } else if (k == "data_offsets") {
                    expect('[');
                    m.start = parse_uint();
                    expect(',');
                    m.end = parse_uint();
                    expect(']');
                } else {
                    skip_value();
                }
                if (peek() == ',') { ++i; continue; }
                expect('}');
                break;
            }
        } else {
            ++i;
        }
        return m;
    }

    std::map<std::string, TensorMeta> parse_shard_header() {
        std::map<std::string, TensorMeta> out;
        expect('{');
        if (peek() == '}') { ++i; return out; }
        while (true) {
            std::string k = parse_string();
            expect(':');
            if (k == "__metadata__") {
                skip_value();
            } else {
                out[k] = parse_tensor_meta();
            }
            if (peek() == ',') { ++i; continue; }
            expect('}');
            break;
        }
        return out;
    }
};

struct ShardReader {
    std::ifstream in;
    uint64_t data_base = 0;
    std::map<std::string, TensorMeta> metas;

    explicit ShardReader(const fs::path& p) : in(p, std::ios::binary) {
        if (!in) throw std::runtime_error("Cannot open shard: " + p.string());
        uint64_t hdr_len = 0;
        if (!in.read(reinterpret_cast<char*>(&hdr_len), 8)) throw std::runtime_error("Bad hdr len");
        std::string hdr(hdr_len, '\0');
        if (!in.read(hdr.data(), hdr_len)) throw std::runtime_error("Bad hdr");
        data_base = 8 + hdr_len;
        JsonParser parser{hdr};
        metas = parser.parse_shard_header();
    }

    std::vector<uint16_t> read_bf16(const std::string& name, const std::vector<int64_t>& expected_shape) {
        auto it = metas.find(name);
        if (it == metas.end()) throw std::runtime_error("Missing tensor: " + name);
        const TensorMeta& m = it->second;
        if (m.dtype != "BF16" || m.shape != expected_shape) {
            throw std::runtime_error("Dtype/shape mismatch for " + name);
        }
        size_t n = 1;
        for (int64_t d : expected_shape) n *= static_cast<size_t>(d);
        if (m.end - m.start != n * 2) throw std::runtime_error("Byte size mismatch for " + name);
        std::vector<uint16_t> raw(n);
        in.seekg(static_cast<std::streamoff>(data_base + m.start));
        if (!in.read(reinterpret_cast<char*>(raw.data()), n * 2)) throw std::runtime_error("Read failed: " + name);
        return raw;
    }
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<Block> quantize_int4(const std::vector<uint16_t>& raw, int64_t rows, int64_t cols, double& rel_rmse) {
    const int64_t blocks_per_row = cols / BLOCK;
    std::vector<Block> blocks(static_cast<size_t>(rows) * blocks_per_row);
    double sq_err = 0.0, sq_ref = 0.0;
    float w_row[BLOCK];

    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t* src = raw.data() + static_cast<size_t>(r) * cols;
        Block* dst = blocks.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            float min_w = 0.0f, max_w = 0.0f;
            for (int j = 0; j < BLOCK; ++j) {
                float w = bf16_to_f32(src[b * BLOCK + j]);
                if (!std::isfinite(w)) throw std::runtime_error("Non-finite weight");
                w_row[j] = w;
                min_w = std::min(min_w, w);
                max_w = std::max(max_w, w);
            }
            float scale = std::max({1e-12f, -min_w / 8.0f, max_w / 7.0f});
            dst[b].scale = scale;

            int q_vals[BLOCK];
            for (int j = 0; j < BLOCK; ++j) {
                int q = static_cast<int>(std::nearbyint(w_row[j] / scale));
                q = std::clamp(q, -8, 7);
                float dq = static_cast<float>(q) * scale;
                double d = static_cast<double>(dq) - static_cast<double>(w_row[j]);
                sq_err += d * d;
                sq_ref += static_cast<double>(w_row[j]) * static_cast<double>(w_row[j]);
                q_vals[j] = q + 8;
            }
            for (int j = 0; j < 16; ++j) {
                dst[b].q[j] = static_cast<uint8_t>((q_vals[j] & 0xF) | ((q_vals[j + 16] & 0xF) << 4));
            }
        }
    }
    rel_rmse = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    return blocks;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& raw) {
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        out[i] = bf16_to_f32(raw[i]);
        if (!std::isfinite(out[i])) throw std::runtime_error("Non-finite vector value");
    }
    return out;
}

template <typename T>
void write_bin(const fs::path& p, const std::vector<T>& v) {
    std::ofstream out(p, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write: " + p.string());
    if (!out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T))) {
        throw std::runtime_error("Write failed: " + p.string());
    }
}

std::vector<uint8_t> read_raw(const fs::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open ref: " + p.string());
    size_t sz = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) throw std::runtime_error("Read ref failed");
    return buf;
}

} // namespace

int main() {
    try {
        const fs::path src = "checkpoints/Qwen2.5-Coder-14B-Instruct";
        const fs::path dst = "models/cpu_layers_int4_38_41";

        std::ifstream idx_in(src / "model.safetensors.index.json");
        if (!idx_in) throw std::runtime_error("Cannot open index.json");
        std::string idx_str((std::istreambuf_iterator<char>(idx_in)), std::istreambuf_iterator<char>());
        JsonParser jp{idx_str};
        auto wm = jp.parse_index();

        std::map<std::string, std::unique_ptr<ShardReader>> readers;
        auto get_reader = [&](const std::string& tensor_name) -> ShardReader& {
            auto it = wm.find(tensor_name);
            if (it == wm.end()) throw std::runtime_error("Missing in weight_map: " + tensor_name);
            auto& rp = readers[it->second];
            if (!rp) rp = std::make_unique<ShardReader>(src / it->second);
            return *rp;
        };

        // Self-test against existing models/cpu_layers_int4/layer_42
        {
            const std::string q_name = "model.layers.42.self_attn.q_proj.weight";
            auto raw_q = get_reader(q_name).read_bf16(q_name, {HIDDEN, HIDDEN});
            double rmse = 0.0;
            auto q_blocks = quantize_int4(raw_q, HIDDEN, HIDDEN, rmse);
            auto ref_q = read_raw("models/cpu_layers_int4/layer_42/q_proj.bin");
            if (ref_q.size() != q_blocks.size() * sizeof(Block)) throw std::runtime_error("Ref size mismatch");
            size_t byte_diffs = 0;
            const uint8_t* got_bytes = reinterpret_cast<const uint8_t*>(q_blocks.data());
            for (size_t i = 0; i < ref_q.size(); ++i) {
                if (got_bytes[i] != ref_q[i]) ++byte_diffs;
            }
            const std::string n_name = "model.layers.42.input_layernorm.weight";
            auto f32_n = bf16_vec_to_f32(get_reader(n_name).read_bf16(n_name, {HIDDEN}));
            auto ref_n = read_raw("models/cpu_layers_int4/layer_42/input_layernorm_weight.bin");
            size_t n_diffs = 0;
            const uint8_t* gn = reinterpret_cast<const uint8_t*>(f32_n.data());
            for (size_t i = 0; i < ref_n.size(); ++i) {
                if (gn[i] != ref_n[i]) ++n_diffs;
            }
            std::cout << std::fixed << std::setprecision(9);
            std::cout << "SELF_TEST layer_42 q_proj rmse=" << rmse
                      << " byte_diffs=" << byte_diffs << "/" << ref_q.size()
                      << " norm_byte_diffs=" << n_diffs << "/" << ref_n.size() << "\n";
            if (byte_diffs != 0 || n_diffs != 0) {
                std::cerr << "WARNING/FAIL: byte mismatch against M23 layer_42!\n";
                return 2;
            }
        }

        uint64_t total_bytes = 0;
        for (int l = 38; l <= 41; ++l) {
            fs::path ldir = dst / ("layer_" + std::to_string(l));
            fs::create_directories(ldir);
            std::string p = "model.layers." + std::to_string(l) + ".";

            struct Proj { const char* tensor; const char* file; int64_t r; int64_t c; };
            const Proj projs[] = {
                {"self_attn.q_proj.weight", "q_proj.bin", HIDDEN, HIDDEN},
                {"self_attn.k_proj.weight", "k_proj.bin", KV_DIM, HIDDEN},
                {"self_attn.v_proj.weight", "v_proj.bin", KV_DIM, HIDDEN},
                {"self_attn.o_proj.weight", "o_proj.bin", HIDDEN, HIDDEN},
                {"mlp.gate_proj.weight", "gate_proj.bin", INTERMEDIATE, HIDDEN},
                {"mlp.up_proj.weight", "up_proj.bin", INTERMEDIATE, HIDDEN},
                {"mlp.down_proj.weight", "down_proj.bin", HIDDEN, INTERMEDIATE},
            };
            for (const auto& pr : projs) {
                std::string tname = p + pr.tensor;
                auto raw = get_reader(tname).read_bf16(tname, {pr.r, pr.c});
                double rmse = 0.0;
                auto blks = quantize_int4(raw, pr.r, pr.c, rmse);
                write_bin(ldir / pr.file, blks);
                total_bytes += blks.size() * sizeof(Block);
            }

            struct Vec { const char* tensor; const char* file; int64_t len; };
            const Vec vecs[] = {
                {"input_layernorm.weight", "input_layernorm_weight.bin", HIDDEN},
                {"post_attention_layernorm.weight", "post_attention_layernorm_weight.bin", HIDDEN},
                {"self_attn.q_proj.bias", "self_attn_q_proj_bias.bin", HIDDEN},
                {"self_attn.k_proj.bias", "self_attn_k_proj_bias.bin", KV_DIM},
                {"self_attn.v_proj.bias", "self_attn_v_proj_bias.bin", KV_DIM},
            };
            for (const auto& vc : vecs) {
                std::string tname = p + vc.tensor;
                auto raw = get_reader(tname).read_bf16(tname, {vc.len});
                auto f32 = bf16_vec_to_f32(raw);
                write_bin(ldir / vc.file, f32);
                total_bytes += f32.size() * sizeof(float);
            }
            std::cout << "Exported layer_" << l << " cleanly\n";
        }
        std::cout << "EXPORT_38_41_DONE total_bytes=" << total_bytes
                  << " (" << (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) << " MiB)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

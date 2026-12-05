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
constexpr int NUM_LAYERS = 24;
constexpr int HIDDEN = 896;
constexpr int INTERMEDIATE = 4864;
constexpr int KV_DIM = 128;
constexpr int VOCAB = 151936;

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
                if (i >= s.size()) throw std::runtime_error("Bad escape");
                char e = s[i++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    if (i + 4 > s.size()) throw std::runtime_error("Bad \\u escape");
                    unsigned cp = std::stoul(s.substr(i, 4), nullptr, 16);
                    i += 4;
                    if (cp < 128) out.push_back(static_cast<char>(cp));
                    else out.push_back('?');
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

    std::map<std::string, TensorMeta> parse_header() {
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

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

double quantize_and_write_int4(
    std::ifstream& in,
    uint64_t data_base,
    const TensorMeta& meta,
    int64_t rows,
    int64_t cols,
    const fs::path& out_path,
    uint64_t& total_bytes_written
) {
    if (meta.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + out_path.string());
    if (meta.shape.size() != 2 || meta.shape[0] != rows || meta.shape[1] != cols) {
        throw std::runtime_error("Shape mismatch for " + out_path.string());
    }
    if (cols % BLOCK != 0) throw std::runtime_error("cols must be multiple of 32");
    uint64_t expected_in = static_cast<uint64_t>(rows) * cols * 2;
    if (meta.end - meta.start != expected_in) {
        throw std::runtime_error("Byte size mismatch for " + out_path.string());
    }

    in.seekg(static_cast<std::streamoff>(data_base + meta.start));
    std::vector<uint16_t> raw(static_cast<size_t>(rows) * cols);
    if (!in.read(reinterpret_cast<char*>(raw.data()), expected_in)) {
        throw std::runtime_error("Failed reading tensor bytes");
    }

    const int64_t blocks_per_row = cols / BLOCK;
    std::vector<Block> blocks(static_cast<size_t>(rows) * blocks_per_row);

    double sq_err = 0.0;
    double sq_ref = 0.0;
    float w_row[BLOCK];

    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t* src = raw.data() + static_cast<size_t>(r) * cols;
        Block* dst = blocks.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            float max_abs = 0.0f;
            for (int j = 0; j < BLOCK; ++j) {
                float w = bf16_to_f32(src[b * BLOCK + j]);
                if (!std::isfinite(w)) throw std::runtime_error("Non-finite weight");
                w_row[j] = w;
                max_abs = std::max(max_abs, std::abs(w));
            }
            float scale = std::max(max_abs / 7.0f, 1e-12f);
            dst[b].scale = scale;

            int q_vals[BLOCK];
            for (int j = 0; j < BLOCK; ++j) {
                int q = static_cast<int>(std::nearbyint(w_row[j] / scale));
                q = std::clamp(q, -8, 7);
                float dq = static_cast<float>(q) * scale;
                double d = static_cast<double>(dq) - static_cast<double>(w_row[j]);
                sq_err += d * d;
                sq_ref += static_cast<double>(w_row[j]) * static_cast<double>(w_row[j]);
                q_vals[j] = q + 8; // 0..15
            }
            for (int j = 0; j < 16; ++j) {
                dst[b].q[j] = static_cast<uint8_t>((q_vals[j] & 0xF) | ((q_vals[j + 16] & 0xF) << 4));
            }
        }
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + out_path.string());
    uint64_t out_bytes = static_cast<uint64_t>(blocks.size()) * sizeof(Block);
    if (!out.write(reinterpret_cast<const char*>(blocks.data()), out_bytes)) {
        throw std::runtime_error("Failed writing: " + out_path.string());
    }
    total_bytes_written += out_bytes;
    return std::sqrt(sq_err / std::max(sq_ref, 1e-30));
}

void write_f32_vec(
    std::ifstream& in,
    uint64_t data_base,
    const TensorMeta& meta,
    int64_t expected_len,
    const fs::path& out_path,
    uint64_t& total_bytes_written
) {
    if (meta.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + out_path.string());
    if (meta.shape.size() != 1 || meta.shape[0] != expected_len) {
        throw std::runtime_error("Shape mismatch for " + out_path.string());
    }
    uint64_t expected_in = static_cast<uint64_t>(expected_len) * 2;
    if (meta.end - meta.start != expected_in) {
        throw std::runtime_error("Size mismatch for " + out_path.string());
    }

    in.seekg(static_cast<std::streamoff>(data_base + meta.start));
    std::vector<uint16_t> raw(expected_len);
    if (!in.read(reinterpret_cast<char*>(raw.data()), expected_in)) {
        throw std::runtime_error("Failed reading vector");
    }
    std::vector<float> f32(expected_len);
    for (int64_t i = 0; i < expected_len; ++i) {
        f32[i] = bf16_to_f32(raw[i]);
        if (!std::isfinite(f32[i])) throw std::runtime_error("Non-finite vector element");
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + out_path.string());
    uint64_t out_bytes = static_cast<uint64_t>(expected_len) * sizeof(float);
    if (!out.write(reinterpret_cast<const char*>(f32.data()), out_bytes)) {
        throw std::runtime_error("Failed writing: " + out_path.string());
    }
    total_bytes_written += out_bytes;
}

} // namespace

int main() {
    try {
        const fs::path src = "checkpoints/Qwen2.5-Coder-0.5B-Instruct/model.safetensors";
        const fs::path dst = "models/cpu_draft_05b_int4";
        fs::create_directories(dst);

        std::ifstream in(src, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open " + src.string());
        uint64_t hdr_len = 0;
        if (!in.read(reinterpret_cast<char*>(&hdr_len), 8)) throw std::runtime_error("Bad header len");
        std::string hdr(hdr_len, '\0');
        if (!in.read(hdr.data(), hdr_len)) throw std::runtime_error("Bad header");
        const uint64_t data_base = 8 + hdr_len;

        JsonParser parser{hdr};
        auto tensors = parser.parse_header();
        std::cout << "Parsed " << tensors.size() << " tensors from " << src << "\n";

        uint64_t total_bytes = 0;
        auto get = [&](const std::string& name) -> const TensorMeta& {
            auto it = tensors.find(name);
            if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
            return it->second;
        };

        double head_rmse = quantize_and_write_int4(
            in, data_base, get("model.embed_tokens.weight"),
            VOCAB, HIDDEN, dst / "lm_head_int4.bin", total_bytes);
        write_f32_vec(in, data_base, get("model.norm.weight"), HIDDEN, dst / "norm_fp32.bin", total_bytes);

        std::map<std::string, double> rmse_sum;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            fs::path ldir = dst / ("layer_" + std::to_string(l));
            fs::create_directories(ldir);
            std::string p = "model.layers." + std::to_string(l) + ".";

            rmse_sum["q_proj"] += quantize_and_write_int4(in, data_base, get(p + "self_attn.q_proj.weight"), HIDDEN, HIDDEN, ldir / "q_proj.bin", total_bytes);
            rmse_sum["k_proj"] += quantize_and_write_int4(in, data_base, get(p + "self_attn.k_proj.weight"), KV_DIM, HIDDEN, ldir / "k_proj.bin", total_bytes);
            rmse_sum["v_proj"] += quantize_and_write_int4(in, data_base, get(p + "self_attn.v_proj.weight"), KV_DIM, HIDDEN, ldir / "v_proj.bin", total_bytes);
            rmse_sum["o_proj"] += quantize_and_write_int4(in, data_base, get(p + "self_attn.o_proj.weight"), HIDDEN, HIDDEN, ldir / "o_proj.bin", total_bytes);
            rmse_sum["gate_proj"] += quantize_and_write_int4(in, data_base, get(p + "mlp.gate_proj.weight"), INTERMEDIATE, HIDDEN, ldir / "gate_proj.bin", total_bytes);
            rmse_sum["up_proj"] += quantize_and_write_int4(in, data_base, get(p + "mlp.up_proj.weight"), INTERMEDIATE, HIDDEN, ldir / "up_proj.bin", total_bytes);
            rmse_sum["down_proj"] += quantize_and_write_int4(in, data_base, get(p + "mlp.down_proj.weight"), HIDDEN, INTERMEDIATE, ldir / "down_proj.bin", total_bytes);

            write_f32_vec(in, data_base, get(p + "input_layernorm.weight"), HIDDEN, ldir / "input_layernorm_weight.bin", total_bytes);
            write_f32_vec(in, data_base, get(p + "post_attention_layernorm.weight"), HIDDEN, ldir / "post_attention_layernorm_weight.bin", total_bytes);
            write_f32_vec(in, data_base, get(p + "self_attn.q_proj.bias"), HIDDEN, ldir / "self_attn_q_proj_bias.bin", total_bytes);
            write_f32_vec(in, data_base, get(p + "self_attn.k_proj.bias"), KV_DIM, ldir / "self_attn_k_proj_bias.bin", total_bytes);
            write_f32_vec(in, data_base, get(p + "self_attn.v_proj.bias"), KV_DIM, ldir / "self_attn_v_proj_bias.bin", total_bytes);
        }

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Export complete: total_bytes=" << total_bytes
                  << " (" << (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) << " MiB)\n";
        std::cout << "Mean relative weight RMSE:\n";
        std::cout << "  lm_head: " << head_rmse << "\n";
        for (const auto& kv : rmse_sum) {
            std::cout << "  " << kv.first << ": " << (kv.second / NUM_LAYERS) << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

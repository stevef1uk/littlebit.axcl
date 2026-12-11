# CPU backend interface (proposed)

**Status:** Phase 0 proposal for review. Defines the hardware-independent C++ interfaces
for the ARM CPU backend and the seam the distributed runtime will use later. Implementation
lands in Phase 1 as small, testable steps.

**Hard constraints**

- The CPU target must build and run with **no AXCL** headers, libraries, or drivers.
- Portable scalar path is always available; NEON (`aarch64`) and AVX2 (`x86-64`) are
  optional accelerations selected at build/runtime.
- Existing AXCL code is untouched; it may later adapt to the same façade.

---

## 1. Namespaces and files

```text
common/quantization/quant_block.h     Block layout, dequant reference
common/model/model_config.h           ModelConfig, ModelManifest
common/model/weight_shard.{h,cpp}     named tensor views (mmap)
common/tensor/tensor_view.h           dtype/shape/stride + raw access
common/sampling/sampling.{h,cpp}      greedy now; policy later
common/inference/engine.h             InferenceEngine facade, request/stats
backends/arm_cpu/*                    kernels + CpuModel
```

Namespaces: `littlebit::common` and `littlebit::cpu`.

---

## 2. Core types

### 2.1 Model configuration

```cpp
namespace littlebit::common {

enum class DType { F32, BF16, INT4_BLOCK32 };

struct ModelConfig {
    std::string architecture = "qwen2";
    int    layers            = 0;
    int    hidden_size       = 0;
    int    intermediate_size = 0;
    int    num_q_heads       = 0;
    int    num_kv_heads      = 0;
    int    head_dim          = 0;
    int    vocab_size        = 0;
    float  rms_norm_eps      = 1e-6f;
    float  rope_theta        = 1e6f;
    int    max_positions     = 4096;
    int    block_size        = 32;
    bool   attention_bias    = true;
    bool   tied_lm_head      = true;

    int kv_dim() const { return num_kv_heads * head_dim; }
    int q_per_kv() const { return num_q_heads / num_kv_heads; }
    void validate() const; // throws on inconsistency, non-multiple-of-block dims
};

} // namespace littlebit::common
```

`ModelConfig` replaces the `T_*` / `D_*` constants and is loaded from the manifest
(`model-format.md` §7). `validate()` enforces `% 32 == 0`, head divisibility, positive sizes.

### 2.2 Tensor views and shards

```cpp
namespace littlebit::common {

struct TensorDesc {
    std::string name;
    DType       dtype;
    std::vector<int64_t> shape;   // e.g. {rows, cols} or {hidden}
    uint64_t    bytes = 0;
};

class TensorView {                 // non-owning view over mmap or arena
public:
    const void* data() const;
    const TensorDesc& desc() const;
    const int4_block32* blocks() const; // for INT4 matrices
    const float* f32() const;
    const uint16_t* bf16() const;
};

class WeightShard {
public:
    // Loads only the layers this worker/process owns. Validates file sizes and manifest.
    static WeightShard load(const std::string& model_dir,
                            const ModelManifest& manifest,
                            LayerRange range);
    TensorView tensor(const std::string& name) const; // throws if absent
    const std::vector<int>& layer_ids() const;
};

} // namespace littlebit::common
```

`WeightShard` keeps `mmap` semantics from `MappedFile` (zero-copy) and rejects size
mismatches. It must never require the whole model when a layer range is supplied.

### 2.3 KV cache

```cpp
namespace littlebit::cpu {

class KVCache {
public:
    KVCache(const ModelConfig& cfg, int num_layers, int max_positions);
    void reset();
    // Layer-local storage of [kv_heads, max_positions, head_dim].
    float* k(int layer, int kv_head, int pos);
    float* v(int layer, int kv_head, int pos);
    void commit(int layer, int pos, int count); // advance logical length
    size_t bytes() const;
};

} // namespace littlebit::cpu
```

KV ownership is **per worker, per request** in the distributed design. For Phase 1 there is
a single implicit request; the interface already carries position and layer so that
per-request caches can be introduced without changing kernels. The cache is never
centralised.

---

## 3. Execution interfaces

### 3.1 Quantized matmul and kernels

```cpp
namespace littlebit::cpu {

struct MatmulWorkspace { /* reusable activation-int8 + scale buffers */ };

// Backend-selected implementation; all must be numerically equivalent within tolerance.
void int4_matmul_bn(const int4_block32* weights,
                    const float* inputs, float* outputs,
                    int in_features, int out_features,
                    int batch, int threads, MatmulWorkspace& ws);

void rms_norm(const float* x, const float* w, float* out, int n, float eps);
void apply_rope(float* vec, int heads, int head_dim, int pos,
                const float* inv_freq);

} // namespace littlebit::cpu
```

Dispatch policy (`cpu_runtime.cpp`): compile one of `scalar`, `neon` (`__aarch64__`),
`avx2` (`__x86_64__` with `__AVX2__`); allow an `LITTLEBIT_FORCE_SCALAR` env override for
tests. All variants share the `Block` format and mixed int4/int8 range convention.

### 3.2 Transformer layer

```cpp
namespace littlebit::cpu {

struct LayerWeights {                 // resolved from WeightShard
    TensorView q_proj, k_proj, v_proj, o_proj;
    TensorView gate_proj, up_proj, down_proj;
    TensorView input_norm, post_norm;
    TensorView q_bias, k_bias, v_bias;   // optional
};

class TransformerLayer {
public:
    TransformerLayer(const ModelConfig& cfg, LayerWeights w);
    // hidden: [batch, hidden]; positions start at `pos0`; writes in place.
    void forward(float* hidden, int batch, int pos0,
                 KVCache& kv, int layer_index,
                 int threads, MatmulWorkspace& ws);
};

} // namespace littlebit::cpu
```

`forward` implements: RMSNorm → QKV → bias → RoPE → KV write → GQA attention →
O-projection + residual → RMSNorm → SwiGLU (gate/up/down) + residual. Generic loops over
`num_kv_heads` / `q_per_kv` replace the unrolled 5-way code.

### 3.3 Model

```cpp
namespace littlebit::cpu {

struct GenOptions {
    int max_tokens = 256;
    int threads    = 4;
    bool greedy    = true;
};

struct GenStats {
    int    prompt_tokens = 0;
    int    completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
    double prompt_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

class CpuModel {
public:
    CpuModel(ModelConfig cfg, WeightShard shard, int num_local_layers);

    int  prefill(const std::vector<int>& tokens, int threads); // returns pending token
    int  decode(int token, int threads);                       // returns next token
    GenStats generate(const std::vector<int>& prompt,
                      const GenOptions& opt,
                      const std::function<void(int)>& on_token = {});

    void reset();
    const ModelConfig& config() const;
    const KVCache& kv() const;

private:
    void embed_token(int token, float* out) const;
    void final_norm_and_head(const float* hidden, float* logits) const;
};

} // namespace littlebit::cpu
```

Phase 1 `CpuModel` runs all layers locally (single shard covering `[0, layers)`); the same
class is reused by a worker once `num_local_layers` and a layer range are supplied by the
coordinator.

---

## 4. Backend-neutral façade

```cpp
namespace littlebit::common {

struct ReadyInfo { int max_context; int num_layers; std::string model_id; };

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;
    virtual ReadyInfo ready() const = 0;
    virtual GenStats generate(const std::vector<int>& prompt,
                              const GenOptions& opt,
                              const std::function<void(int)>& on_token) = 0;
    virtual void cancel() = 0;
};

} // namespace littlebit::common
```

The existing AXCL worker later implements this façade with a thin adapter; the M62 source
itself is not rewritten. The `m62_server.py` protocol is preserved:
`READY`, `GEN`, `CHUNK`, `DONE`, `QUIT`, `BYE`.

---

## 5. Errors and validation

- Construction throws typed errors (`std::runtime_error` subclasses) for: missing files,
  wrong byte sizes, unknown tensor, config inconsistency, `pos >= max_positions`, non-finite
  logits.
- Loader validates manifest `format`/`format_version` and rejects unknown versions.
- Distributed transport (later) maps these to `ERROR` messages and releases request KV.

---

## 6. Threading

- OpenMP is used exactly as today (`#pragma omp parallel for num_threads(threads)`),
  with `threads` passed from `GenOptions`.
- Kernels are pure functions over buffers; no hidden global state except the OpenMP runtime.
- `MatmulWorkspace` is caller-owned and reused across calls (no per-token allocation).

---

## 7. Numerical equivalence policy

- Extracted code preserves operation order, so 0.5B output should match `DraftEngine`
  token-for-token on the same architecture.
- Cross-architecture checks (scalar vs AVX2 vs NEON) compare logits with a documented
  tolerance before asserting token equality. Reductions (dot products, RMS sums) are the
  expected divergence point.
- Speculative decoding is **out of scope** for Phase 1; the engine is plain greedy
  autoregression first.

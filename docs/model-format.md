# Model and quantization format (LittleBit INT4, CPU path)

**Scope:** the on-disk weight format consumed by the CPU backend (`benchmarks/m62` and the
new `backends/arm_cpu`). This documents the format as implemented; it does not change it.

**Important:** this LittleBit INT4 format is **not GGUF** and is not interchangeable with
GGUF quantization blocks. GGUF, if added, must be a separate import/load path.

Sources: `benchmarks/m62/m62_worker.cpp`, `export/export_cpu_layers_int4.py`,
`export/export_cpu_head_int4.py`, `benchmarks/m60/export_draft_05b_int4.cpp`,
`benchmarks/m62/export_tail_layers.cpp`.

---

## 1. INT4 weight block

```c
struct Block {
    float   scale;    // f32, little-endian
    uint8_t q[16];    // 32 signed int4 values, offset-8, packed
};
static_assert(sizeof(Block) == 20);
```

- **Block size:** 32 weights per block (fixed).
- **Block bytes:** 20 (`4 + 16`).
- **Element type:** signed int4 in range `-8..7`, stored **offset by +8** as unsigned
  nibbles `0..15` (so `stored = value + 8`, `value = stored - 8`).
- **Packing:** within a block's 16 bytes:
  - **low nibble** of byte `i` holds element `i` (`0..15`);
  - **high nibble** of byte `i` holds element `i+16` (`16..31`).
  - i.e. `byte = (u[i+16] << 4) | u[i]`, where `u = value + 8`.
- **Scale:** one f32 scale per block, computed at export as
  `scale = max(rowmax / 7.0, -rowmin / 8.0)` over the 32 values, clamped to `>= 1e-12`.
  This is an asymmetric range mapped to `-8..7`.
- **Quantization:** `q = clip(round(w / scale), -8, 7)`.
- **Reconstruction:** `w_hat = (nibble - 8) * scale`.

A matrix `[rows, cols]` is stored row-major as `rows * (cols/32)` consecutive `Block`s.

---

## 2. Activation quantization and the CPU dot product

At runtime (`quantize_row`, `m62_worker.cpp:170`) each activation row is quantized per
32-element block to **symmetric int8**:

```
a_scale = max(abs(row_block)) / 127      (>= 1e-12)
a_q     = clip(round(row_block / a_scale), -127, 127)
```

The NEON kernel (`int4_matmul_bn`, `m62_worker.cpp:196`) computes, per weight block,

```
acc += sum_i( (w_nibble_i - 8) * a_q_i ) * w_scale * a_scale
```

using `vdotq_s32` (signed int4 × signed int8 → int32), so weights use `-8..7` and
activations use `-127..127`. This mixed-range convention must be preserved by any new
kernel (scalar, AVX2, NEON).

---

## 3. Non-quantized tensors

| Tensor | Dtype | Layout | Files |
|---|---|---|---|
| Token embedding | **BF16** (u16, little-endian) | row-major `[vocab, hidden]` | `model.embed_tokens.weight.bfloat16.bin` |
| RMSNorm weights | f32 LE | `[hidden]` | `input_layernorm_weight.bin`, `post_attention_layernorm_weight.bin`, `norm_fp32.bin` |
| Q/K/V bias | f32 LE | `[hidden]`, `[kv_dim]`, `[kv_dim]` | `self_attn_{q,k,v}_proj_bias.bin` |
| LM head | INT4 `Block` | `[vocab, hidden]` | `lm_head_int4.bin` |

BF16 conversion is `u32 = u16 << 16` reinterpreted as f32 (`bf16_to_f32`, line 85).
Endianness is assumed **little-endian** (ARM64 and x86-64 as used here).

### Tied embeddings

The 0.5B draft writes its LM head from `model.embed_tokens.weight`
(`export_draft_05b_int4.cpp:330`), i.e. tied embedding/head. The 14B model exports a
separate `lm_head.weight` (untied). The loader must record this explicitly.

---

## 4. On-disk directory layout

### 4.1 Per-layer shard (target layers and draft layers)

```text
<model_or_shard>/
├── layer_0/
│   ├── q_proj.bin
│   ├── k_proj.bin
│   ├── v_proj.bin
│   ├── o_proj.bin
│   ├── gate_proj.bin
│   ├── up_proj.bin
│   ├── down_proj.bin
│   ├── input_layernorm_weight.bin
│   ├── post_attention_layernorm_weight.bin
│   ├── self_attn_q_proj_bias.bin
│   ├── self_attn_k_proj_bias.bin
│   ├── self_attn_v_proj_bias.bin
│   └── metadata.json          (present; not read by C++ today)
├── layer_1/ ...
```

For the 14B CPU shards specifically:

- `models/cpu_layers_int4/layer_42..47/` (`export_cpu_layers_int4.py`)
- `models/cpu_layers_int4_38_41/layer_38..41/` (`export_tail_layers.cpp`)
- `models/cpu_draft_05b_int4/` + `layer_0..23/` (`export_draft_05b_int4.cpp`)

### 4.2 Shared files

- `models/cpu_head_int4/lm_head_int4.bin`, `norm_fp32.bin`, `metadata.json`
- `models/qwen_coder_14b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin`
- `models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin`
- `models/qwen_coder_14b_s4_ctx1024/tokenizer/tokenizer.json` (Python side only)
- `benchmarks/m60/valid_ids_{14b,05b}.txt` (optional; absent → `0..151664` fallback)

The C++ code builds these paths from hardcoded strings (`m62_worker.cpp:843-857`); there is
**no manifest** consumed today.

---

## 5. Model dimensions in use

| Parameter | 14B target (`T_*`) | 0.5B draft (`D_*`) |
|---|---:|---:|
| layers | 48 (`38` NPU + `10` CPU) | 24 |
| hidden | 5120 | 896 |
| intermediate | 13824 | 4864 |
| q heads | 40 | 14 |
| kv heads | 8 | 2 |
| head dim | 128 | 64 |
| kv dim | 1024 | 128 |
| q per kv | 5 | 7 |
| vocab | 152064 | 151936 |
| max positions | 4096 (KV len 4095) | 4096 |
| block size | 32 | 32 |
| rms eps | 1e-6 | 1e-6 |
| rope theta | 1e6 | 1e6 |
| bias (Q/K/V) | yes | yes |
| LM head | separate (`lm_head.weight`) | tied (`embed_tokens`) |

Values are from `m62_worker.cpp:31-59`; the 0.5B exporter uses `NUM_LAYERS=24`,
`HIDDEN=896`, `INTERMEDIATE=4864`, `KV_DIM=128`, `VOCAB=151936`
(`export_draft_05b_int4.cpp:18-23`).

---

## 6. Constraints and assumptions

- `in_features % 32 == 0` for every INT4 matrix (per-block quantization).
- `hidden % block == 0`, `intermediate % block == 0` (implied by shapes above).
- Little-endian host.
- `Block` alignment is 4 bytes; weight files are read via `mmap` and reinterpreted as
  `Block*`. Files are asserted to be exactly `rows * (cols/32) * 20` bytes.
- No checksum or version field exists in the raw files today; the manifest will add a
  format version and byte counts.
- `metadata.json` per layer exists but is ignored by the runtime; it must not be treated as
  authoritative until the loader is updated.

---

## 7. Proposed manifest (Phase 1, additive)

The manifest is a new, separate file (does **not** alter existing `.bin` files). Proposed
shape:

```json
{
  "format": "littlebit-cpu",
  "format_version": 1,
  "quant": {
    "weight": "signed_int4_offset8",
    "block_size": 32,
    "block_bytes": 20,
    "packing": "low_first16_high_second16",
    "activation": "int8_symmetric_per_block"
  },
  "architecture": "qwen2",
  "model_id": "qwen2.5-coder-0.5b-instruct",
  "layers": 24,
  "hidden_size": 896,
  "intermediate_size": 4864,
  "num_q_heads": 14,
  "num_kv_heads": 2,
  "head_dim": 64,
  "vocab_size": 151936,
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000.0,
  "max_positions": 4096,
  "attention_bias": true,
  "tied_lm_head": true,
  "embedding": { "file": "model.embed_tokens.weight.bfloat16.bin", "dtype": "bf16", "shape": [151936, 896] },
  "final_norm": { "file": "norm_fp32.bin", "dtype": "f32", "shape": [896] },
  "lm_head": { "file": "lm_head_int4.bin", "dtype": "int4_block32", "shape": [151936, 896] },
  "layer_shards": [
    { "range": [0, 23], "dir": "." }
  ],
  "tensor_names": {
    "q_proj": "q_proj.bin", "k_proj": "k_proj.bin", "v_proj": "v_proj.bin",
    "o_proj": "o_proj.bin", "gate_proj": "gate_proj.bin", "up_proj": "up_proj.bin",
    "down_proj": "down_proj.bin",
    "input_norm": "input_layernorm_weight.bin",
    "post_norm": "post_attention_layernorm_weight.bin",
    "q_bias": "self_attn_q_proj_bias.bin",
    "k_bias": "self_attn_k_proj_bias.bin",
    "v_bias": "self_attn_v_proj_bias.bin"
  }
}
```

Distributed shards add `layer_shards[].range` per worker and keep only those layer
directories on each node. The coordinator reads the full manifest but workers load only
their range.

---

## 8. Relationship to GGUF

- GGUF uses a different quantization scheme and container; its blocks are not this
  20-byte layout and its tensor naming differs.
- If GGUF is supported later, it must be implemented as a separate importer/loader that
  converts to this CPU engine's `ModelConfig` + tensor views, with its own manifest fields.
- Do not assume existing LittleBit INT4 weights and GGUF weights are interchangeable.

---

## 9. Provenance

- INT4 block format and exporters are independently authored (Apache-2.0).
- Source checkpoint tensors originate from `Qwen2.5-Coder` (Apache-2.0); redistribution of
  derived/compiled weights remains unresolved.
- Do not commit exported `.bin` shards or upstream checkpoints. They are gitignored.

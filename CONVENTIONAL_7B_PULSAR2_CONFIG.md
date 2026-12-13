# Conventional Qwen2.5-Coder-7B Pulsar2 Configuration

## Status

Preparation only. No compilation or runtime change has been launched.

The download command has exited, but checkpoint verification found that
`model-00002-of-00004.safetensors` and
`model-00004-of-00004.safetensors` are zero-filled/incomplete sparse files.
Their apparent sizes match the manifest, but their safetensors headers are
invalid. The checkpoint is therefore **not ready for compilation** and must
not be used until those shards are independently re-downloaded or repaired.
No duplicate download was started.

## Recommended initial build

After the checkpoint passes integrity verification, the single recommended
first build is:

```bash
cd /workspace
unset FLOAT_MATMUL_USE_CONV_EU
set -o pipefail
pulsar2 llm_build \
  --input_path checkpoints/Qwen2.5-Coder-7B-Instruct \
  --output_path compiled/qwen_coder_7b_s4_ctx2048 \
  --hidden_state_type bf16 \
  --weight_type s4 \
  --post_weight_type s8 \
  --kv_cache_len 2047 \
  --prefill_len 128 \
  --chip AX650 \
  --parallel 4 \
  --check_level 0 \
  2>&1 | tee training/logs/qwen_coder_7b_s4_ctx2048.log
```

This balances a useful coding context against the safest residency margin.
It is a proposed command only and is not authorized for execution.

## Model and memory estimates

The manifest/configuration describes 28 layers, hidden size 3584,
intermediate size 18944, 28 query heads, 4 KV heads, vocabulary 152064 and
BF16 source weights. The manifest declares 15,231,233,024 bytes of weights
(approximately 14.19 GiB).

Estimated storage and CMM inputs:

| Component | Estimate |
|---|---:|
| BF16 embedding table, host-mapped | 1.02 GiB |
| S8 output head | 0.51 GiB |
| Raw S4 transformer weights | 3.04 GiB |
| Compiled 28-layer transformer set | approximately 3.1--3.8 GiB |
| Compiled set plus post/head and compiler overhead | approximately 4.0--5.0 GiB |
| 2048-token BF16 persistent K/V | 112 MiB |

The compiled-layer estimate is scaled from the validated 14B S4 artifacts;
it is not a measurement. A 512 MiB CMM reserve suggests approximately
4.5--5.5 GiB total CMM, leaving a plausible margin under the 7,040 MiB
device capacity. Full NPU residency, including the S8 output head, is
therefore plausible at 2048 tokens but must be measured after compilation.

Persistent BF16 K/V cache estimates for all 28 layers are:

| KV capacity | Cache size |
|---:|---:|
| 2048 tokens | 112 MiB |
| 4096 tokens | 224 MiB |
| 8192 tokens | 448 MiB |

The 4096-token variant may fit if the measured compiled model is near the
low end of the estimate. The 8192-token variant is not the initial target:
its additional 336 MiB over 2048 reduces the safety margin and may conflict
with runtime workspace and allocator overhead.

## Expected build and disk requirements

The 14B reference build took approximately 118 minutes. A 7B build has fewer
layers and substantially fewer weights, so an estimated **30--75 minutes**
is reasonable, but compiler scheduling and host I/O make this unverified.
The build should reserve at least:

- approximately 15 GiB for the complete BF16 checkpoint;
- approximately 5 GiB for compiled artifacts;
- approximately 5 GiB temporary/compiler workspace;
- at least 15 GiB free disk after completion.

The current disk reserve is sufficient in capacity terms, but compilation
must remain approval-gated.

## Verification gates before compilation

1. Re-obtain valid nonzero safetensors shards 2 and 4.
2. Verify every shard header and tensor index against
   `model.safetensors.index.json`.
3. Confirm the four shard sizes sum to the manifest total and record hashes
   and source revision.
4. Verify config, tokenizer, merges, vocabulary and generation metadata.
5. Preserve this checkpoint in its current directory; compile to the new
   output path only.

## Post-build measurements

If compilation is later approved, verify all 28 layer AXModels, the post/head
model, tensor signatures, exact serialized bytes, CMM with all layers loaded,
2048-token KV residency, host RSS, TTFT, warm decode throughput and numerical
agreement between prefill and decode groups. Only after those measurements
should 4096 or 8192-token variants be considered.

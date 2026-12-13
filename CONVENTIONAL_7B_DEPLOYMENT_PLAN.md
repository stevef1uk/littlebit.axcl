# Conventional Qwen2.5-Coder-7B Deployment Plan

## Status and scope

This is a preparation-only plan. No compiler, dependency installation,
runtime change, Raspberry Pi service change, or duplicate download was
started. The active M23 five-task functional evaluation remains untouched.
Further LittleBit training, compression, and physical integration work is
suspended.

The manually initiated download has created all four indexed shard files, but
shards 2 and 4 currently contain invalid zero-filled/incomplete sparse data
and fail safetensors header validation. The checkpoint is therefore still not
usable. See `CONVENTIONAL_7B_PULSAR2_CONFIG.md` for the verification result
and proposed build. Disk availability is approximately 71 GiB, leaving
adequate reserve after the checkpoint is repaired.

## Shortest compilation route

The shortest established route is the same model-level Pulsar2 `llm_build`
interface used for the validated conventional 14B deployment:

```bash
cd /workspace
unset FLOAT_MATMUL_USE_CONV_EU
set -o pipefail
pulsar2 llm_build \
  --input_path checkpoints/Qwen2.5-Coder-7B-Instruct \
  --output_path compiled/qwen_coder_7b_s4_ctx2048 \
  --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 \
  --kv_cache_len 2047 --prefill_len 128 --chip AX650 \
  --parallel 4 --check_level 0 \
  2>&1 | tee training/logs/qwen_coder_7b_s4_ctx2048.log
```

This command is not authorized by this plan; it is the proposed first
implementation after checkpoint verification and user approval. The existing
14B command and runtime provide the reusable template:

- `pulsar2 llm_build` with BF16 hidden states, S4 transformer weights, and S8
  post/head weights;
- `export/export_14b_embeddings.py`, adapted for the 7B hidden size;
- `runtime/qwen14b_hybrid_persistent_kv.py` and
  `runtime/qwen14b_hybrid_cpu.py` as runtime/KV references;
- the existing tokenizer staging and two-group prefill/decode handling.

The first build should target 2048 tokens and a new output directory. Do not
overwrite the validated 14B compilation. If 2048-token residency succeeds,
repeat only after measurement for 4096 and 8192; these are separate compiled
variants, not runtime flags.

## Reusable artifacts and blockers

Existing reusable conventional artifacts:

- `compiled/qwen_coder_14b_s4_ctx1024/`: complete 48-layer S4/S8 reference,
  including the post/head model, BF16 embeddings, and tokenizer staging.
- `compiled/qwen_coder_05b_s4/` and `compiled/qwen_coder_05b_s4_p8/`:
  complete smaller-model examples showing the same model-level route.
- `runtime/qwen14b_hybrid_persistent_kv.py`: preferred persistent device-side
  KV architecture.
- `docs/DESIGN.md:2080-2088` and `docs/HANDOVER.md`: exact 14B command and
  validated compiler settings.

No precompiled Qwen2.5-Coder-7B-Instruct AXModel set was found in the
workspace. The 0.5B and 14B artifacts are not dimension-compatible and must
not be relabeled or reused as 7B weights. The 7B checkpoint source revision
is not yet verifiable because the weight files have not finished downloading;
record the final Hugging Face revision, index hash, shard hashes, and
configuration hashes after completion.

Known implementation blocker: the existing runtime is named for 14B and has
hard-coded model dimensions in several places. The persistent-KV orchestration
should be generalized only after the compiled 7B model's input/output tensor
signatures are inspected. Do not assume the 14B layer tensor names or CMM
layout are identical.

## Preliminary resource estimate

The downloaded 7B configuration reports 28 layers, hidden size 3584,
intermediate size 18944, 28 query heads, 4 KV heads, vocabulary 152064, and
BF16 source weights. Approximate model-level sizes before compiler overhead:

| Component | Estimate |
|---|---:|
| Full BF16 parameter storage | 13.17 GiB |
| BF16 embedding table | 1.02 GiB |
| S8 output head | 0.51 GiB |
| S4 transformer weights, raw estimate | ~3.05 GiB |

The existing 14B compiled layer artifacts average 157.7 MB per layer. Scaling
by the 7B layer dimensions suggests roughly 110--135 MB per compiled 7B layer,
or approximately 3.1--3.8 GiB for 28 layers, before exact compiler metadata
and tiling overhead. A practical first estimate is 4.0--5.0 GiB for all
compiled transformer layers plus the S8 post/head model. This is an estimate,
not a measured result.

Persistent BF16 KV cache storage for 28 layers and 4 KV heads is approximately:

| Context | KV bytes |
|---:|---:|
| 2048 | 112 MiB |
| 4096 | 224 MiB |
| 8192 | 448 MiB |

These values exclude runtime workspaces, prefill buffers, graph overhead,
allocator fragmentation, embeddings, and host-side token/logit buffers.
With 7040 MiB device CMM, 2048 is the credible first target. 4096 may fit
after measuring actual compiled model residency; 8192 is plausible only if
the compiled model leaves sufficient workspace and cache headroom. The
embedding table should remain host-mapped as in the 14B runtime unless the
7B compiled path proves a better supported arrangement.

## Verification gates

Before any compilation:

1. Let the active download finish; do not restart or interrupt it.
2. Verify all four indexed safetensor shards, total bytes, SHA256 hashes,
   `model.safetensors.index.json`, config, tokenizer, and generation config.
3. Record the source revision from local metadata or the download tool's
   completion log.
4. Confirm at least 15 GiB free disk after the checkpoint is complete.
5. Compare model dimensions against the configuration above.

After an authorized 2048-token build:

1. Count all 28 layer AXModels and the post/head model.
2. Record exact compiled bytes, graph tensor signatures, and compiler log.
3. Export and hash the BF16 embedding table for hidden size 3584.
4. Measure CMM with all layers resident, then with persistent KV at 2048.
5. Validate prefill/decode logits on a short deterministic prompt.
6. Measure warm decode rate, TTFT, host RSS, device CMM, and temperatures.
7. Run the existing coding-task suite against 7B BF16 and 7B INT4 before
   comparing against the retained 14B results.

Only then should 4096 and 8192 variants be considered. No compilation is
authorized by this preparation document.

## Model-quality comparison

The completed M23 functional screen will provide the final LittleBit
comparison. The next reproducible quality matrix is:

1. Original 14B BF16.
2. Conventional 14B INT4/software reference.
3. Original 7B BF16.
4. Conventional 7B INT4.

Use the same independent coding prompts and isolated Python execution rules,
preserve raw generations, normalize only with the established fence-only
rule, and report pass/fail, malformed output, runtime errors, and timeouts
separately. Do not select deployment models from teacher-forced NLL alone.

## Decision

After checkpoint completion, the shortest credible path is a new,
2048-token, all-NPU conventional S4/S8 7B build using the established
`llm_build` route and persistent-KV runtime architecture. The main blockers
are checkpoint completion, exact 7B compiler output size/CMM, and adapting
the 14B runtime dimensions. No evidence currently supports a precompiled
7B artifact or an 8192-token all-resident deployment.

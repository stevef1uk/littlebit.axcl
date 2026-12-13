# M23 Split-Layer Feasibility

Date: 2026-12-02

## Conclusion

A split earlier-layer deployment is feasible in principle, but the required
attention-only AXModel is not present in this workspace and cannot be derived
from the existing complete-layer AXModels. The shortest route is an OMEN-side
single-layer export/compile experiment:

1. Select one quality-approved earlier layer.
2. Export that layer's attention, K/V update, attention residual and
   post-attention normalization boundary as a new graph.
3. Compile it with Pulsar2's generic `build` path or a supported Qwen
   `llm_build` variant if the latter accepts the split checkpoint.
4. On the Pi, replace that layer's complete NPU session with the split
   attention session and execute the existing CPU/LittleBit MLP after it.

No compilation or runtime rewrite was performed. Until the split graph is
compiled and numerically checked, this remains a precise implementation route,
not a validated deployment capability.

## Evidence matrix

| Question | Verified evidence | Status |
|---|---|---|
| Complete-layer export/build | `export/prepare_s4_layer0.py` creates a one-layer Qwen checkpoint; documented `pulsar2 llm_build` produces `qwen2_p128_l*_together.axmodel` | Available |
| Original source weights | Full 14B six-shard checkpoint and index are present under `checkpoints/Qwen2.5-Coder-14B-Instruct/` | Available |
| Complete-layer ONNX source | No 14B transformer-layer ONNX exporter or source graph found | Blocked |
| Attention-only exporter | No existing exporter found; current export scripts cover projections, MLP factors, down projection and embeddings | Blocked |
| Generic custom ONNX compilation | Existing `pulsar2 build` artifacts and `build_context.json` prove custom ONNX compilation for AX650/NPU1 | Available |
| Qwen fused S4 compilation | Existing 0.5B and 14B S4 builds prove model-level `llm_build --weight_type s4` | Available |
| Split graph through `llm_build` | No local schema or example exposes a partial transformer block | Unverified |
| Vendor split-layer tooling | `ax-llm` is a host runtime/configuration project; it selects complete per-layer AXModels and has no exporter/compiler | Not available |
| LittleBit factor reuse | Four existing factor AXModels accept runtime packed weights; layer-local manifests are compatible | Verified |

## How the existing model was built

The original Qwen2.5-Coder-14B checkpoint is available locally. The retained
preparation scripts demonstrate checkpoint reduction, not graph export:

- `export/prepare_s4_layer0.py` selects layer 0, embeddings, final norm and
  `lm_head`, then writes `checkpoints/Qwen2.5-Coder-14B-S4-Layer0/`.
- `export/prepare_s4_four_layers.py` combines the prepared layer 0 with
  original layers 1-3.
- The documented OMEN command uses
  `pulsar2 llm_build --input_path ... --hidden_state_type bf16
  --weight_type s4 --post_weight_type s8 --kv_cache_len 1023
  --prefill_len 128 --chip AX650 --parallel 4`.

The complete 14B artifacts on the Pi are named
`qwen2_p128_l{i}_together.axmodel` plus `qwen2_post.axmodel`. The local
workspace contains the 0.5B S4 build logs/artifacts and the four-layer
preparation checkpoint, but not the complete 14B compiled AXModels.

The available ONNX files are projection-level or experimental control graphs:
factor V/U, dense down, binary/LUT variants and controls. They are not
intermediate graphs for the complete Qwen transformer block.

## Required split graph contract

The validated persistent-KV runtime establishes the following complete-layer
contract:

### Decode group

- `input`: BF16 `[1, 1, 5120]`
- `K_cache`: BF16 `[1, 1023, 1024]`
- `V_cache`: BF16 `[1, 1023, 1024]`
- `indices`: UINT32 `[1, 1]`
- `mask`: BF16 `[1, 1, 1024]`
- outputs `K_cache_out`, `V_cache_out`: BF16 `[1, 1, 1024]`
- output hidden: BF16 `[1, 1, 5120]`

### Prefill group

- `input`: BF16 `[1, 128, 5120]`
- `K_cache`, `V_cache`: dummy BF16 `[1, 1, 5120]`
- `indices`: UINT32 `[1, 128]`
- `mask`: BF16 `[1, 128, 128]`
- outputs `K_cache_out`, `V_cache_out`: BF16 `[1, 128, 1024]`
- output hidden: BF16 `[1, 128, 5120]`

The split attention graph must preserve the K/V names, shapes, group indices,
BF16/UINT32 dtypes, causal-mask convention (`-65536`, permitted positions
zero), RoPE/KV-head geometry and persistent device-side cache update behavior.
The hidden output semantic must be defined explicitly. The shortest useful
boundary is:

- graph output: attention output plus residual, before the MLP;
- CPU side: post-attention RMSNorm, compact gate/up/down MLP, then residual
  addition.

If post-attention RMSNorm remains in the graph, the graph must additionally
expose the residual needed by the CPU MLP. Keeping the norm on the CPU is
simpler and matches the existing `CPUTransformerINT4` data flow.

The current persistent implementation directly sets the AXCL context, uploads
non-cache inputs, executes a group, copies `K_cache_out`/`V_cache_out` into
device-resident cache slots, and downloads the hidden output
(`runtime/qwen14b_hybrid_persistent_kv.py:23-164`). The same mechanism can be
retained if the split graph uses this contract.

## Can attention, normalization and residuals be exported independently?

The source checkpoint contains all required attention projections, biases,
RMSNorm vectors and configuration. The project also contains Python code that
implements attention, RoPE, residual handling and cache orchestration.
However, no script exports these operations as a standalone ONNX graph.

Generic ONNX can represent the required operations, but the following are
unverified for this exact AX8850/Qwen graph:

- dynamic causal attention with the existing two shape groups;
- AXCL support for the desired cache update and indexed K/V writes;
- exact BF16 attention and RMSNorm lowering;
- graph output boundaries that preserve numerical equivalence;
- generic `build` support for the full attention graph at this size.

The `llm_build` path is verified for complete Qwen transformer checkpoints,
not for a partial attention block. Therefore the export and compilation
pipeline is an OMEN requirement, not a Pi-side task.

## LittleBit factor graph reuse

The existing factor graphs can be reused without modification after a split.
They are independent projection graphs with runtime-supplied packed weights,
not layer-embedded constants. The physical runtime loads the same four graph
files and switches layer-local manifests/weights. The six-instance test
confirmed independent resident weights and repeatable outputs for layers 42-47.

The split experiment therefore needs only:

- an earlier-layer compact manifest and weights, or conventional CPU INT4
  MLP weights;
- the existing four factor AXModels;
- the existing calibration and `CompactMLPPhysical` path.

No factor recompilation is implied by moving the MLP from a CPU tail layer to
an earlier layer.

## Memory and graph reclamation

The current 42 complete NPU layer sessions occupy 6658 MiB CMM, with an
observed increment of roughly 158 MiB per complete layer. A complete layer
must be omitted from `PersistentHybrid.load_npu()` before the split session
is loaded; merely loading the split graph alongside it would exceed the
accepted safety budget.

The existing `close_model()`/AXCL cleanup path can reclaim the omitted
complete-layer session. The exact CMM cost of the new attention-only graph is
unknown and must be measured on the Pi. The correct gate remains:

`new split graph + MLP resident allocation + integration allowance <= 254 MiB`

relative to the 6658 MiB baseline and 128 MiB reserve. The six compact MLP
capacity result (+133 MiB) is an engineering upper-bound experiment, not a
license to integrate six layers.

## Minimum implementation for one proof of concept

### OMEN-side

1. Use one quality-approved earlier layer; do not choose it from memory
   capacity alone.
2. Create an exporter from the original checkpoint that emits only the
   attention/KV portion with the two required shape groups.
3. Preserve the exact hidden-state boundary and save reference tensors for
   prefill, decode, K/V outputs and the CPU MLP input.
4. Compile one graph with Pulsar2 and retain compiler metadata, input/output
   names, sizes, CMM estimate and numerical checks.
5. Confirm that the graph's K/V outputs can be copied into the existing
   persistent cache layout.

### Pi-side

1. Add a layer-index-specific session loader for the new attention graph.
2. Skip the corresponding complete `qwen2_p128_lN_together.axmodel`.
3. Add a CPU layer object for that layer's post-attention norm and MLP.
4. Route `prefill()` and `decode()` through the split attention session,
   then CPU MLP, while leaving all other layers and the output head unchanged.
5. Compare hidden states/logits against the original complete-layer graph
   before measuring throughput or integrating additional layers.

This is a small isolated runtime extension, not a replacement of the
persistent-KV runtime. The existing IO-sharing mechanism, reset behavior and
cleanup path should remain unchanged.

## Exact blocker and OMEN handoff

The blocker is not the Pi runtime or LittleBit factor execution. It is the
absence of a verified split attention export and compiler contract. The OMEN
Copilot needs:

- `checkpoints/Qwen2.5-Coder-14B-Instruct/` and its six safetensor shards;
- the model config and tokenizer only for export validation;
- Pulsar2 4.2 / toolchain commit `751f68f9` in the existing
  `littlebit-pulsar2-gpu` container;
- a new exporter for one selected layer;
- a two-group calibration/reference set;
- compiler output including `build_context.json`, input/output metadata,
  CMM/AXModel size and numerical comparison;
- no Pi deployment until the graph contract is confirmed.

The vendor `ax-llm` source does not remove this blocker. Its documented
configuration supports layer-indexed complete AXModel filenames and runtime
KV handling, but it does not export or splice internal MLP/attention
subgraphs. It can be consulted for naming and cache lifecycle ideas only.

## Recommended next step

Wait for OMEN's model-level INT4 quality selection. Once one earlier layer is
approved, perform one bounded OMEN export/compile attempt for that layer's
attention-only graph. If Pulsar2 rejects the partial graph or cannot preserve
the required K/V interface, stop and retain the current 42-NPU/6-CPU
architecture; a complete-layer replacement would be a different, slower and
higher-risk path.


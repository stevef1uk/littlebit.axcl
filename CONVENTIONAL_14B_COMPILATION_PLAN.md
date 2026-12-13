# Conventional 14B Compilation and Residency Plan

## Scope and current state

This is a read-only investigation. The outstanding M23 functional task
evaluation remains active and untouched. No compilation, quantization,
retraining, dependency change, baseline modification, or Raspberry Pi
service change was performed.

The validated conventional 14B artifact is:

`compiled/qwen_coder_14b_s4_ctx1024/`

Its build settings were:

```text
hidden_state_type=bf16
weight_type=s4
post_weight_type=s8
kv_cache_len=1023
prefill_len=128
chip=AX650
parallel=4
check_level=0
```

The build produced 48 layer AXModels and one `qwen2_post.axmodel` in
approximately 118 minutes. Each layer file is exactly 157,701,456 bytes;
the post model is 854,134,784 bytes; the BF16 embedding table is
1,557,135,360 bytes. The compiled directory is approximately 9.3 GiB.
The embedding table is host-mapped by the validated runtime rather than
loaded into CMM.

The current persistent-KV deployment intentionally keeps 42 transformer
layers on AX8850 and runs layers 42--47 plus the output head through CPU
INT4. It measured 6,658--6,701 MiB CMM, 1.795 warm decode tokens/s, and
stable thermal behavior. This is the valid baseline for any future change.

## Why 48 layers do not currently fit

The 42 compiled layer files occupy:

`42 × 157,701,456 = 6,623,461,152 bytes = 6,316.6 MiB`

The measured loaded baseline is approximately 6,658 MiB, leaving roughly
341 MiB of layer/runtime allocation overhead. Adding the six missing layer
files requires another:

`6 × 157,701,456 = 946,208,736 bytes = 902.4 MiB`

A direct extrapolation therefore predicts approximately 7,560 MiB CMM for
all 48 layers using the same graph format and runtime buffers. Against the
7,040 MiB device CMM, the zero-reserve shortfall is approximately 520 MiB.
With a conservative 256 MiB reserve, the shortfall is approximately 776 MiB;
with a safer 512 MiB reserve, approximately 1,032 MiB.

This explains the observed six-layer CPU tail. It is an estimate based on
measured 42-layer CMM and exact layer file sizes, not a claim that CMM
allocation is perfectly linear.

The compiled `qwen2_post.axmodel` is not part of this 42-layer CPU-head
baseline. Loading the post/head graph in addition would worsen residency,
not solve it. The BF16 embedding table is host-mapped and does not account
for the CMM shortfall.

## Context and buffer accounting

For the 14B model, each layer has KV dimension 1024 and BF16 K/V storage.
The persistent cache costs approximately:

| Cache capacity | 42 resident layers | 48 layers |
|---:|---:|---:|
| 1024 positions | 168 MiB | 192 MiB |
| 512 positions | 84 MiB | 96 MiB |
| 256 positions | 42 MiB | 48 MiB |

Reducing `kv_cache_len` from 1023 to 511 could save roughly 84 MiB for
42 resident layers, or 96 MiB for 48 layers, subject to compiler/runtime
buffer behavior. It cannot close the estimated 520 MiB zero-reserve gap by
itself. The current `prefill_len=128` also allocates prefill activations and
cache outputs; reducing it may save additional workspace, but no local
measurement or compiler report quantifies that saving.

## Candidate memory-saving mechanisms

| Proposal | Verified capability | Expected saving | Quality risk | Effort/performance |
|---|---|---:|---|---|
| Reduce KV capacity to 512 or 256 | Supported by existing `llm_build` parameter and runtime shape design, but not built for 14B | ~84/126 MiB at 42 layers; ~96/144 MiB at 48 | Limits usable context | Small compile and runtime validation; may improve memory only |
| Reduce prefill length from 128 | Parameter is supported; saving unmeasured | Likely tens to low hundreds MiB | Shorter prompts require chunking or rejection | Small compile/runtime validation; may hurt TTFT for long prompts |
| Keep CPU INT4 output head | Already verified in current baseline | Avoids loading the 854 MiB post graph into CMM | CPU latency and quality must be validated | No compiler work; preserves current behavior |
| Use S4 for all transformer weights | Already verified | Current layer representation is already S4 | No new quality risk relative to baseline | No saving available without a different format |
| Use S4 for post/head | Not verified; local documentation identifies post choices as BF16, S8, and FP8, not S4 | Potentially hundreds of MiB | Unsupported or quality loss | High blocker; needs a separate approved compiler experiment |
| Lower hidden-state precision | Not established for this model/runtime | Potentially significant | Numerical quality and operator compatibility risk | Compiler-gated; no local evidence |
| Compiler memory sharing/folding flags | No documented llm_build flag or local artifact proves this | Unknown | Could alter graph behavior | Low confidence; inspect `--help`/vendor source only |
| Constant/buffer deduplication | Device-resident constants are demonstrated, but deduplication is not | Unknown | Possible graph/runtime incompatibility | Low confidence; no measured opportunity |
| More `--parallel` | `parallel=4` is a build setting, not demonstrated CMM compression | None expected | Build/runtime compatibility | Not a residency solution |
| `check_level=0` | Used for the validated build; validation level is compile-time checking | None expected | Lower diagnostics only | Not a residency solution |

No verified option currently reduces the per-layer S4 AXModel enough to
recover all six missing layers. Context reduction is the only low-risk
conventional experiment with a quantified mechanism, but it is insufficient
alone.

## Full NPU residency assessment

With the current 157.7 MB/layer S4 graph and 7,040 MiB CMM, full 48-layer
residency is **not realistically achievable with a safe reserve**. It would
need approximately 7,560 MiB under the measured linear estimate before a
reserve, versus 7,040 MiB available.

An entirely NPU-resident 14B model could become possible only through a
materially different compiled representation, such as a supported lower
post/head format, smaller per-layer graph allocation, or a compiler/runtime
that shares buffers more aggressively. None is demonstrated locally.
Reducing KV capacity and prefill length may make a marginal improvement but
does not establish full residency.

The practical quality-preserving path remains the validated 42-NPU/6-CPU
hybrid, while the RPi Copilot investigates CPU-tail performance. A future
all-NPU claim must be based on measured CMM after loading all 48 layers and
the actual runtime buffers, not on serialized artifact size.

## Smallest useful approved experiment

Do not launch it without approval. The smallest experiment with a credible
memory question is a **single-layer or four-layer 14B rebuild** using the
same checkpoint and S4/S8 settings but `kv_cache_len=511` and
`prefill_len=64`, written to a new output directory. Compare:

1. compiler acceptance and output signatures;
2. one-layer AXModel bytes;
3. loaded CMM with one and four layers;
4. prefill/decode numerical equivalence on existing frozen inputs;
5. extrapolated 48-layer CMM and usable context.

This isolates context/workspace savings without risking the validated full
artifact. If the measured saving is below roughly 100 MiB per 42-layer
deployment, stop; it cannot solve the residency gap. A separate post/head
format experiment should not be combined with this test.

## Vendor AX-LLM runtime compatibility

The workspace contains AXCL/axengine runtimes and preserved compiled
artifacts, but no evidence that the vendor AX-LLM runtime can consume this
14B artifact directory unchanged. The generated two-group prefill/decode
cache layout required a custom Python runtime, and the validated
`qwen14b_hybrid_persistent_kv.py` performs explicit shape-group execution
and device-side K/V slot copies. The existing 0.5B AX-LLM path is not a
14B compatibility proof.

Therefore:

- **Compiled artifact reuse:** verified through the custom axengine runtime.
- **Unmodified vendor AX-LLM reuse:** unverified and unlikely without
  adapter work for tensor names, shape groups, cache layout, embeddings, and
  CPU-head handling.
- **Recompilation requirement:** not required for the existing 42-layer
  baseline; required for any changed context or quantization configuration.

## Priority order

1. Preserve and finish the active functional evaluation.
2. Keep the 42-layer persistent-KV baseline as the performance/quality
   control; do not modify it.
3. If an approved bounded compile is desired, test reduced KV/prefill
   capacity first, with new output paths and no production replacement.
4. Treat post/head lower-bit support and full 48-layer residency as
   compiler-gated research questions, not assumed capabilities.
5. Do not spend effort on `parallel`, `check_level`, or archive-size
   optimizations unless vendor documentation or a measured compiler diff
   shows a CMM effect.

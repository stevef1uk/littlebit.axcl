# BF16 final readiness report

Date: 2027-01-01. Decision task only; no BF16 runtime implementation.

## Decision: CONDITIONAL GO

A **limited, backend-specific feasibility study** is justified, not yet a
BF16 runtime implementation. Transformers exposes a clear sequence of tensor
dtypes and rounding boundaries, and a reference-only reconstruction reproduced
one token's BF16 expert aggregation exactly. However, native C++ parity,
backend-dependent linear arithmetic, top-k ties and KV values remain
unverified. Exact expert-set agreement with the BF16 reference is a hard
requirement, including ties. No general tolerance is supported.

Keep the validated FP32 persistent runtime as the usable baseline. The
condition for proceeding is a separately authorized, small native-versus-
PyTorch experiment on the same host and checkpoint tensors. Passing it would
justify a review of a limited implementation; it would not itself establish
full BF16 correctness or Pi performance.

## Evidence and scope

- Earlier evidence: [Phase 2 results](bf16_phase2_reference_20270101.json),
  [instrumentation](research/moe_four_worker/qwen3_bf16_phase2.py), and
  [initial report](docs/BF16_PRECISION_INVESTIGATION_20270101.md).
- New focused, reference-only evidence:
  [probe](research/moe_four_worker/bf16_final_gate_probe_20270101.py) and
  [results](bf16_final_gate_probe_v2_20270101.json). The earlier
  [first probe result](bf16_final_gate_probe_20270101.json) is preserved.
- Local x86-64 CPU, PyTorch 2.8.0+cu128 CPU execution, Transformers 4.55.0,
  eager attention, one thread, MKLDNN enabled, reported CPU capability AVX512.
  Tokens `[151644, 872, 198]`, positions `[17, 18, 19]`, causal attention,
  pinned checkpoint. This is one input, not a population or hardware study.
- The new probe generates the layer-2 input using BF16 reference layers 0
  and 1, then feeds that **identical BF16-representable layer input** to
  BF16 and FP32 layer-2 attention/router paths. Stage metrics below compare
  BF16 tensors to FP32 tensors rounded to BF16, unless stated otherwise.

## Layer-2 routing: observations, not inferred root cause

The first observed differing tensor in the same-input layer-2 trace is the
input RMSNorm output: maximum absolute difference 0.0009765625, RMS
0.00003984. This identifies an early rounding/operation difference, not
proof that it causes the expert change. The first observed **discrete**
disagreement is router top-k.

| Same-input stage | Max absolute | RMS |
| --- | ---: | ---: |
| Q / K / V projections | 0.0009766 / 0.0009766 / 0.0004883 | 0.00006488 / 0.00007405 / 0.00004451 |
| Q / K normalization | 0.0625 / 0.125 | 0.005373 / 0.007520 |
| Attention probabilities | 0.015625 | 0.002501 |
| Attention output projection | 0.00390625 | 0.0001494 |
| Attention residual | 0.015625 | 0.0003406 |
| Post-attention RMSNorm | 0.25 | 0.003411 |
| Router logits | 0.03125 | 0.01370 |

These are whole-tensor comparisons, not additive causal contributions.
The previously cited post-norm maximum 0.5 and RMS 0.007403 compare
**separately propagated BF16 and FP32 inputs**, not identical layer-2
inputs. They do not prove an RMSNorm root cause.

Using the **same BF16 post-norm tensor** for both router linear operations:

- BF16 logits for experts 16 and 42 are both `-5.75`; FP32 logits are
  `-5.7522259` and `-5.7497926`, respectively.
- FP32 top-k selects 42; rounding those FP32 logits to BF16 before the
  FP32 softmax/top-k selects 16, matching the BF16 selection in this case.
  This demonstrates that the BF16 logit rounding boundary and top-k tie
  behavior can account for the observed decision under this controlled
  input. It does **not** prove which linear accumulator or upstream operation
  produced the end-to-end difference.
- Replacing one BF16 intermediate at a time with the corresponding rounded
  FP32 value (input norm, Q/K/V projection, Q/K norm, attention output,
  residual or post norm) retained expert 16 in this case. These are isolated
  interventions, not a unique decomposition: interactions and alternate
  rounding orders remain untested. For token 0, causal attention has only one
  available key, so Q/K changes alone cannot explain its attention weighting.
- Five consecutive reruns within one process reproduced expert 16 in BF16
  and expert 42 in FP32, with identical candidate logits. This is repeatability
  for one process/backend, not a cross-run or cross-platform guarantee.

The earlier report's claims that post-attention RMSNorm was the earliest
precision-relevant divergence and that the router-linear backend under the
same post-norm activation was proven responsible were too strong. The earlier
Phase 2 same-layer-input run did not hold post-norm activations equal. The
controlled result above narrows the cause to a **possible rounding/tie
mechanism**, without identifying a unique root cause.

## Expert arithmetic at actual Qwen3 dimensions

The focused probe uses layer-2 token-0 BF16 post-norm input and BF16
checkpoint weights for the eight selected experts. The comparison below is
expert 16's BF16 PyTorch execution versus FP32 PyTorch execution from the
same BF16-representable input and weights. Later-row differences include
earlier rounding; they are not native-runtime error or tolerances. Full
per-expert data and isolated same-input SiLU/product/down/weight results are
in the new JSON.

| Operation | Input -> output dtype; output shape | Max absolute | RMS |
| --- | --- | ---: | ---: |
| Gate linear | BF16 `[1,2048]` and BF16 `[768,2048]` weight -> BF16 `[1,768]` | 0.007591 | 0.001360 |
| Up linear | BF16 `[1,2048]` and BF16 `[768,2048]` weight -> BF16 `[1,768]` | 0.007673 | 0.001575 |
| SiLU | BF16 `[1,768]` -> BF16 `[1,768]` | 0.006460 | 0.0009253 |
| SiLU times up | BF16 operands `[1,768]` -> BF16 `[1,768]` | 0.008290 | 0.0009608 |
| Down linear | BF16 `[1,768]` and BF16 `[2048,768]` weight -> BF16 `[1,2048]` | 0.002609 | 0.0005987 |
| Route weighting | BF16 down `[1,2048]`, BF16 weight -> BF16 `[1,2048]` | 0.0001334 | 0.00003330 |

For expert 16, isolated comparisons using identical BF16 operands converted
to FP32 give max/RMS: SiLU 0.005146/0.0006348; product
0.006775/0.0004847; down 0.001895/0.0002808; weighting
0.00007057/0.00001363. These isolate inputs, but not the internal arithmetic
used by the CPU kernels.

For all eight selected experts, BF16 `F.linear` and `x @ weight.T` matched
exactly in gate/up `[1,2048] x [2048,768]` and down
`[1,768] x [768,2048]` on this backend. They may share an implementation;
this is not independent proof of accumulator precision. Internal accumulator
type and reduction order were not observed and can depend on CPU, PyTorch,
backend and matrix/batch shape.

Using the same BF16 route weights, inputs and selected experts, manually
weighting and accumulating BF16 expert outputs in ascending expert order
matched the Transformers BF16 MoE output exactly for this token. The BF16
aggregate versus an FP32 execution on those same inputs, weights and routes
had max absolute difference 0.007847 and RMS 0.0007416. That comparison
includes all expert arithmetic and accumulation differences; it is not an
independent aggregation-error measurement.

## Confirmed and unresolved contract

| Area | Confirmed for inspected eager reference | Unresolved before native parity |
| --- | --- | --- |
| RMSNorm | Cast input to FP32, mean of squares and rsqrt in FP32; cast normalized value to input dtype **before** multiplying by norm weight. | Native reduction order and BF16 multiply parity. |
| QKV and expert linear | BF16 inputs/weights yield BF16 outputs in tested reference paths. | Accumulator, reduction, batch-shape and backend dependence; native C++ not measured. |
| RoPE | Frequency/cos/sin computed FP32 then cast to input dtype; rotary multiply and add operate on BF16 tensors in BF16 mode. | Bitwise parity of trig and BF16 operation boundaries on target backend. |
| Attention | Eager BF16 matmul, scalar scaling and mask addition precede FP32 softmax; probabilities cast to query dtype, then BF16 context matmul and output projection. | Internal reductions and scalar/mask rounding on target; the prior design's blanket “FP32 scaling” statement is not established by the reference source. |
| Router | BF16 logits; FP32 softmax, FP32 top-k and normalization, then weights cast to hidden dtype. | PyTorch top-k tie selection is not guaranteed stable across platforms; implement and validate exact observed BF16-reference sets, not a presumed expert-ID tie rule. |
| Expert | BF16 gate/up, SiLU output, product, down and weighted output observed; reference aggregates expert-grouped with BF16 `index_add_`. | Native SiLU approximation, rounding and accumulation equivalence across routes/batches. |
| Residual and KV | BF16 residual tensors; DynamicCache stored BF16 K/V in the tested case. | KV value parity and isolation through chunked prefill, batched and repeated decode. Earlier checks of dtype and final output do not establish this. |
| Lifecycle | Existing FP32 pool has fingerprint verification, poisoned-pool cleanup and recovery. | BF16 isolation, failure and retry have not been implemented or tested. |

The earlier Phase 2 instrumentation compares some common expert tensors by
array position even when routed token assignments differ, and records
`router_probabilities_full` after a cast. Those values must not be used as
independent FP32-probability or aligned per-token expert evidence. Neither
the previous nor the new results establish a native BF16 implementation.

## Acceptance criteria for a future implementation

The comparison oracle is the **BF16 Transformers reference**, not the FP32
baseline. FP32 remains unchanged and continues to pass its existing tests.

1. **Intermediates:** verify shapes, dtype and non-finite/mask patterns
   exactly; measure max absolute, RMS and relative errors at every boundary
   with identical inputs. First seek exact BF16 results. Any operation-level
   numeric allowance requires independent repeated reference measurements
   over documented shapes, inputs and backends, analysis of boundary
   sensitivity, and review *before* judging implementation results; do not
   choose a threshold to fit an observed failure.
2. **Routing:** compare full exact expert sets per token, including this tie
   and near-ties, across causal/masked/batch/chunked/decode scenarios. A
   mismatch is a failure even if outputs are numerically close. If PyTorch
   tie behavior changes by backend, exact compatibility may require pinning
   the backend/version; without that, the correctness objective is unmet.
3. **KV cache:** assert exact precision/identity isolation and reject
   cross-mode reuse; compare keys and values at each update/read against
   DynamicCache, then compare cached to uncached reference execution. Any
   allowed value difference needs a separately reviewed cache-specific basis.
4. **Final layer outputs:** require routing agreement first, then compare
   each layer to BF16 reference with independently justified output criteria.
   Never infer correctness from final output alone.
5. **Repeated decode:** use multi-token and chunked prefill, token-at-a-time
   and repeated decode, masks and two-item batches; compare every layer,
   route and KV state to corresponding reference runs. Do not assume the
   reference itself is bit-identical across chunkings.
6. **Lifecycle:** preserve FP32 tests; separately test dtype-tagged sessions,
   expert caches, fingerprints, request identities and payload validation;
   inject worker failure, verify no partial KV commit, poisoned-pool cleanup
   and successful recovery with a new pool.

No universal BF16 tolerance is proposed.

## Smallest next step and stopping condition

After separate authorization, run one bounded local experiment comparing an
identified native C++/library backend against this exact PyTorch version on
the captured layer-2 token and actual expert gate/up/down shapes, including
BF16 conversion, SiLU/product and the tied router top-k. Record backend/CPU,
identical inputs, per-operation errors and exact selected sets. Compilation
requires explicit approval under the project guardrails; no Pi work is
authorized by this report.

**Stop** and retain FP32 as the completed research result if the selected
backend cannot reproduce the BF16 reference's exact routing on the tie or
cannot support explicit measured rounding boundaries without an unacceptable
dependency/portability cost. A passing single case only permits review of a
broader controlled corpus and isolated BF16 design; it is not authorization
to implement the persistent runtime.

No performance or native-C++ feasibility measurement was made in this gate.

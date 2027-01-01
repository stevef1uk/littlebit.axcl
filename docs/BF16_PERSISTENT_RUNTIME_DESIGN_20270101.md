# BF16 Persistent Runtime Design

Status: design only — not implemented  
Date: 2027-01-01

This document proposes an explicit BF16 alternate path for the existing
four-worker persistent runtime. It does not authorize code changes. The
validated FP32 path, existing tests and numerical tolerances are preserved.

## 1. Design goal

The BF16 path must execute BF16 checkpoint weights and BF16 activations as
an identifiable precision mode. It must not convert the complete expert
computation to FP32 and label the result BF16.

FP32 remains the compatibility/correctness baseline. BF16 and FP32 pools,
resident expert caches and KV state are separate even when their checkpoint
fingerprint is identical.

## 2. Component boundaries

### Existing components to preserve

- `PersistentRuntime` owns process lifetime, sockets, locks and worker
  cleanup.
- `CheckpointFingerprint` verifies immutable checkpoint metadata and
  signatures.
- `persistent_worker.py` owns one worker's expert LRU cache.
- `execute_layers()` owns layer sequencing, attention/cache state and
  aggregation.
- Existing FP32 protocol version 1 remains unchanged and rejected by BF16
  endpoints unless explicit compatibility logic is added later.

### BF16 components

1. A dtype-aware request builder for BF16 or FP32 routes.
2. BF16 weight storage in each worker, with no implicit conversion to FP32
   resident weights.
3. A dtype-aware expert implementation that receives BF16 activations and
   returns BF16/FP32 intermediate tensors according to the captured contract.
4. Separate BF16 KV cache state in `AttentionCache` and `ModelCache`.
5. A BF16 protocol frame with explicit dtype and tensor layout fields.
6. Instrumentation hooks outside the FP32 numerical path.

The BF16 and FP32 implementations must be selectable branches, not an
in-place dtype variable added to the FP32 arithmetic path.

## 3. Tensor and operation contract

The reference behavior established in Phase 2 is authoritative until a later
reference run supersedes it.

| Operation | Required dtype/order |
| --- | --- |
| RMSNorm weight | BF16 checkpoint weight in BF16 mode; cast or normalize according to module contract |
| RMSNorm variance | FP32 accumulation; `hidden_states.float().pow(2).mean(...)` |
| RMSNorm output | Cast normalized FP32 result back to input dtype |
| Embedding input | BF16 tensor in BF16 mode |
| Q/K/V projection | BF16 linear input and BF16 resident weight; BF16 output in observed CPU reference mode |
| Q/K RMSNorm | FP32 variance accumulation, cast output to BF16 |
| RoPE cos/sin | Build in FP32, cast cos/sin to BF16 immediately before rotary multiplication |
| RoPE application | BF16 Q/K plus BF16 cos/sin; retain BF16 output contract |
| Attention logits | Matmul BF16 Q/K, followed by FP32 scaling policy; preserve masked `-inf` behavior explicitly |
| Attention softmax | FP32 softmax, cast probabilities back to query dtype |
| Attention context | BF16 attention probabilities times BF16 KV values under the CPU backend's BF16 matmul contract |
| Attention output projection | BF16 context input and BF16 weight, BF16 output |
| Attention residual | Add attention output to residual in the BF16 tensor dtype |
| Post-attention RMSNorm | FP32 variance accumulation, cast output to BF16 |
| Router linear | BF16 input and BF16 gate weight, BF16 logits in the observed mode |
| Router softmax | Convert logits to FP32, compute softmax in FP32 |
| Top-k | Apply after FP32 softmax, no BF16 tie/ordering shortcut |
| Route weights | Normalize in FP32, then cast normalized selected weights to BF16 only as the expert output contract requires |
| Gate projection | BF16 input and BF16 weight, BF16 gate output; backend accumulation measured separately |
| Up projection | BF16 input and BF16 weight, BF16 up output |
| SiLU | Exact reference activation function; behavior on BF16 intermediate must be captured, not inferred |
| Gate/up product | BF16 elementwise product unless a measured reference contract says otherwise |
| Down projection | BF16 product input and BF16 down weight, BF16 output |
| Expert aggregation | Route in expert-grouped deterministic order; weight and index in explicit FP32/BF16 types; sum deterministically |
| Final residual | Add BF16 expert aggregate to BF16 post-attention residual |
| KV key/value storage | Store BF16 keys and values inherited from BF16 K/V projections |
| KV decode read | BF16 cache keys/values, FP32 attention softmax, BF16 probabilities/context |

The design must not convert each intermediate to FP32 before an operation
unless the operation is explicitly required to use FP32. The existing FP32
path will remain byte-for-byte behaviorally separate.

## 4. Dtype isolation

### Resident expert weights

The worker LRU key must include:

```text
(checkpoint_fingerprint, runtime_precision, worker_session, layer, expert)
```

`runtime_precision` is an exact enum, for example `fp32` or `bf16`. It must
not be inferred from tensor values.

An FP32 worker cache and a BF16 worker cache must not share weight objects,
even if workers are long-lived processes launched by the same `PersistentRuntime`.
The cleanest boundary is separate pools: an FP32 `PersistentRuntime` and a
BF16 runtime instance are different runtime types/instances.

Each BF16 resident expert is one of:

- BF16 storage tensors, or
- explicitly managed BF16 payload containers with BF16 dtypes.

Raw BF16 uint16 storage may be used only behind a typed BF16 adapter. It must
not be silently exposed as or converted to an FP32 weight array.

### KV state

Add explicit fields to attention/model cache state:

- `precision: "fp32" | "bf16"`
- `key_dtype`
- `value_dtype`
- `checkpoint_fingerprint`
- `session_id`
- `request_id or cache_generation`

Cache validation must reject:

- FP32 cache passed to a BF16 request;
- BF16 cache passed to an FP32 request;
- cache reuse across checkpoint fingerprints;
- cache reuse across runtime sessions;
- cache shapes or dtypes inconsistent with the precision contract.

The existing cache API must keep its FP32 default. BF16 cache creation must
be explicit and cannot occur by generic dtype inference.

### Runtime and worker identities

Pool startup metadata must include precision, protocol version and pool
session identity. The worker ready, work and result frames must echo all
three values. A mismatch invalidates the request and pool.

Checkpoint fingerprinting is unchanged: the fingerprint still covers the
checkpoint snapshot. It is made a component of the worker cache key and cache
identity, but precision is never substituted for fingerprint verification.

## 5. Wire protocol

The existing private protocol is FP32-specific:

- header version 1;
- JSON metadata;
- FP32 activations/logits;
- FP32 expert results;
- 8 MiB default payload bound.

A BF16 protocol should be versioned separately and not reinterpret existing
version-1 messages.

Recommended requirements:

- bump `VERSION` or add a BF16 protocol constant for BF16-only frames;
- add mandatory metadata fields:
  - `protocol_version`
  - `precision`
  - `tensor_layout`
  - `payload_dtype`
  - `result_dtype`
  - `fingerprint`
  - `session`
  - `request`
  - `worker`
  - `layer`
- `precision` accepts only `fp32` or `bf16`;
- BF16 work frame rejects FP32-only field combinations;
- payload limits are element-count validated, not only byte-size validated;
- BF16 payload length must match exactly:
  `2 * tokens * (hidden + experts)` for BF16 activations/logits;
- BF16 expert result length must match exactly:
  `2 * route_count * hidden`;
- SHA-256 covers the exact payload bytes;
- route weights and route identities are explicit;
- no payload is accepted with a dtype or shape inferred from byte length.

FP32 protocol version 1 may remain unchanged. Version 2 should be explicitly
declared BF16 or precision-generic and every field should be strict. Existing
FP32 messages sent to BF16 workers or BF16 messages sent to FP32 workers
must fail closed.

If a separate protocol module is not practical, the first implementation
step must add no polymorphism to the existing version-1 decoder. Existing
FP32 tests should continue to exercise the original format.

## 6. Worker failure and recovery

BF16 worker behavior follows the existing poison-and-dispose model:

1. A malformed BF16 frame, dtype mismatch, payload hash failure or worker
   failure marks the pool poisoned.
2. Every socket is closed.
3. Surviving PIDs receive bounded terminate/kill cleanup.
4. Existing caches and BF16 KV state returned from the failed request are
   discarded.
5. `execute_layers()` returns no partial or KV state after failure.
6. The caller must construct a new BF16 pool and use a new BF16 cache.

Recovery must start a clean runtime session and clean worker PIDs. It must
not reuse residual BF16 expert cache entries or partially updated KV state.

The existing FP32 failure/recovery tests remain the baseline and a BF16
suite should run the same class of injected exit and malformed-payload tests.

## 7. Instrumentation

The BF16 instrumented layer must capture tensors at independent boundaries:

- input RMSNorm
- RMSNorm variance
- Q/K/V projection
- Q/K normalization
- RoPE cos/sin and rotated Q/K
- attention logits
- attention probabilities
- attention context
- attention output projection
- attention residual
- post-attention RMSNorm
- router logits
- full router probabilities
- top-k indices and route weights
- gate projection
- up projection
- SiLU output
- gate/up product
- down projection
- per-expert aggregate
- expert aggregation
- final residual
- KV key/value update and decode read

Instrumentation must report:

- input dtype
- output dtype
- max absolute difference
- max relative difference
- RMS difference
- finite/non-finite element counts
- shape
- routing agreement
- cache dtype and shape

Routing disagreement and output error are separate results. A different expert
set is a failure regardless of a small final tensor difference.

## 8. Validation matrix

| Scenario | Pass condition |
| --- | --- |
| Causal three-token prefill | BF16 stages match the independent BF16 reference; exact expert sets match |
| Masked attention | Exact valid-key behavior and exact expert sets; cache/KV dtype valid |
| Chunked prefill | Chunked and full prefill produce matching expert sets and declared tensor criteria |
| Token-at-a-time decode | KV dtype and values match reference; no cache precision cross-contamination |
| Repeated decode | Determininistic expert sets; stable resident PIDs; no cache or route drift |
| Two-item batch | Per-item expert sets and caches match independent BF16 reference |
| Cached versus uncached | KV cache case meets operation-specific criteria; no final-only equivalence |
| Worker LRU cold/warm | BF16 cache hits/misses are valid; no FP32 resident weight appears |
| Pool isolation | FP32/BF16 pools cannot reuse cache or session identity |
| Checkpoint change | Existing fingerprint verification invalidates pool |
| Worker exit | BF16 pool poisoned; no partial KV state returned |
| Retry/recovery | New pool and cache succeed with clean PIDs and session |
| Protocol mismatch | FP32/BF16 payload and dtype combinations fail closed |

No generic BF16 tolerance is introduced. Exact expert sets remain mandatory.
BF16 cache key/value storage should match the BF16 reference dtype exactly.

## 9. Numerical policy

Every operation needs its own evidence-based acceptance threshold.

The evidence set for an operation tolerance should include:

- at least multiple deterministic prompts;
- identical BF16 and FP32 inputs;
- causal, masked, batched and decode cases;
- no routing disagreement unless the test explicitly diagnoses routing;
- backend CPU shape/size coverage;
- repeated runs for stable numerical behavior;
- separate BF16-versus-reference and BF16-cached-versus-uncached results.

Operation tolerance is justified only if the measured distribution is stable
and the operation's downstream behavior is not the cause of a routing
disagreement or cache semantic change.

For each operation, record whether BF16 and reference values are:

- exact;
- equal after BF16 rounding;
- within a measured absolute/RMS bound;
- non-comparable because the backend contract is unknown.

Final-output tolerance is the last derived metric, not the first. It must
sum plausibly to stage differences and expert routing agreement. It must not
be tuned to make an implementation pass.

If routing disagrees, the test fails even if the final tensor is close.

## 10. Remaining unknowns

1. CPU BF16 matrix accumulator behavior is backend-dependent and not established
   beyond measured PyTorch 2.8.0 CPU probes.
2. BF16 linear and matmul behavior must be compared for representative Q/K/V,
   gate/up/down and output shapes.
3. SiLU, gate/up product and down projection do not yet have independent
   measured BF16 stage references.
4. BF16 KV cache exactness is not established beyond dynamic-cache dtype
   inspection and small causal checks.
5. The upstream layer-2 divergence could originate in attention/RMSNorm
   post-attention stages or their amplification rather than router softmax.
   The layer-2 top-k margin of expert 16 versus 42 must be investigated at
   every upstream tensor.
6. Masked BF16 attention logits contain negative-infinity entries in the
   Phase 2 probe; behavior must be tested in the native implementation.
7. Backend-dependent K/V repeat, bmm, einsum and matmul accumulation need
   separate experiments.

## 11. Targeted unresolved experiments

Before implementation, run:

1. PyTorch CPU BF16 linear versus matmul for Q/K/V, gate/up/down and output
   projection shapes.
2. BF16 linear accumulation distribution across random inputs and multiple
   matrix sizes.
3. Hooked SiLU BF16, gate/up BF16 product and down BF16 output.
4. BF16 and FP32 post-attention RMSNorm at identical layer-2 input.
5. BF16 and FP32 router logits and FP32 router weights on identical
   post-attention tensors.
6. KV key/value exact dtype and values for full-prefix, chunked prefill and
   decode.
7. Cache and expert differences for masked attention and two-item batches.
8. Repeated decode at several positions to detect route or accumulation drift.
9. Backend matrix probes outside the existing 512x512 and 2048/768/4096
   shapes.

## 12. Staged implementation plan

### Stage A — Dtype and cache scaffolding

- add explicit BF16 runtime mode;
- add precision fields to cache state;
- preserve FP32 defaults;
- add strict cache validation;
- add protocol constants/fields without changing protocol version 1.

No BF16 expert arithmetic is enabled.

### Stage B — Reference BF16 expert worker

- load BF16 weights without FP32 resident conversion;
- implement only the captured BF16 expert operation contract;
- return BF16 intermediate/instrumentation according to reference;
- preserve worker ownership and LRU lifecycle.

No final pool is enabled until routing and stage checks pass.

### Stage C — Attention and KV integration

- add BF16 attention state and dtype-aware cache;
- preserve FP32 cache behavior;
- validate chunked prefill and decode isolation;
- keep BF16 softmax and RMSNorm FP32 where measured.

### Stage D — Isolated BF16 validation

- run all cases in the validation matrix;
- compare exact expert sets;
- compare operation stages and cache values;
- run worker-failure and recovery tests;
- do not enable BF16 by default.

### Stage E — Review gate

Implementation remains disabled until the measured operation contracts and
any derived tolerances are reviewed. No tolerance may be relaxed for a routing
disagreement or final output mismatch.

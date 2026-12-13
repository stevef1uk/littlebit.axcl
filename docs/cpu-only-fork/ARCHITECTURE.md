# CPU-only runtime architecture

**Status:** Historical proposed architecture, not a description of the current
runtime. See [VALIDATION.md](./VALIDATION.md) and the
[four-Pi baseline](../four-pi-baseline.md) for subsequent experiments.

## 1. Scope and invariants

- All inference executes on host CPUs. Do not initialize AXCL, access an NPU, or link
  the CPU targets to AXCL.
- Use LittleBit.AXCL's own model loader, CPU kernels, worker protocol and coordinator.
- Keep the NPU deployments and their source paths intact; this is a parallel CPU-only
  deployment design.
- Keep model weights and compiled vendor artifacts out of source control. Preserve the
  existing distinction between independently authored code, upstream model terms and
  vendor SDK terms; see [LICENSES.md](../LICENSES.md).
- Do not infer CPU performance from AXCL measurements. Report measurements separately
  from projections.

## 2. Initial topology

```text
                         control/results
                 +----------------------------+
                 |                            v
+----------------+---+   token IDs   +---------+----------+
| rpi8c            |---------------> | rpi5d              |
| coordinator      |                 | embeddings         |
| 0.5B CPU draft   |                 | target layers [0,k)|
+------------------+                 +---------+----------+
                                                |
                                      hidden states (F32 first)
                                                v
                                      +---------+----------+
                                      | rpi58              |
                                      | target layers [k,N)|
                                      | final norm + head  |
                                      +--------------------+
```

`rpi8c` runs the draft model and coordinator in ordinary host processes. It must not
load an NPU model. The two target workers form one contiguous 7B layer pipeline.
Embeddings belong to the first target stage; final norm and LM head belong to the last.
The initial split should be chosen from measured layer-weight sizes, memory headroom and
per-layer timings. A half-and-half split is only a starting candidate, not an asserted
optimal placement.

The coordinator manages requests, draft proposals, verification decisions and
client-visible tokens. Target workers own only their assigned 7B layers and per-request
KV state. The coordinator does not relay hidden states between target stages; the
worker-to-worker data connection carries the layer activations.

## 3. Execution paths

### 3.1 Distributed greedy baseline

Before speculative decoding, the coordinator sends prompt token IDs to the first target
worker. The workers run embeddings and their assigned layers in order; the final worker
applies the head and returns the target's greedy token. The coordinator repeats this
one-token request path. This gives a correctness baseline for the distributed 7B
target, not a throughput claim.

### 3.2 Speculative decoding

The initial design uses verification width four: one pending target token plus up to
three draft proposals. The coordinator:

1. Advances the 0.5B CPU draft and produces candidate token IDs.
2. Sends the pending token and proposal batch to the first 7B target stage.
3. Has each target stage process the batch and pass hidden states to the next stage.
4. Receives the target's greedy decision for every relevant row from the final stage.
5. Accepts the matching draft prefix, emits the target correction or bonus token, and
   commits only the matching target and draft KV positions.
6. Rolls back all uncommitted KV rows on every worker before the next cycle.

The exact row/token alignment must match ordinary target greedy decoding at every
position. EOS, context limit, zero accepted proposals, reset and disconnect paths are
part of the correctness contract. Never truncate the target vocabulary to save time.

The current coordinator sends one token per decode step. The current worker protocol
has single-result token/logit messages and reset, but no distributed KV rollback
operation. Batched row results and transactional cache control therefore require
protocol and implementation work; they are not implied by the existing batch-prefill
path.

## 4. Model and cache ownership

- Use the existing LittleBit INT4 block format only when the target weights have been
  converted to and validated against that format. It is not GGUF. See
  [model-format.md](../model-format.md).
- The CPU format stores 32 INT4 values with one scale per block. Do not treat the
  M63 `.axmodel` files or an RTN/G128 checkpoint as directly loadable CPU shards; a
  conversion path and resulting quality checks are required.
- Add an explicit, versioned model manifest for model dimensions, vocabulary,
  tokenizer identity, quantization, context, tensor files and shard ranges. The
  manifest proposal in `model-format.md` is not currently consumed by the worker.
- Workers load only their assigned target layers plus the first-stage embedding or
  last-stage head files. Use memory mapping and validate exact file sizes before
  serving.
- Each target worker owns the KV cache for its layers. The draft keeps an independent
  local cache on `rpi8c`. A request reset or failed cycle must not leave the workers at
  different positions.
- Verify tokenizer equivalence and valid token ranges before enabling speculation.
  The existing 0.5B CPU configuration and 7B target use different vocabulary sizes.
  A proposal outside the target's valid range must be rejected explicitly, never
  silently remapped.

## 5. Transport and failure handling

Reuse the custom binary TCP transport as the starting point; do not send model weights
over the activation path. Keep F32 hidden-state transport initially for a clear numeric
reference. Lower-precision transport is a separate optimization requiring equivalence
tests.

The protocol must identify the model/manifest hash, protocol version, worker role,
layer range and request/position. It must reject incompatible models, non-contiguous
layer ranges, invalid tensor lengths, stale request IDs and position mismatches.
Distributed speculative execution needs explicit batch-result and cache-commit/rollback
messages.

The current protocol does not authenticate peers. Bind workers only to the trusted
private network and firewall their ports; do not expose them to the public internet.
If a stage disconnects or returns an error, fail the active request, reset or recreate
all affected worker state, and surface the error. Do not retry from stale KV state or
return a success-shaped partial response.

## 6. Out of scope

- AXCL, NPU inference, compiled AXModel artifacts or NPU use on `rpi8c`.
- Ollama, k3s, or unrelated resident worker processes.
- Tensor parallelism over Ethernet, model-weight streaming, GGUF loading, sampling, or
  multi-user scheduling in the first functional version.
- Claims that adding Pis improves single-request latency. The layer pipeline and
  network may increase latency; only measured end-to-end results can establish benefit.

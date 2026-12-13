# M23 Physical Scaling Report

Date: 2026-12-02

## Decision

The six-instance engineering capacity test passed, but it is not a model-quality
decision. Do not integrate layers 42-46 until OMEN reports the six-layer INT4
quality results. Preserve the accepted layer-47 hybrid as the physical
integration and numerical-validation testbed.

The unexplained latency regression was traced to the experimental runtime:
`M23PersistentHybrid` inherited the non-persistent `HybridLLM`, while the
accepted baseline uses `PersistentHybrid`. The hybrid therefore did not retain
device-side K/V state. The isolated runtime now inherits `PersistentHybrid`.

## Priority A: matched timing

The corrected comparison used the same prompt, token cap, thread count and
runtime settings. Both produced identical eight-token output prefixes.

| Measurement | Conventional | Layer-47 hybrid |
|---|---:|---:|
| Decode mean | 544.15 ms/token | 624.97 ms/token |
| Decode median | 544.78 ms/token | 620.99 ms/token |
| Decode P95 | 546.40 ms/token | 642.98 ms/token |
| Sustained decode | 1.838 tok/s | 1.600 tok/s |
| NPU execute total | 3916.88 ms | 3914.20 ms |
| NPU H2D total | 868.84 ms | 902.41 ms |
| NPU D2D K/V total | 529.77 ms | 568.79 ms |
| NPU D2H total | 202.97 ms | 210.30 ms |
| Runtime CMM loaded | 6658 MiB | 6680 MiB |

The unchanged NPU execution total differs by only 2.68 ms over the measured
run. The corrected hybrid's remaining overhead is approximately 80.82 ms/token,
consistent with replacing the conventional layer-47 MLP with the measured
LittleBit path. The hybrid compact forward accumulated 3895.58 ms over the
prefill/decode MLP calls, approximately 82.9 ms per call; factor execution and
compact down projection were included in that measurement.

The prior approximately 1148.5 ms/token result was not an intrinsic LittleBit
cost. It included the non-persistent K/V execution path.

Instrumentation also required two harness-only corrections: forwarding
keyword arguments to persistent K/V copy calls, and reading factor timing from
the `_Factor` timing history. These did not change model execution.

## Priority B: six resident instances

The physical test loaded independent compact instances for layers 42-47 using
the same four compiled factor graphs and separate layer-local weights.

- Idle CMM: 18 MiB.
- Six-instance peak: 151 MiB.
- Incremental peak: 133 MiB.
- Nominal budget: 254 MiB (`7040 - 6658 - 128`).
- Projected six-layer delta with 64 MiB allowance: 197 MiB.
- All six instances passed independent numerical checks.
- Same-instance repeat digests matched.
- Cross-instance resident-weight isolation passed.
- Cleanup returned CMM to 18 MiB.
- No throttling was reported (`throttled=0x0`).

Measured per-instance allocation was approximately 22 MiB, with small
rounding variation in cumulative readings. This passes the provisional CMM
safety gate, but does not authorize six-layer integration.

## Earlier NPU-layer MLP replacement

The current NPU artifacts
`qwen2_p128_l*_together.axmodel` are complete transformer-layer graphs. The
existing persistent-KV Python path can replace a CPU tail-layer MLP because
attention, K/V handling and MLP are already separate in
`runtime/cpu_transformer_int4.py`.

An earlier NPU layer cannot have only its MLP replaced through the current
artifacts: its attention and MLP are fused in the complete layer graph. The
shortest future route that retains conventional attention and persistent K/V is
an isolated split graph for that layer's attention/K/V portion, followed by
the existing CPU transformer object and `CompactMLPPhysical` MLP hook. That
requires a new split compilation/export artifact; no existing artifact
inspected here provides it. Until such an artifact exists, replacing the
whole earlier layer on CPU is the only software route, and is not the
preferred deployment path.

## Recommended next configuration

Keep layers 42-46 conventional and retain layer 47 as the reusable physical
LittleBit testbed. Wait for OMEN's six-layer INT4 quality results before any
additional physical integration. If quality selects an earlier layer, first
produce or locate a split attention-only artifact for that layer; do not infer
layer selection from allocation capacity or isolated numerical quality alone.

Evidence:

- `benchmarks/m23_instrumented_baseline_20261202.json`
- `benchmarks/m23_instrumented_hybrid_20261202.json`
- `benchmarks/m23_six_instance_allocation_20261202.json`
- `runtime/qwen14b_hybrid_persistent_kv_m23_layer47.py`
- `runtime/qwen14b_hybrid_persistent_kv.py`
- `runtime/cpu_transformer_int4.py`
- `M23_PHYSICAL_HYBRID_REPORT.md`

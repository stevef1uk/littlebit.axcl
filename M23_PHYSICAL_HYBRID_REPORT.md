# M23 physical hybrid report

Date: 2026-12-02

## Result

One LittleBit MLP was integrated successfully into the existing persistent-KV
runtime on the Raspberry Pi. The selected layer was **47**. Conventional NPU
layers `0..41`, CPU attention/KV handling, CPU layers `42..46`, and the
conventional INT4 output head were retained. Only the layer-47 CPU MLP was
replaced by `CompactMLPPhysical`.

No AX-LLM migration, service change, dependency change, model compilation or
new CPU kernel was used.

## Factor graph reusability

The four existing factor AXModels accept runtime-supplied packed tile
buffers. `runtime/compact_mlp_physical.py` calls
`ResidentWeights.set_weights()` for each graph; the graph files do not contain
layer-specific factor constants. Layer-specific signs, scales and down
weights are in each manifest's `weights.npz`.

Layer 46 and 47 manifests are directly compatible with the graphs:

| Property | Layer 46 | Layer 47 |
|---|---:|---:|
| Hidden size | 5120 | 5120 |
| Intermediate size | 13824 | 13824 |
| Rank | 3712 | 3712 |
| V packing | int32, LSB-first | int32, LSB-first |
| U packing | int32, LSB-first | int32, LSB-first |
| Down packing | signed INT4, G32 | signed INT4, G32 |
| Payload | 57,604,096 bytes | 57,604,096 bytes |
| Held-out test relative L2 | 0.385692 | **0.352746** |
| Held-out test mean cosine | 0.917105 | 0.916498 |

Layer 47 was selected for the lower held-out relative error. It executed
without recompilation. The four graph handles uploaded 17,580,032 packed
factor bytes; the complete layer payload, including down weights and scales,
was 57,604,096 bytes.

Selected artifact hashes were verified after transfer:

```text
manifest.json  a0da6191a0180921f188908b6716de775057bd62fba625034d39bb9a8b440584
weights.npz    c181edde5bf3f11041021cdf2318fd316272a5843617f56808d6660f8a0c2583
gate V         5f327948f283e6eca87cc49205d550098062a1f2b398b7bd657b1bfad1fb1ad3
gate U         d51d15b1e8ff445a604461960efc233e83f37727369123a57a90a03cd1d90843
up V           88e4157c9831fcac23e4b26dd783958c347af3cc4ce8c9e38ca1d7b91695eaff
up U           e41db5de12ad2e4dab391602658f499e09e2bd043a458ad8d44215b0f4312407
```

## Isolated physical MLP

Experiment: `benchmarks/m23_layer47_physical_mlp_20261202.json`.

The test used four deterministic FP32 inputs generated with seed `20261202`.
The independent reference was a separate NumPy implementation of the packed
binary factors, residual quantization, SiLU and compact signed-INT4 down
projection.

| Measurement | Result |
|---|---:|
| Physical output relative L2 vs software reference | 0.0087615 |
| Mean row cosine | 0.9999614 |
| Maximum absolute difference | 0.123137 |
| Factor graph handles | 4 |
| Factor upload bytes | 17,580,032 |
| Weight-switch time | 271.5 ms |
| MLP forward mean | 82.23 ms |
| MLP forward P95 | 83.41 ms |
| Baseline CMM | 18 MiB |
| Peak isolated CMM | 40 MiB |
| Isolated CMM delta | **22 MiB** |
| Host RSS after weights | 556.8 MiB current RSS |
| Process peak RSS | 1125.3 MiB (`ru_maxrss`, includes the software reference) |
| Post-cleanup CMM | 18 MiB |
| Throttling | `0x0` |

The measured isolated delta plus a provisional 64 MiB integration allowance
was 86 MiB. This passed the nominal 254 MiB additional-allocation budget
(7040 - 6658 - 128).

## Integrated physical comparison

Experiments:

- `benchmarks/m23_persistent_kv_baseline_20261202.json`
- `benchmarks/m23_persistent_kv_layer47_20261202.json`

Both used the same short coding prompt, 24-token cap, two threads and two
repeated generations. The baseline and hybrid produced identical 17-token
coding responses on both repetitions. Reset reproducibility passed in both
cases.

| Measurement | Conventional baseline | Layer-47 hybrid |
|---|---:|---:|
| Resident NPU layers | 42 | 42 |
| Runtime CMM during generation | 6658 MiB | **6680 MiB** |
| Post-cleanup CMM | 18 MiB | 18 MiB |
| First run decode | 1.826 tok/s | 0.871 tok/s |
| Second run decode | 1.836 tok/s | 0.870 tok/s |
| First run decode mean | 547.7 ms | 1147.9 ms |
| Second run decode mean | 544.8 ms | 1149.1 ms |
| Layer-47 MLP mean | not applicable | 83.73 ms |
| First run TTFT | 10.261 s | 9.653 s |
| Second run TTFT | 7.320 s | 9.330 s |
| Visible tokens | 17 | 17 |
| Reset reproducibility | passed | passed |

Measured integrated CMM increased by 22 MiB, matching the isolated factor
allocation. It remained 360 MiB below total CMM and 232 MiB above the
provisional 128 MiB reserve. Host available RAM remained above 6.7 GiB during
the hybrid run; swap remained available and no thermal or throttling fault
occurred.

The hybrid decode slowdown is expected: one CPU tail-layer MLP now performs
four AXCL factor graph calls plus host-mediated factor orchestration and an
ARM INT4 down projection per token. This first experiment validates mixed
execution and memory safety, not throughput improvement. The measured result
is approximately 0.870 tok/s versus the accepted 1.81–1.83 tok/s baseline.

## Measured versus estimated

**Measured:**

- layer-47 artifact hashes and manifest compatibility;
- isolated 22 MiB CMM delta and 82.23 ms mean MLP latency;
- isolated numerical agreement with the independent reference;
- integrated 6680 MiB CMM;
- exact short-prompt token output and reset reproducibility;
- 0.870 tok/s hybrid decode;
- cleanup to 18 MiB CMM.

**Estimated or not yet demonstrated:**

- quality on longer prompts and broader coding workloads;
- whether six resident compact graph sets fit with sufficient reserve;
- throughput after all six CPU tail-layer MLPs are replaced;
- any end-to-end accuracy claim for a multi-layer LittleBit model.

## Shortest route to remaining CPU tail layers

Do not switch compact weights on every token. That would add the measured
approximately 271 ms weight-switch operation repeatedly and would make the
runtime impractical.

The shortest next route is to construct one resident `CompactMLPPhysical`
instance per CPU tail layer (`42..47`) while sharing the same four graph
artifacts, with each instance retaining its layer-local packed weights and
calibration. This avoids per-token weight switching. Before full integration,
run a six-instance isolated allocation test:

```text
expected CMM delta ≈ 6 × 22 MiB = 132 MiB
provisional integration allowance = 64 MiB
projected delta ≈ 196 MiB < 254 MiB gate
```

The 196 MiB value is an estimate, not permission to proceed without
measurement. If the six-instance isolated peak exceeds the 254 MiB budget or
has unstable allocation behavior, stop and retain the one-layer result.
Layer selection should remain quality-driven; the existing records identify
layers 38–44 as more difficult, so the remaining tail should be integrated
one layer at a time with the same numerical and CMM gate.


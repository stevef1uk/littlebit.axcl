# Conventional 7B Decode Ceiling

Date: 2026-12-02

The existing fully NPU-resident 7B runtime was profiled without changing
model partitioning, AXModels or execution behavior. The warm coding prompt
generated 80 tokens naturally. Evidence is in
`benchmarks/qwen7b_decode_profile.json`.

## Decode-only timing

Measured over 79 warm decode steps:

| Component | ms/token | Share |
|---|---:|---:|
| Transformer NPU execution | 208.58 | 77.75% |
| Transformer hidden-state H2D | 16.30 | 6.08% |
| Transformer hidden-state D2H | 5.40 | 2.01% |
| Persistent K/V D2D copies | 9.18 | 3.42% |
| S8 output-head NPU execution | 26.38 | 9.83% |
| Output-head H2D + D2H | 1.18 | 0.44% |
| Sampling | 0.51 | 0.19% |
| Host orchestration residual | 0.73 | 0.27% |
| **Total** | **268.25** | **100.00%** |

The 28 transformer layers generated 2,212 engine calls, 6,636 transformer
H2D transfers, 2,212 hidden-state D2H transfers and 4,424 persistent-K/V
D2D copies. The output head generated 79 engine calls.

AXCL exposes no separate synchronization timing in this path. The measured
engine-execution interval includes context selection and the blocking engine
call; synchronization cannot be separated without a different runtime/API.
The host residual is calculated as total wall time minus all measured
component intervals and sampling, so it is not an independently observed
timer.

## Ceiling and conclusion

Measured total: **268.25 ms/token**, or **3.728 tok/s**.

If every measured transfer, sampling and host-residual cost were eliminated,
the remaining transformer and output-head execution would still be
**234.95 ms/token**, an idealized ceiling of **4.256 tok/s**. Reaching
10 tok/s requires 100 ms/token, so the existing compiled AXModels cannot
reach the new target through host-side optimization or buffer-copy removal
alone. The dominant blocker is compiled NPU transformer execution itself.

The run remained thermally stable (`0x0` throttling), at 4354 MiB CMM, and
cleanup returned CMM to 18 MiB.

# M2 NEON optimisation study

Date: 2027-01-01. Research only; no production inference integration.

## Scope and compatibility

The [reference implementation](https://github.com/realPJL/M2-Air-qwen4-baremetal)
was inspected at commit
[`3b9f5ecec2c21542ec701521f6eb4ddc195d118e`](https://github.com/realPJL/M2-Air-qwen4-baremetal/tree/3b9f5ecec2c21542ec701521f6eb4ddc195d118e)
(MIT). The isolated experiment here is independently written for
LittleBit's `Block` format; it does not copy reference code.

Pi 5's Cortex-A76 supports NEON and DotProd, not I8MM. The reference also
contains ARMv8.6 I8MM paths; those are not used in the experiment.
Apple M2 cache, memory bandwidth, asymmetric P/E cores, macOS VM behaviour,
and scheduler differ substantially from the Pi. Reference performance
claims cannot be transferred to this cluster.

The reference runtime describes a 40-layer model with 256 routed experts,
a shared expert, recurrent and sparse-attention components and a separate
native MTP layer. It is not the pinned Qwen3-Coder checkpoint, which has
48 layers, 128 routed experts per layer, top-8 routing and no shared-expert
tensors in its complete pinned header inventory. Do not equate architectures.

## Techniques versus LittleBit

| Technique | Reference evidence and purpose | LittleBit assessment |
| --- | --- | --- |
| Unpack once for multiple tokens | [1x2 DotProd](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L2244) and [1x4](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L1880) reuse one decoded weight block across token vectors. The reference Q4_K format has different scales and offsets. | Already present in [`int4_matmul_reuse`](../backends/arm_cpu/multiseq_step_20261213.cpp) and the [exact hybrid](../backends/arm_cpu/multiseq_step_hybrid_int4.cpp), including 2, 3, 4, 5 and 8-token tiles. The separate [`LITTLEBIT_EXPERIMENTAL_BATCH`](../CMakeLists.txt) prototype also handles 2-4 tokens. Do not reimplement the same operation. |
| Multiple output rows | [Four-row DotProd](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L654) shares activation loads across four weight rows. This is a different reuse axis from multiple tokens per weight row. | A [single-token four-row prototype](../benchmarks/bench_single_token_profile_20261213.cpp) already exists. Its [previous Pi measurements](../results/cpu_single_token_profile_20261213.txt) showed 0.64-0.84x baseline speed on its tested dense shapes, so reuse alone does not guarantee improvement. |
| Branchless packed scales | [Bulk unpack](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L24) extracts packed Q4_K scale/min fields. | LittleBit's [20-byte block](../common/quantization/quant_block.h) stores one FP32 scale directly per 32 weights, so this exact extraction is inapplicable. |
| NEON lookup tables | [IQ4_NL dequantization](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L152) maps nonlinear codes with `vqtbl1q_s8`. | NEON table lookup is A76-compatible, but LittleBit's linear offset-8 INT4 needs only mask/shift/subtract. Use a lookup table only for a separately specified nonlinear format and measure it. |
| Fused projection and activation | [Dual gate/up matvec and SwiGLU](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L1495) shares activation loads, then immediately applies SiLU and multiply; [weighted output accumulation](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L1532) avoids another temporary. | LittleBit has separate gate/up matmuls and [`silu_mul_inplace`](../backends/arm_cpu/ops.h). A fused experiment may reduce loads/temporaries, but reference approximate SiLU and FMA can change results; compare against existing math and exact-token behaviour first. |
| Prefetch | [Weight-block prefetch](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L668) and [expert page advice](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_model.c#L1251) attempt to overlap access with work. | Compiler prefetch and Linux `madvise` are available, but distances, page effects and memory pressure need Pi measurements. The earlier four-row prototype bundled prefetch with other changes and was slower; it does not isolate prefetch's effect. Do not disturb existing paged runtimes. |
| Grouping and scheduling | [Batched MoE](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_model.c#L2365) groups tokens by expert, sorts active experts by bucket size and uses an atomic task counter; workers have private buffers and reduce at the end. | The [MoE router](../common/distributed/moe_routing.h) already groups routes by expert and rank; it does not execute them. Extend this plan, rather than building another router, for any future scheduling study. |
| Hot experts | [Cache admission](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_model.c#L1294) counts hits and fills empty per-layer slots; once full, this implementation does **not** evict entries despite older CLOCK-LFU comments. Batch admission order favours larger current buckets. | The placement simulator can model explicit replicas and costs, but there is no measured Qwen3 popularity distribution or production cache. Dynamic admission, eviction, network ownership and memory pressure need separate designs and tests. |
| Native MTP and verification | The reference [MTP state](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/include/q4_model.h#L109) and [generation loop](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/main.c#L190) use a separate native layer, batched verification, acceptance and rollback. | LittleBit already has [opt-in adaptive speculative depth](ADAPTIVE_SPECULATION.md) with an external draft model and target verification. The pinned Qwen3 config and all 18,867 pinned tensor names contain no identified MTP/`nextn` head; native MTP cannot be assumed or loaded from this checkpoint on that evidence. |

Reference `F_NOCACHE`, Mach RSS APIs, Apple P/E-core discovery and the
associated scheduling choices are macOS/Apple-specific; `madvise` exists
on Linux but its semantics and costs require separate validation. The
reference also contains I8MM paths which must not be used on A76.
Its [three-token dispatch](https://github.com/realPJL/M2-Air-qwen4-baremetal/blob/3b9f5ecec2c21542ec701521f6eb4ddc195d118e/src/q4_quant_neon.c#L2435)
uses the four-token implementation with the last input duplicated; the
comment describing dedicated 1x3 kernels should not be read as a separate
Q4_K 1x3 inner loop.

## Isolated 2x2 DotProd experiment

Because multi-token weight reuse already exists, the new
[`neon_2x2_20270101.cpp`](../research/neon_2x2_20270101.cpp) tests a
narrower combination: two output rows and two tokens, reusing each
unpacked LittleBit block across the tokens and each activation block across
the rows. Other batch sizes delegate to the existing hybrid implementation.
It is a standalone research executable, not linked to or dispatched by
production. It uses NEON DotProd, LittleBit quantization/workspace and
`-ffp-contract=off` to preserve the scalar accumulation order.

### Correctness and hardware checks

On rpi5d, the scalar reference matched the candidate **exactly** for
random and zero inputs; input widths 32, 96, 768 and 2048; output widths
1, 2, 3, 7 and 32; batches 1-5; and 1 or 4 threads. This includes odd
output tails and fallback batches; only batch 2 exercises the new tile.
The benchmark also checked exact output equality against both existing
NEON implementations for each measured shape and thread count.

The target reported `asimddp`. Disassembly of the test executable showed
56 `sdot`/`udot` instructions and no `smmla`, `ummla` or `usmmla`
mnemonics. This establishes instruction compatibility for this binary, not
inference correctness or all A76 systems.

### Measured results

The following are actual **warm-cache synthetic microbenchmark** medians
on one Pi 5 (rpi5d), 2027-01-01, not four-node or model inference results.
Three methods were measured in rotating order, nine repetitions each,
batch 2, with activation quantization included. Default is
`int4_matmul_bn`; hybrid is the existing opt-in exact
`int4_matmul_reuse`; tile is the new experiment. Full output and health
snapshot: [comparison results](../results/neon_2x2_rpi5d_comparison_v2_20270101.txt).
An [earlier two-method run](../results/neon_2x2_rpi5d_20270101.txt) is
retained separately. A failed initial launch caused by a mistyped binary
name did not execute a test or benchmark.

| Input x output | Threads | Default ms | Hybrid ms | 2x2 ms | Hybrid / 2x2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 x 768 | 1 | 0.508514 | 0.408218 | 0.429367 | 0.9507 |
| 2048 x 768 | 4 | 0.138721 | 0.108777 | 0.113758 | 0.9562 |
| 768 x 2048 | 1 | 0.501940 | 0.399293 | 0.427810 | 0.9333 |
| 768 x 2048 | 4 | 0.130888 | 0.104258 | 0.111147 | 0.9380 |
| 2048 x 4096 | 1 | 2.173813 | 1.496135 | 1.771595 | 0.8445 |
| 2048 x 4096 | 4 | 0.578754 | 0.407755 | 0.497069 | 0.8203 |

The candidate was faster than the default in these samples but slower than
the existing hybrid in **every** measured case. Do not integrate it based
on these results. The test is a single run per configuration, not a
statistical performance guarantee. Shapes represent individual Qwen3
projections, not a loaded model. Cache residency, input distribution,
quantization cost and scheduling affect results.

`throttled=0x0` before and after the comparison, temperature rose from
51.6 C to 52.7 C, and `MemAvailable` remained over 5 GiB. Swap was
already in use and increased slightly in the later snapshot; these are
shared-system observations, not proof of attribution. No Pi service or
production binary was changed.

### Reproduction

Only run on an approved Pi experiment target after checking health and
available memory. From the repository root, using a new output directory:

```sh
out=$(mktemp -d /tmp/littlebit-neon2x2-repro.XXXXXX)
g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -ffp-contract=off \
  -I. -Ibackends/arm_cpu \
  research/neon_2x2_20270101.cpp common/quantization/quant_block.cpp \
  backends/arm_cpu/scalar_matmul.cpp backends/arm_cpu/neon_matmul.cpp \
  backends/arm_cpu/quantized_matmul.cpp \
  backends/arm_cpu/multiseq_step_hybrid_int4.cpp -o "$out/neon_2x2"
OMP_NUM_THREADS=4 "$out/neon_2x2" --test
OMP_NUM_THREADS=4 "$out/neon_2x2" --bench
```

The default kernel uses OpenMP's configured thread count when parallel;
`OMP_NUM_THREADS=4` therefore matters for the four-thread comparison.
Input generation, shapes, warmup and timing order are in the source.
Preserve new results separately; record compiler, clock, temperature,
throttling, memory and background activity. Measure cold/streaming as well
as warm-cache cases, multiple runs, tail shapes and token batches before
making broader claims.

## MoE scheduling and next steps

Grouping selected routes by expert can amortize unpacking for prefill or
multi-request batches; for a single token, each selected expert normally
has only one item and weight reuse across tokens is unavailable. The
existing grouped route and owner indices are a suitable research input.
An offline scheduler can compare largest-bucket-first versus static order,
per-node queues, task splitting, imbalance and worker-local accumulation.
Include gather/scatter, inter-node traffic, synchronisation, popularity
changes, memory capacity, cache misses and tiny-batch overhead. A local
atomic counter is not distributed work stealing: network placement,
replication and scheduling require explicit ownership and correctness.
There is no shared-expert task for this particular Qwen3 checkpoint.

Recommended next step, subject to approval: continue the checkpoint
download and verify the remaining local hashes, then study representative
expert-route distributions and a separately benchmarked fused gate/up
path. Retain the existing hybrid as the baseline. Do not infer native MTP,
distributed inference feasibility or a Pi-cluster speedup from this study.

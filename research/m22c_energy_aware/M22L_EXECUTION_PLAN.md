# M22L — Storage-Constrained Representation Investigation

## Status and constraints

This is an execution plan only. No M22L GPU, compiler, Raspberry Pi, or
production-runtime experiment has been launched. GitHub `main` remains
`DESIGN.md` v0.15; M22J/M22K remain local research.

The fixed comparison budget is the standardized LittleBit V1 layer-1–47 MLP
payload:

```text
payload = 57,604,096 bytes = 54.935546875 MiB
```

The measured layer-42 deployment directory is 57,611,198 bytes including the
NPZ archive, `manifest.json`, and `validation.json`. No architecture, rank
policy, binary encoding, scale format, or physical inference operation is
changed by this plan.

## Phase 1 — Exact V1 storage accounting

Dimensions are hidden `H=5120`, intermediate `I=13824`, and rank `r=3712`.
Packed factor rows use 32-bit LSB-first words, so binary factor bytes are:

```text
U_bytes = 4 * ceil(I*r / 32)
V_bytes = 4 * ceil(H*r / 32)
```

Each binary branch retains four FP32 scale vectors:

```text
scale_bytes = 4 * (I + H + 2*r)
```

For V1 at rank 3712:

| Component | Shape | Dtype | Bytes |
|---|---:|---|---:|
| Gate U packed | 13824 x 116 int32 words | int32 | 6,414,336 |
| Gate V packed | 3712 x 160 int32 words | int32 | 2,375,680 |
| Gate scales | 13824 + 3712 + 3712 + 5120 | float32 | 105,472 |
| Up U packed | 13824 x 116 int32 words | int32 | 6,414,336 |
| Up V packed | 3712 x 160 int32 words | int32 | 2,375,680 |
| Up scales | 13824 + 3712 + 3712 + 5120 | float32 | 105,472 |
| Down packed | 5120 x 6912 bytes | uint8 | 35,389,440 |
| Down G32 scales | 5120 x 432 | float16 | 4,423,680 |
| **Payload** |  |  | **57,604,096** |

Gate and up each consume 8,895,488 bytes. The dense INT4-G32 down projection
consumes 39,813,120 bytes. The stored NPZ is 57,607,602 bytes, 3,506 bytes
above the raw arrays due to archive headers/alignment. The two sidecar JSON
files add 3,596 bytes in the measured layer-42 directory. Candidate exports
must measure their actual archive overhead; planning reserves the V1 archive
overhead plus sidecars rather than treating nominal bit width as deployed
size.

## Phase 2 — Candidate representations

The following formulas include packed factor bytes and scale bytes. `b(r)`
denotes a binary branch, `m(r, V4)` a binary-U/int4-V branch,
`m(r, U4)` an int4-U/binary-V branch, and `d4(q)` an int4 G32 low-rank
down pair:

```text
b(r) = ceil(I*r/8) + ceil(H*r/8) + 4*(I + H + 2*r)
m(r,V4) = ceil(I*r/8) + ceil(H*r/2) + 4*(I + H + 2*r)
m(r,U4) = ceil(I*r/2) + ceil(H*r/8) + 4*(I + H + 2*r)

d4(q) = ceil(H*q/2) + ceil(q*I/2)
        + 2*(H*ceil(q/32) + q*ceil(I/32))
```

All low-bit factors are padded to their actual packing word/nibble
boundaries. The candidates below are deliberately diagnostic configurations;
their storage totals do not authorize deployment.

| Config | Gate/up representation | Down representation | Payload bytes | Payload MiB |
|---|---|---|---:|---:|
| **A control** | binary U/V, 3712/3712 | dense INT4 G32 | 57,604,096 | 54.9355 |
| **B nonuniform rank** | binary ranks gate 3328, up 4096 | dense INT4 G32 | 57,604,096 | 54.9355 |
| **C U1/V4** | binary U, int4 V, rank 2048 each | dense INT4 G32 | 57,561,088 | 54.8945 |
| **D U4/V1** | int4 U, binary V, rank 1152 each | dense INT4 G32 | 57,382,912 | 54.7245 |
| **E residual** | binary rank 3136 plus int4-G32 low-rank residual q=128 per branch | dense INT4 G32 | 57,594,880 | 54.9288 |
| **F down reduction** | binary U/V, rank 5120 each | int4-G32 low-rank down q=3072 | 57,217,024 | 54.5684 |

For B, the 3328/4096 allocation gives the harder up projection more rank
without changing total binary gate/up bytes. A reversed allocation is a
secondary control only if the first allocation is informative.

### 2-bit factor candidates

The first 2-bit candidates use symmetric four-level quantization while
retaining exactly the existing four FP32 scale vectors per branch. For a
factor with `n` elements and `k` bits:

```text
packed_bytes(n, k) = ceil(n*k / 8)
branch_2bit(r, U_bits, V_bits)
    = packed_bytes(I*r, U_bits)
    + packed_bytes(H*r, V_bits)
    + 4*(I + H + 2*r)
```

The requested aligned ranks produce the following exact raw payloads:

| Candidate | Gate/up representation | Rank | Branch bytes | Total payload | With measured archive/sidecars |
|---|---|---:|---:|---:|---:|
| **G** | binary U / 2-bit V | 2912 | 8,858,368 | 57,529,856 | 57,536,958 |
| **H** | 2-bit U / binary V | 2144 | 8,874,752 | 57,562,624 | 57,569,726 |
| **I** | 2-bit U / 2-bit V | 1856 | 8,880,640 | 57,574,400 | 57,581,502 |

The last column adds the measured V1 NPZ overhead of 3,506 bytes and the
measured 3,596 bytes of manifest/validation sidecars. It is a planning
estimate until the isolated exporter writes each candidate and measures the
actual archive.

The initial 2-bit codebook is explicitly:

```text
code 0: -3
code 1: -1
code 2: +1
code 3: +3
```

This is symmetric four-level quantization, not ternary quantization. The
2-bit symbols are packed four per byte, least-significant 2-bit lane first,
with code 3 (`+3`) used for padding. No extra scale vectors, zero points,
or per-codebook parameters are introduced. The existing scale convention is
retained:

```text
y = ((((x*v2) @ Vq.T) * (v1*u2)) @ Uq.T) * u1
```

where `Uq` and `Vq` now contain the four-level codebook values. This keeps
scale shapes and FP32 dtypes identical to V1. Quantization-aware training
uses nearest-code projection to the four codebook values with an identity
straight-through derivative for `-3 < latent < 3` and zero outside that
interval. Initialization uses the corresponding continuous factor checkpoint
and nearest-code projection, followed by scale calibration without adding
parameters. The isolated implementation records exhaustive 2-bit codeword
round-trips and independently decoded forward error.

Before any GPU run, an isolated exporter must:

1. write U/V 2-bit arrays using the stated code mapping and padding;
2. round-trip pack/unpack every code on representative and full layer-42
   shapes;
3. compare serialized array byte counts with the formulas above;
4. verify the four-vector scale shapes and exact forward arithmetic against
   a reference implementation; and
5. record archive, manifest and validation-file sizes separately from raw
   payload bytes.

No existing V1 exporter or artifact may be overwritten.

### Independent branch screening

Gate and up must not be forced to share a representation. Prioritize **G:
binary U / 2-bit V at rank 2912**, because it preserves the higher-capacity
U path while giving V four levels and remains closest to the established
packed-factor execution path. Train and evaluate gate and up independently
on the recovered layer-42 activation corpus.

The screening order is:

1. A historical binary rank-3712 control, reusing M22J only when checkpoint
   provenance and forward arithmetic match exactly;
2. G, independently for gate and up;
3. B's nonuniform binary rank allocation;
4. H and I;
5. C and D mixed-precision controls;
6. E residual and F reduced-down candidates only if the preceding candidates
   do not produce a meaningful quality/storage tradeoff.

For each branch record standalone projection error, cosine, per-token
quantiles, functional substitution through SwiGLU with the other branch held
at its matched control, code histograms, scale statistics, and actual storage.
Gate and up may select different candidates for the downstream matched
experiment.

For E, the residual consists of two int4 G32 factors with shapes `I x 128`
and `128 x H`, FP16 group scales, and no dense residual matrix. Its branch
storage is 8,890,880 bytes, just below the V1 branch budget. This is a
quantized low-rank residual, not the existing binary residual implementation.

For F, the down diagnostic uses int4 G32 factors with shapes `H x 3072` and
`3072 x I`, plus FP16 group scales. Gate and up use the maximum conventional
rank `min(H,I)=5120`; the resulting total remains below V1 budget. The down
factorization changes the down arithmetic and is therefore software-only
until compiler/runtime support is separately demonstrated.

### Arithmetic and intermediate dimensions

Ignoring scale, quantization and packing overhead, one gate/up projection with
rank `r` performs `H*r + r*I` multiply-accumulate operations and materializes
a rank-`r` intermediate. The corresponding values are:

| Config | Gate/up MACs per branch | Intermediate |
|---|---:|---:|
| A | 70,320,128 | 3712 |
| B gate/up | 63,045,632 / 77,594,624 | 3328 / 4096 |
| C | 38,797,312 | 2048 |
| D | 21,823,488 | 1152 |
| E main + residual | 59,408,384 + 2,424,832 | 3136 + 128 |
| F gate/up | 96,993,280 | 5120 |

The F down pair performs `H*q + q*I = 58,195,968` MACs at `q=3072`
(exact arithmetic must be recorded by the implementation), but adds a
rank-3072 intermediate and a second quantized matmul. These counts are
mathematical estimates, not hardware timings.

## Phase 3 — AX8850 feasibility

| Candidate | Existing verified path | Additional work required | Classification |
|---|---|---|---|
| A | Packed binary signs expand through Gather/Cast to S8 quantized matmul; constant packed factors also have layer-one numerical evidence | None for software; graph geometry must be regenerated for changed ranks | Plausibly compatible |
| B | Same binary U/V encoding with different tile widths | New manifests/graphs and rank-specific tiling; no hardware change authorized | Plausibly compatible, compiler-gated |
| C/D | Existing factor path is S8 after packed expansion; int4 factor unpack/matmul is not verified | Int4 nibble expansion and compatible quantized matmul graph | Software diagnostic; compiler-gated |
| E | Binary main path is compatible in principle | Int4 residual factor graph and residual accumulation | Software diagnostic; compiler-gated |
| F | Existing packed factor mechanisms could represent binary gate/up | Int4 low-rank down graph, extra intermediate, and output rescaling | Software diagnostic; compiler-gated |

Verified evidence does not establish native binary arithmetic, native int4
factor matmul, persistent packed-weight decoding, or NPU INT4 down execution.
No AX8850 graph, compiler, runtime, Pi service, or physical artifact may be
modified in M22L preparation.

## Phase 4 — Matched layer-42 experiment

Use the recovered M22H layer-42 corpus and identical train/validation/test
rows. Preserve the FP32 activation-fitted rank-3712 result as a diagnostic
upper reference only. Use validation-only checkpoint selection and record:

1. gate and up projection relative L2, cosine, per-token quantiles and
   activation-energy quantiles;
2. SwiGLU hidden-output error with a common frozen teacher down projection;
3. joint SwiGLU optimization with the same budget as V1;
4. dense FP32 down compensation;
5. simulated INT4-G32 final MLP error and held-out test results;
6. actual compact payload bytes, scales, intermediate sizes, MAC estimates,
   wall time, peak VRAM/RSS and checkpoint sizes.

The initial funnel should evaluate A–F at projection level. Advance only
representations that improve both relevant branch validation metrics by a
material margin over A or provide a clear storage/quality tradeoff. Run the
full SwiGLU/down pipeline for the strongest two candidates plus A. Do not
retain full continuous checkpoints after hashes, metrics and compact selected
states are verified.

Candidate E requires a separate residual implementation and should not be
started unless B–D fail to offer a meaningful improvement. Candidate F must
first pass a down-factorization numerical sanity check because replacing the
validated dense down projection is a larger risk than reallocating gate/up
rank.

## Explicitly untested alternatives

The following remain open and must not be described as disproven:

- improved oversampled-SVD binary initialization;
- genuine activation-aware binary basis optimization;
- targeted discrete sign optimization;
- other structured product-preserving basis transformations.

M22K alternating optimization is not a production replacement and is only the
historical control's local optimization diagnostic.

## Resource gates

Before any GPU experiment, require:

```text
free_disk >= 15 GiB
            + projected_peak_checkpoints
            + projected_evaluation_outputs
            + 20% safety headroom
```

Run one GPU job at a time, use low-priority CPU/I/O settings, set one CPU
thread initially, and monitor VRAM, RAM, swap, temperature, power and I/O
errors. The current free-space measurement must be repeated immediately before
launch; the plan does not authorize proceeding if the projected reserve fails.
Generated M22L artifacts remain below 1 GiB unless separately authorized.

## Deliverables

- this plan for review;
- a storage calculator with JSON output for all candidate formulas;
- isolated layer-42 candidate checkpoints and compact artifacts only after
  execution approval;
- `M22L_REPORT.md` containing measured quality, storage, resource and hardware
  conclusions.

Original V1 artifacts, accepted M22H–M22K evidence, recovered corpus and
validated runtimes remain untouched.

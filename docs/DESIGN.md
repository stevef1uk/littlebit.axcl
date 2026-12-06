---
status: Experimental technical report; not peer reviewed
subtitle: An experimental LittleBit-2 deployment study for resource-constrained coding language models
title: Packed Binary Weight Inference on the Axera AX8850 NPU
version: 0.26
---

# Packed Binary Weight Inference on the Axera AX8850 NPU

**Version 0.26 · 5 December 2026 · Experimental technical report**

**Authorship:** To be supplied by the project owner before publication. Experimental development and drafting were assisted by ChatGPT.

## Abstract

This report records substantial LittleBit MLP weight compression and physical
packed-factor execution on the AX8850, alongside a conventional
paging-free Qwen2.5-Coder-14B runtime on Raspberry Pi. Uniform aggressive
binary factorization introduces a significant model-level quality penalty:
the recovered-corpus Pareto screen improved from LittleBit V1 target NLL
2.095555 to 1.394926 for full dense INT4, recovering 97.90% of the V1
deficit. Conventional INT4 is therefore a substantially stronger quality
baseline than originally anticipated. Reduced serialized weight storage has
not yet translated into a demonstrated integrated inference, memory or energy
advantage: the corrected single-layer LittleBit hybrid runs at 1.600
tokens/s versus 1.838 tokens/s for the conventional persistent-KV baseline,
with CMM increasing from 6658 to 6680 MiB. Further LittleBit V1 training and
split-layer engineering are suspended pending a compelling measurable
advantage. The immediate objective is a usable local AI coding assistant on
Raspberry Pi and AX8850, prioritizing coding quality, practical context,
latency, memory stability, thermal behavior and energy per token over
parameter count or compression ratio.

The conventional Qwen2.5-Coder-7B-Instruct deployment now runs all 28
transformer layers and the S8 output head on the accelerator at 3.72–3.77
tokens/s, using 4354 MiB CMM. An 80-token warm profile establishes an
optimistic runtime-only ceiling of 4.26 tokens/s for the existing compiled
graphs. The minimum acceptable target is 7B capability and 8 tokens/s,
preferably 10 or more. Four-token speculative verification is now the primary engineering direction.
On reduced two-layer probes using real 7B weights in RTN-generated GPTQ format,
M27 demonstrates bitwise agreement with sequential execution on two individual
layers. M28 validates selective prefix capacities of 4, 128 and 512 and all
30 variable-prefix/padding cases on layer zero. Four-token execution takes
approximately 5.80–6.10 ms per layer versus 24.68 ms for four sequential calls.
Measured incremental CMM is 139–140 MiB for one layer. M31 subsequently establishes full 28-layer residency with RTN-generated
INT4 weights and sequential throughput of 4.27 tokens/s. M33 demonstrates
co-residency with a 0.5B draft and 83.71% next-token agreement over 178
coding-trace positions. M34B establishes bitwise-exact four-position hidden
states, device K/V and logits for one coding sequence across all 28 layers.
M34C measures 314.279 ms verification latency excluding heads, including
172.741 ms NPU execution and 112.266 ms host-to-device transfers. M35 and M36 reduce verification latency excluding heads to 193.907 ms
through persistent group-specific buffers, device-to-device KV copies and
hidden-state chaining. M37–M40 establish complete greedy speculative decoding
with exact generated token-ID equality against M31 on three coding prompts.
M40 reaches 6.031 tokens/s, including draft generation, verification, heads,
cache commitment and rollback, versus 4.270 tokens/s for the sequential M31
smoke test and 3.728 tokens/s for the original warm 7B profile. These
cross-run comparisons correspond to 41.2% and 61.8% higher throughput;
the matched M40 optimization control is 5.572 tokens/s. Co-resident target
and draft use 4862 MiB sampled CMM, returning to 18 MiB after cleanup.
M41E reaches 6.625 tokens/s and M44C native integration reaches 7.774
tokens/s over 177 exact reference token IDs on three coding prompts. An
interactive 256-token response reaches 8.024 tokens/s; a 512-token API
request reaches 7.552 tokens/s. These are bounded demonstrations, not
sustained 8 tokens/s across contexts. Independent coding quality, 8K
equivalence, full 14B residency and energy remain unverified. M45 draft RTN compilation and reference validation are complete, but no material matched throughput improvement is established. M48 demonstrates structured OpenAI-compatible function calling and a complete client-executed live weather tool round trip, with 9.525 and 8.006 tokens/s generation in the respective stages. Prompt processing dominates these short agent requests. General agent reliability remains unverified.


LittleBit V2 research now targets Qwen2.5-Coder-14B-Instruct exclusively on
one AX8850, preserving the existing 7B API. M50D–M50K numerical screens reject
uniform low-rank approximation and broad structured pruning as sufficient
solutions under the tested methods. At a 10% relative increase cap on both
aggregate and mean-token MLP reconstruction error, selective pruning saves
262.002 MiB of theoretical INT4 G128 payload across 47 screened layers.
With layer zero retained dense, the projected transformer payload is
6234.873 MiB against a provisional 3921 MiB budget for 8K context and a
resident draft. Down-projection compensation improves selected early layers
but not the difficult late layers. M50L identifies S4 as the lowest exposed
weight precision in Pulsar2 4.2's LLM interface; sub-INT4 execution and
resident soft compression remain unverified. M50M is approved but deferred
pending a credible compilation route. At the v0.24 cutoff no new physical V2 result was claimed.

M51A–B subsequently measure four native S4 14B 8K probe layers at 196.25 MiB mean incremental CMM and an 815 MiB head. Full residency remains projected, not achieved; conservative total 11021 MiB exceeds capacity by 3981 MiB. M52 and corrected M53 screens do not close the quality/storage gap. M54A finds no exposed independent KV precision in the installed LLM build interface. M55 structured operator exploration is approved, with results pending. No new full-model coding-quality or throughput claim is made.

M60–M62 subsequently resolve full 48-layer `Qwen2.5-Coder-14B-Instruct` deployment on one Raspberry Pi 5 + AX8850 by combining a 4K-context (`4,095`-token) hybrid split (`38` resident S4 NPU layers + `10` NEON/OpenMP CPU INT4 tail layers + early-stopping CPU INT4 head), a zero-CMM Pi 5 CPU 0.5B INT4 draft (`35.154 tok/s`, `0 MiB` CMM), `m6` (`k=5`) speculative verification, and caller-owned native C++ KV prefix-aliasing (`6,718 MiB / 7,040 MiB` CMM, returning to `18 MiB` idle). On the 5-prompt coding suite (`363` visible tokens), the end-to-end 48-layer runtime measures `5.388 tok/s` decode (`86.667%` acceptance, `5.261` tokens/cycle) and `5.642 tok/s` prefill (`7.413 tok/s` prefill / `4.739 tok/s` decode at `512` prompt tokens; `5.938 tok/s` prefill / `4.350 tok/s` decode at `1,500` prompt tokens), with `362/363` tokens matching the `42+6` 1K reference and passing reset reproducibility. A persistent OpenAI-compatible HTTP server (`benchmarks/m62/m62_server.py`) passes a live two-turn `get_weather` tool-calling round trip (`6.343 tok/s` Turn 1 decode, `7.661 tok/s` prefill / `4.505 tok/s` Turn 2 decode). Conventional INT4/S4 arithmetic is used throughout; no native binary arithmetic or full sub-bit model is claimed.

**Keywords:** edge AI, LittleBit-2, binary weights, AX8850, AXCL, Pulsar2, Joint-ITQ, quantization-aware training, coding LLMs, speculative decoding, multi-token verification.

### v0.15 abstract addendum (historical; superseded by v0.16)

The v0.15 revision consolidated full-model LittleBit V1 software integration and
the M22A–M22E compression-quality evidence. Standardized layers 01–47 each
retain a measured 57,607,602-byte compact archive, including a 57,604,096-byte
payload: rank-3712 binary gate/up factors, layer-local calibration and signed
INT4 G32 down weights. This is approximately 7.37x smaller than the
corresponding dense BF16 MLP weights, or an 86.43% reduction, before model
metadata. Layer zero remains a separate legacy hybrid implementation.

All 48 MLP replacements execute in the OMEN software integration, but this is
not a physical full-model NPU deployment. The validated persistent-KV
conventional baseline remains 1.795 warm decode tokens/s. Partial HumanEval
generation contains 30 BF16 outputs, 26 LittleBit V1 outputs and 26 matched
problems; functional scoring is pending, so no HumanEval pass rate is claimed.

M22 evidence shows strong layer and projection dependence: complete held-out
test MLP relative L2 ranges from 5.25% at layer 04 to 69.45% at layer 42,
with layers 38–44 forming a difficult region. Upstream binary projection and
nonlinear SwiGLU error dominate the difficult layers. In an independent
layer-04 substitution experiment, token-normalized gate training reduced
hidden error by approximately 40.1% and final MLP error by 39.2% on the test
split despite slightly worse standalone gate reconstruction metrics. This is
not evidence of improvement over the fully joint-trained and compensated V1
MLP. Faithful M22F joint retraining, down compensation and compact export
validation are the immediate next experiments.

### v0.16 abstract addendum (historical; superseded by v0.17)

This revision consolidates M22F-M22M and the initial M23 evidence through
2 December 2026. M22F/M22G show that operation-aware, token-normalized or
nonlinear gate objectives can improve layer-04 downstream error, but M22H
shows no generalization to layers 06 and 42 after joint training and down
compensation. M22I-M22M further show that activation-fitted FP32 factors,
diagonal balancing, alternating STE updates, scale-only controls, rank
redistribution and the tested two-bit codebook do not close the binary
representation gap under matched layer-42 tests. M23 now prioritizes a
layer-dependent hybrid, beginning with dense INT4-G32 MLPs in layers 38–44
and LittleBit V1 elsewhere; this remains a proposal.

The measured M23 five-sequence screen reports NLL 0.6034931 for V1 and
0.5271738 after restoring layers 38–44, recovering 31.83% of the V1 NLL
deficit. A paired 26-task HumanEval diagnostic has 5 BF16 passes and 6
LittleBit passes, but also 21 and 19 malformed outputs respectively, so it
does not establish an advantage. The physical baseline was rechecked with
correct addition, reset reproducibility, 1.81–1.83 tokens/s warm decode,
6658/7040 MiB CMM, 382 MiB remaining CMM, 18 MiB post-cleanup CMM and
7529 MiB post-run host RAM. These results establish priorities, not a final
hybrid model.

### v0.17 abstract addendum (historical; superseded by v0.18)

This revision consolidates the completed 32-sequence recovered-corpus M23
Pareto results, corrected physical layer-47 integration, six-instance
allocation evidence and conventional 14B residency analysis. BF16 target NLL
is 1.379922, LittleBit V1 is 2.095555, and full dense INT4 is 1.394926;
the BF16 top-1 transcription is corrected to 1.0000. The final five-task
functional evaluation is still pending, so no coding success rate or
statistical equivalence claim is made. The corrected physical hybrid reaches
1.600 tokens/s and 624.97 ms/token versus 1.838 tokens/s and 544.15 ms/token
for the conventional baseline, with measured CMM of 6680 versus 6658 MiB.
These results suspend further LittleBit development and redirect effort to
conventional 14B bounded optimization and a conventional Qwen2.5-Coder-7B
fallback.

## Contents

- [1. Motivation and scope](#1-motivation-and-scope)
- [9.34–9.40 Historical M23 decision record](#934-updated-research-priorities-historical-superseded-by-section-945)
- [9.41 Completed M23 Pareto results](#941-completed-m23-recovered-corpus-pareto-results)
- [9.42 Storage and deployment accounting](#942-storage-residency-and-deployment-accounting)
- [9.43 Physical LittleBit execution](#943-physical-littlebit-execution-and-scaling)
- [9.44 Conventional 14B residency](#944-conventional-14b-residency-constraints)
- [9.45 Historical priorities](#945-revised-project-priorities-and-practical-success-criteria-historical-superseded-by-950)
- [9.46 Research lessons](#946-research-lessons)
- [9.47 Conventional CPU optimization](#947-conventional-cpu-optimization)
- [9.48 Fully resident 7B deployment](#948-fully-resident-7b-deployment)
- [9.49 Decode profile and performance ceiling](#949-decode-profile-and-performance-ceiling)
- [9.50 Historical engineering priorities](#950-active-engineering-priorities-historical-superseded-by-956)
- [9.51 Bounded negative acceleration results](#951-bounded-negative-acceleration-results)
- [9.52 M26 prequantized-format probe](#952-m26-prequantized-format-probe)
- [9.53 M27 four-token verification](#953-m27-four-token-verification)
- [9.54 M28 selective capacities and variable prefixes](#954-m28-selective-capacities-and-variable-prefixes)
- [9.55 Speculative runtime design and budget](#955-speculative-runtime-design-and-budget)
- [9.56 Historical roadmap](#956-active-roadmap-and-acceptance-gates-historical-superseded-by-963)
- [9.57 M29 long-context verification](#957-m29-long-context-verification)
- [9.58 M30–M32 target and draft deployment](#958-m30m32-target-and-draft-deployment)
- [9.59 M33 co-residency and acceptance](#959-m33-co-residency-and-acceptance)
- [9.60 M34 and M34B correctness](#960-m34-and-m34b-correctness)
- [9.61 M34C timing](#961-m34c-timing)
- [9.62 Updated throughput budget](#962-updated-throughput-budget)
- [9.63 Historical roadmap](#963-active-roadmap-historical-superseded-by-970)
- [9.64 M35–M36 resident verification](#964-m35m36-resident-verification)
- [9.65 M37 end-to-end correctness and performance failure](#965-m37-end-to-end-correctness-and-performance-failure)
- [9.66 M38 draft rollback](#966-m38-draft-rollback)
- [9.67 M39 pending-token-first scheduling](#967-m39-pending-token-first-scheduling)
- [9.68 M40 controlled runtime optimization](#968-m40-controlled-runtime-optimization)
- [9.69 Remaining latency budget](#969-remaining-latency-budget)
- [9.70 Historical roadmap](#970-active-roadmap-historical)
- [9.71 M41 draft optimization](#971-m41-draft-optimization)
- [9.72 M42 head feasibility](#972-m42-head-feasibility)
- [9.73 M44 native runtime](#973-m44-native-runtime)
- [9.74 API deployment](#974-api-deployment)
- [9.75 M45 and 14B roadmap (historical)](#975-m45-and-14b-roadmap-historical)
- [9.76 M45 deployment results](#976-m45-deployment-results)
- [9.77 M46–M47 context and larger-model feasibility](#977-m46m47-context-and-larger-model-feasibility)
- [9.78 M48 tool calling](#978-m48-tool-calling)
- [9.79 Historical engineering priorities](#979-engineering-priorities-historical-superseded-by-985)
- [9.80 M50D–M50F numerical compression screens](#980-m50dm50f-numerical-compression-screens)
- [9.81 M50I–M50J structured pruning](#981-m50im50j-structured-pruning)
- [9.82 M50K compensated pruning](#982-m50k-compensated-pruning)
- [9.83 Corrected memory budget](#983-corrected-memory-budget)
- [9.84 M50G and M50L–M50M hardware feasibility](#984-m50g-and-m50lm50m-hardware-feasibility)
- [9.85 Historical V2 research priorities](#985-historical-v2-research-priorities-superseded-by-992)
- [9.86 M50N–M50O shared bases and joint budget](#986-m50nm50o-shared-bases-and-joint-budget)
- [9.87 M51A native 14B compilation and safety](#987-m51a-native-14b-compilation-and-safety)
- [9.88 M51B physical residency, timing and numerical diagnostics](#988-m51b-physical-residency-timing-and-numerical-diagnostics)
- [9.89 M52 shared gate/up encoder and nonlinear fitting](#989-m52-shared-gate/up-encoder-and-nonlinear-fitting)
- [9.90 M53 mixed precision and corrective audit](#990-m53-mixed-precision-and-corrective-audit)
- [9.91 M54A KV feasibility and reconciled physical budget](#991-m54a-kv-feasibility-and-reconciled-physical-budget)
- [9.92 Active M55 structured operator research (approved, results pending)](#992-active-m55-structured-operator-research-approved-results-pending)
- [9.93 M60–M60B zero-compile hybrid components and 0.5B CPU draft](#993-m60m60b-zero-compile-hybrid-components-and-05b-cpu-draft)
- [9.94 M61 two-layer parallel-2 probes and native KV prefix-aliasing](#994-m61-two-layer-parallel-2-probes-and-native-kv-prefix-aliasing)
- [9.95 M62 full 48-layer 4K m6 deployment and measured throughput](#995-m62-full-48-layer-4k-m6-deployment-and-measured-throughput)
- [9.96 M62 OpenAI-compatible HTTP API and tool-calling validation](#996-m62-openai-compatible-http-api-and-tool-calling-validation)
- [10. Reproducibility](#10-reproducibility)
- [11. Limitations and future work](#11-limitations-and-future-work)
- [12. Conclusion](#12-conclusion)

## 1. Motivation and scope

Large language models are constrained by weight storage, activation and KV-cache memory, memory bandwidth and compute. A small accelerator with several GiB of device memory cannot simply host arbitrary BF16 checkpoints. Low-rank binary factorization offers a way to reduce storage, but conventional NPU compilers typically expand weights to supported integer formats. Our question is whether packed factors can instead remain compressed until execution inside a compiled graph.

This report distinguishes four experimental results: (1) a working conventional S4 coding-model runtime with all 48 software MLPs integrated, (2) approximation and training of individual LittleBit-2 projections, (3) dynamic packed-weight NPU kernels, and (4) successful physical integration of exactly one LittleBit MLP at the layer-47 CPU tail boundary. The completed software integration is not a full physical LittleBit deployment: conventional compiled transformer layers, attention/KV handling and the output head remain in the validated runtime, and multi-layer physical selective deployment is unverified. Full physical LittleBit V1 deployment is no longer an active priority; V2 research is separately defined in Sections 9.80–9.92. We do not claim priority over existing binary-network deployment methods; a systematic literature review is pending.

## 2. Experimental platform

  -----------------------------------------------------------------------------------------
  Component                Configuration
  ------------------------ ----------------------------------------------------------------
  Host                     Raspberry Pi 5, 8 GB RAM, Debian 13 ARM64

  Accelerator              M5Stack LLM-8850AI M.2, AXCL reports AX650N

  Connection               PCIe Gen2 ×1 shared through ASMedia ASM1182e switch with NVMe

  Device CMM               7,040 MiB total; 7,022 MiB free after stopping speech services

  AXCL                     Firmware/driver reported 3.6.4; axclhost package 3.6.5

  Compiler                 Pulsar2 4.2, commit 751f68f9, AX650/NPU1 target

  Runtime                  Python axengine 0.1.3, AXCLRTExecutionProvider

  Build workstation        AMD x86-64 Linux, 32 GB RAM, RTX 4070 SUPER (12 GB VRAM)

  Training container       PyTorch 2.6.0+cu126, CUDA 12.6, Transformers 4.49.0
  -----------------------------------------------------------------------------------------

Speech services were stopped to free device memory. No kernel driver, firmware or compiler executable was modified. A nonfatal AXCL log-file permission warning was observed. Device-side worker and DSP interfaces were identified but were not used for the demonstrated kernels. Reported CMM is not a guarantee of available model-weight capacity: runtime buffers and caches also consume memory.

## 3. LittleBit-2 mathematical foundation

The upstream SamsungLabs/LittleBit implementation (inspected revision `ef9ec70`) represents a dense projection with binary factors and learned scale vectors. For input dimension $a$, output dimension $b$ and rank $r$, let $V\in\{-1,+1\}^{r\times a}$ and $U\in\{-1,+1\}^{b\times r}$. With row-vector activations $x$, the non-residual forward pass is

$$y=(((x\odot v_2)V^T)\odot(v_1\odot u_2))U^T\odot u_1.$$

Here $v_2$ has length $a$, $v_1$ and $u_2$ length $r$, and $u_1$ length $b$. Bias and optional residual branches are excluded from this analysis. LittleBit-2 changes initialization rather than the inference equation: a low-rank SVD is followed by a joint orthogonal rotation of the two latent factors toward the binary hypercube, then scale estimation and QAT. The inspected implementation uses a straight-through binary quantizer during training.

For one branch, ideal packed factor storage is $r(a+b)$ bits. Four 16-bit scale vectors add $16(a+b+2r)$ bits. Thus ideal effective storage per original dense weight is

$$q=\frac{r(a+b)+16(a+b+2r)}{ab}.$$

The upstream rank estimator uses a denominator of $a+b+16$ in the non-residual formula; explicit accounting of all four scale vectors gives $a+b+32$. Actual serialized storage also depends on scale dtype, alignment and metadata. We report actual bytes where measured rather than equating a target bit rate with a deployed model size.

Packing convention: each bit encodes +1 as zero and −1 as one, with least significant bit first. The upstream packer stores rows in 32-bit words with padding. The NPU experiment uses byte indices; factor orientation and padding must be handled explicitly when translating real factors to the kernel's \[input, output\] matrix layout.

## 4. Baseline factorized projection

A synthetic 2048 × 2048 projection at target 0.55 bits/weight and rank 544 was exported in factorized and dense forms (ONNX opset 17). Both were checked against PyTorch and ONNX Runtime. The factorized FP32 graph contains two MatMul and three Mul operations; the dense graph contains one MatMul. Pulsar2 PTQ used 64 synthetic Gaussian calibration inputs and MinMax calibration.

  Metric                         Factorized      Dense
  ---------------------------- ------------ ----------
  FP32 ONNX size (MiB)                8.518     16.000
  Compiled AXModel (MiB)              2.247      4.124
  Median latency (ms)                 0.694      0.763
  RMSE vs own FP32 reference        0.03255    0.02188
  Cosine similarity                0.999579   0.999809

The factorized model is 45.5% smaller and approximately 9.1% faster by median latency. This is a static INT8-factor result, not a packed binary deployment. Its synthetic dense reference was constructed from the same factors, so it does not measure approximation of a pretrained model. Compiler inspection showed signed INT8 factors with values ±1; enabling compiler soft compression saved only about 0.23% of the AXModel file. The generic PTQ path did not preserve bit packing.

## 5. Conventional coding-model deployment

Pulsar2's separate `llm_build` interface supports S4 weights. Qwen2.5-Coder-0.5B-Instruct was compiled with BF16 hidden states, S4 weights, 128-token prefill and 1,023 cached positions. The existing AX-LLM runtime did not handle the generated two-group cache layout correctly. A separate Python runtime was implemented using AXCL shape groups, host-managed BF16 KV caches, memory-mapped embeddings, tokenizer chat templates and greedy sampling.

The decode group uses one token and K/V cache tensors \[1,1023,128\]; the prefill group accepts 128 tokens with a causal mask and returns 128 cache entries. First-token outputs and caches matched between the two groups in a dedicated test. The output head is also executed on the NPU. Embedding lookup, sampling and cache orchestration remain host-side.

For a prompt requesting an `add_numbers(a, b)` function, the model generated correct code plus unwanted explanatory text. A 45-token prompt took 0.173 s (259.79 tokens/s); 36 generated tokens averaged 101.36 ms per decode step (9.87 tokens/s). Decode-only prompt processing took 4.463 s and produced the same completion. This is a smoke test, not a coding benchmark. A private axengine shutdown workaround was used for the standalone runtime; it should not be assumed safe for a shared service.

## 6. Real 14B projection experiments

Qwen2.5-Coder-14B-Instruct has 48 layers, hidden dimension 5120, intermediate dimension 13824 and vocabulary 152064. The studied layer-zero gate projection has 70,778,880 dense weights. The initial experiments study this gate projection; Section 6.9 extends training to the up projection.

### 6.1 Joint-ITQ initialization

Relative activation error is $\|y_s-y_t\|_2/\|y_t\|_2$, where teacher and student outputs are evaluated on synthetic Gaussian activations. No real coding corpus was used.

  ---------------------------------------------------------------------------------------------------------------------
    Target bits/weight   Rank   SVD-only error   Joint-ITQ (50 iterations) error   ITQ cosine   Initialization time (s)
  -------------------- ------ ---------------- --------------------------------- ------------ -------------------------
                  0.55   2032          0.79651                           0.67065      0.74495                     17.63

                  0.75   2776          0.79039                           0.63259      0.78063                     66.54

                  1.00   3712          0.78609                           0.59932      0.81052                    162.20
  ---------------------------------------------------------------------------------------------------------------------

Joint-ITQ improves initialization but does not produce a sufficiently accurate pretrained projection on its own. At target 1 bit, a separate convergence experiment found:

    ITQ iterations   Relative error   Time (s)
  ---------------- ---------------- ----------
                 0          0.78609       3.02
                 5          0.62492      18.78
                10          0.61114      34.83
                20          0.60342      66.57
                50          0.59932     161.89

Ten iterations recover about 93.7% of the error reduction obtained by 50 iterations in this experiment, motivating the shorter initialization for QAT. This is not a universal optimum.

### 6.2 Projection-level QAT

The frozen FP32 teacher and binary student were trained with normalized MSE, AdamW (learning rate 1e-4, zero weight decay), batch size 64, gradient clipping at 1, and 1,000 steps. Validation used a fixed independent set of 256 Gaussian activations every 50 steps. The student used rank 3712 and ten ITQ iterations. Training took 30.48 s; peak reported GPU allocation was about 1,869 MiB.

Initial relative error was 0.61077, best 0.55301 at step 350, and final 0.56715. The best checkpoint improved relative error by 9.46% versus initialization. The later deterioration supports checkpoint selection, not an assertion of convergence. Real hidden-state calibration and end-to-end distillation remain necessary.

### 6.3 Export and hardware validation

The best checkpoint contains 70,320,128 binary factor weights. Packed factors occupy 8.3828 MiB; four FP32 scale vectors add 0.1006 MiB. The NPZ archive occupies about 8.4853 MiB. Unpacking and re-exporting recovered validation error 0.55302, consistent with the checkpoint. FP32 ONNX size was 268.34 MiB; static INT8 AXModel size was 69.81 MiB.

On one held-out synthetic input, NPU vs student relative error was 0.03447 and cosine 0.999406. Student vs teacher error was 0.54829; NPU vs teacher error was 0.54937. Mean latency over 100 runs was 3.8544 ms (median 3.8520 ms). Thus NPU conversion error is small relative to the much larger model approximation error. The trained projection is functional as a static INT8 graph, at this historical stage; subsequent packed execution is documented in Sections 8.7–8.9.

### 6.4 Genuine coding activation extraction

A lightweight extractor loads only the original BF16 embedding, first-layer attention and two RMSNorms from shard 1 of Qwen2.5-Coder-14B-Instruct. It computes embedding lookup, input normalization, causal attention with RoPE, residual addition and post-attention normalization. The resulting 5120-dimensional vector is the input to the gate and up projections. Transformers 4.49.0 eager attention is used. A warning about sliding-window attention was retained; the checkpoint configuration disables sliding-window attention. Four short sequences (72 tokens total) matched the full original decoder layer's gate pre-hook bit-exactly. This validates the tested short contexts, not all sequence lengths. Smoke-test peak GPU allocation was 1618.4 MiB; full-layer equivalence test 2146.7 MiB.

### 6.5 Dataset construction and provenance

Python standard library and system C/C++ headers were sampled with equal token quotas. Exact SHA-256 file deduplication left 654 Python and 2740 header files; files were split before tokenization with seed 2029. Exact token-sequence hashes were also checked across splits. Maximum window length is 512, with at most four windows per source file; context resets at each window. FP32 activations are stored locally.

| Split | Tokens | Sequences | Files actually used | Storage MiB | Std dev |
|---|---:|---:|---:|---:|---:|
| Train | 32768 | 74 | 31 | 640 | 0.088345 |
| Validation | 4096 | 9 | 3 | 80 | 0.087116 |
| Test | 4096 | 9 | 3 | 80 | 0.088428 |

Total 40960 tokens, 800 MiB; peak GPU allocation 1741.9 MiB. Training absolute percentiles (50/95/99/99.9) are 0.04468/0.16699/0.30078/0.61719. The distribution is smaller in amplitude and heavier-tailed relative to its standard deviation than unit Gaussian inputs. The held-out splits have similar marginal statistics but only three files each; near-duplicate leakage and representativeness are not established. Source licensing must be reviewed before redistribution. Test activations were not used for checkpoint selection. Subsequent SwiGLU diagnostics examined a subset of this test corpus; it is now a development diagnostic set, not a pristine final MLP test.

### 6.6 Real-activation QAT

The existing synthetic checkpoint was recovered from the nested `student` dictionary; packed signs are decoded LSB-first. On the common 4096-token validation set, synthetic-best relative error is 0.383083, normalized MSE 0.146753, mean per-token cosine 0.927798 and P95 per-token relative error 0.419605. Synthetic-final error is 0.395226 and cosine 0.920681.

Fresh real QAT uses rank 3712, target 1 bpw, Joint-ITQ 10 iterations, STEBinary, AdamW LR 1e-4, zero weight decay, gradient clipping 1, batch 64, 5000 steps, shuffled passes (9.765625 equivalent epochs), FP32 and TF32 disabled. Loss is batch MSE normalized by teacher energy. Validation every 100 steps uses aggregate relative L2 error and mean per-token cosine. Best checkpoint selection minimizes validation error.

| Step | Relative error | Mean cosine |
|---:|---:|---:|
| 0 | 0.528320 | 0.898200 |
| 100 | 0.322283 | 0.951087 |
| 200 | 0.270810 | 0.964796 |
| 300 | 0.254601 | 0.968538 |
| 500 | 0.245119 | 0.970587 |
| 700 | 0.244271 | 0.970749 |
| 3500 (best) | 0.244257 | 0.971061 |
| 5000 | 0.244314 | 0.971038 |

Training loop time 140.428647 s, excluding initialization; peak reported allocation 2553 MiB. Best error is 53.77% lower than fresh initialization and 36.24% lower than synthetic-best on the same real validation set. Step 500 captures 99.70% of the observed improvement from initialization. The plateau motivates shorter training schedules and learning-rate decay experiments, not a claim of optimal convergence. The selected checkpoint is `training/checkpoints/gate_proj_14b_real_best.pt`; its completed deployment is documented in Section 8.9. The warm-start comparison is reported below.

Storage accounting: 8,790,016 packed factor bytes plus 105,472 bytes of FP32 scales = 8.483398 MiB (1.00544 effective bits per original dense weight, excluding metadata). FP16 scales would instead add 52,736 bytes, yielding 8.433105 MiB; FP16 conversion accuracy is not established. Rank and shapes are unchanged by QAT; the new tiled archive was verified at 8,929,616 bytes including FP32 scales and archive metadata.

### 6.7 Warm-start comparison and independent test

The synthetic-best checkpoint was restored from packed signs with exact forward equivalence at step zero. With fresh AdamW and 5,000 real-activation steps, validation error decreased from 0.383083 to a best 0.357285 (step 3700), final 0.357337; training took 145.21 s. This is not exact continuation: original continuous latent factors and optimizer state were unavailable. The strict STE mask (-1 < latent < 1) can suppress gradients when restored signs are exactly ±1. The comparison therefore does not establish that synthetic pretraining is intrinsically inferior.

The held-out test contains 4,096 activations from nine sequences and three source files. Checkpoint selection used validation, not test results. All software evaluations used the same dense teacher and FP32 reference arithmetic.

| Checkpoint | Relative L2 | Normalized MSE | Mean cosine | P95 token relative error |
|---|---:|---:|---:|---:|
| Synthetic best | 0.380700 | 0.144933 | 0.928795 | 0.417903 |
| Synthetic final | 0.393561 | 0.154890 | 0.921371 | 0.431229 |
| Direct real best (selected) | 0.247650 | 0.061331 | 0.970506 | 0.278804 |
| Direct real final | 0.247179 | 0.061097 | 0.970620 | 0.277118 |
| Continued real best | 0.355689 | 0.126515 | 0.933002 | 0.390757 |
| Continued real final | 0.355685 | 0.126512 | 0.933009 | 0.390977 |

Direct real best reduces test relative error by 34.95% and normalized MSE by 57.68% compared with synthetic best. Validation-to-test error increases by 0.339 percentage points. The final checkpoint is marginally better on test but is not substituted for the validation-selected checkpoint. Token observations are correlated; three held-out files are insufficient for broad generalization claims.

### 6.8 Real-QAT export and training-only calibration

The selected packed checkpoint was exported into `models/real_qat_v1/`. LSB-first unpack/repack validation passed for all 69 tiles. V has 15 tiles (last width 128), 2,375,680 bytes; U has 54 tiles of width 256, 6,414,336 bytes. The factor payload is 8,790,016 bytes (8.3828125 MiB). Host FP32 scale vectors are retained.

Calibration uses 1,024 randomly selected training rows (seed 2031), divided into 512 search and 512 verification rows. Coordinate search over four scalar quantization scales uses three sweeps, with signed clipping and the LUT weight gain 127 × 2/255. The simulator is not a bit-exact compiler emulator. No held-out test inputs were used to tune scales.

| Scale | Initial | Selected |
|---|---:|---:|
| V input | 0.000792 | 0.0010296 |
| V output | 0.041217 | 0.041217 |
| U input | 0.000928 | 0.000928 |
| U output | 0.177496 | 0.2307448 |

Simulated search error decreased from 3.7808% to 3.0472%; separate training verification error was 3.0800%, cosine 0.999533. Output zero points are 128. Graph calibration modified 15 V and 54 U input quantizers, MatMuls and output dequantizers each. Both graphs compiled successfully (approximately 107 and 266 KiB). U compiler output reports 116,268 bytes of static parameters, 3,141,632 bytes of OCM allocation and one fused subgraph. These compiler figures are not measured physical memory traffic.

### 6.9 Up-projection real-activation QAT (v0.6)

The layer-zero up projection has the same 13824 × 5120 geometry as the gate. Fresh training uses the existing real coding activation dataset, rank 3712, ten Joint-ITQ iterations, batch 64, AdamW learning rate 1e-4 and 1,000 steps. The shorter schedule follows the gate training plateau. Validation-selected step 900 is retained.

| Step | Validation relative L2 |
|---:|---:|
| 0 | 0.539463 |
| 100 | 0.344029 |
| 200 | 0.292684 |
| 300 | 0.277817 |
| 500 | 0.268628 |
| 900 (best) | 0.267996 |
| 1000 | 0.269371 |

Training loop time was 37.685 s, peak allocated GPU memory 2552.9 MiB. On 4096 test activations, the selected checkpoint achieved relative L2 0.27417949, normalized MSE 0.07517439, mean token cosine 0.963558, P95 token error 0.306696 and worst token error 0.380509. The final checkpoint achieved 0.274933 relative L2. Packed/latent sign consistency passed for both checkpoints.

The new checkpoint format preserves continuous named latent parameters, optimizer state, shuffled order, cursor, training RNG, CPU/CUDA RNG states, learning rate, batch size and validation history in addition to the packed student. Best and final files are approximately 814 MiB each; latent parameters occupy 268.35 MiB. The observed U and V latent values are strictly inside the STE active interval. Exact interrupted/resumed update equivalence remains untested.

The selected up checkpoint was exported to `models/up_qat_v1/up_proj_14b_packed.npz`. Training-only calibration used 512 search and 512 verification rows; initial scales were derived from the 99.99th absolute percentile divided by 127. Simulated verification error was 3.3643% with cosine 0.9994005; search error decreased from 4.0167% to 3.3463%. The 69-tile archive and two compiled AXModels were generated successfully. The factor graph geometry and packed payload match the gate, but the trained weights and scales differ. The standalone 4096-row physical up benchmark result is not available in the evidence used for this revision; the paired physical test in Section 8.10 provides a 256-row hardware result instead.

## 7. Dynamic packed binary execution

### 7.1 Lookup-table decoder

For byte $p$ and bit position $j$, define $L[p,j]=1-2((p\gg j)\mathbin{\&}1)$, for $p=0,\ldots,255$ and $j=0,\ldots,7$. A 256 × 8 lookup table therefore expands each packed byte into eight signs using Gather. An initial decoder with INT32 byte indices produced correct signs for all 256 possible byte values. Its FP32 output magnitude was approximately 0.9960785 due to quantization; dividing by that magnitude recovered exact signs in the tested cases.

    Decoded weights per call   Mean latency (ms)   Million weights/s
  -------------------------- ------------------- -------------------
                       1,024              0.5964               1.717
                      16,384              0.7918              20.692
                      65,536              1.4323              45.755
                     262,144              3.9513              66.343

These are decoder-only tests. Returning expanded FP32 weights to the host incurs a large output payload. The largest test transfers logical input/output tensors totaling 1,152 KiB, not a measured PCIe byte count.

### 7.2 Fused decoder and MatMul

Instead of returning decoded weights, the graph performs Gather, Reshape to \[512,512\], then MatMul with a \[1,512\] activation. The initial INT32 index version used 128 KiB for 262,144 binary weights. A UINT8 input followed by an internal Cast reduced that to 32 KiB. Both compiled to a single NPU subgraph. Dynamic behavior was checked using ten random matrices and activations, plus complementing all packed bytes and checking output sign inversion.

### 7.3 Direct quantized graph optimization

Inspection of the compiler's `quant/quant_axmodel.onnx` revealed the sequence:

``` text
packed UINT8 -> AxCast(S32) -> AxGather(FP32 LUT)
 -> AxQuantizeLinear(S8) -> AxReshape -> AxQuantizedMatMul
```

The weight scale is 0.007843137718737125, zero point 0; activation scale is 0.03171113133430481, zero point 0; output is U8 with scale 0.7228459715843201 and zero point 132. The LUT values ±1 were quantized offline to signed integers ±127 using rounding and clipping. The FP32 initializer was replaced with an INT8 initializer, the weight quantization node removed, its consumers rewired and intermediate tensor types updated. The existing MatMul quantization attributes were preserved. Pulsar2 accepted the modified intermediate through its `QuantAxModel` build mode, without modifying the compiler itself.

``` text
packed UINT8 -> AxCast(S32) -> AxGather(S8 LUT)
 -> AxReshape -> AxQuantizedMatMul -> AxDequantizeLinear
```

The activation quantization path is unchanged. The graph avoids FP32 weight expansion, but still expands signs to INT8 for arithmetic. It is not a bitwise XNOR/popcount kernel.

## 8. Hardware results

Each fused graph was tested on the physical accelerator through axengine with ten random validation cases, ten warmup calls and 100 timed calls. The timing includes host runtime overhead; it is not isolated NPU kernel time. Random inputs were retained across variants. The following reported metrics are from single benchmark sessions; repeated independent sessions and confidence intervals are pending.

  Metric                       INT32 indices   UINT8 packed   UINT8 + S8 LUT
  -------------------------- --------------- -------------- ----------------
  Mean latency (ms)                 1.206914       0.985028         0.949725
  Median latency (ms)               1.205299       0.984862         0.948757
  P95 latency (ms)                  1.225136       0.998966         0.961828
  Million weights/s                  217.202        266.128          276.021
  Mean relative error             0.01396056     0.01396056       0.01396056
  Worst relative error            0.01700628     0.01700628       0.01700628
  Mean cosine                     0.99990919     0.99990919       0.99990919
  Weight inversion error                   0              0                0
  Packed input bytes                  131072          32768            32768
  Approximate AXModel size            16 KiB         16 KiB          9.5 KiB

The optimized implementation reduces mean latency by 21.3% versus INT32 and 3.58% versus the FP32-LUT UINT8 variant. Identical reported metrics do not establish bitwise equality of all outputs. The 8:1 input compression ratio is relative to an equivalent INT8 matrix, excluding activations, metadata, runtime buffers and scale vectors.

### 8.1 Compiler resource estimates

  Metric                                  INT32       UINT8     S8 LUT
  --------------------------------- ----------- ----------- ----------
  DDR read bytes                         135520       37184      37184
  DDR write bytes                          2048        2048       2048
  OCM read bytes                        1859200     1891968     843392
  OCM write bytes                       1713248     1746016    1483872
  Sum of operator cycle estimates     125219.30   120452.65   79267.65

The S8 LUT eliminates 41,185 estimated weight-quantization cycles and reduces OCM reads by 55.4% versus the UINT8 FP32 LUT. The much smaller measured latency improvement indicates that summed compiler cycle estimates are not equivalent to wall-clock time. Host transfers, scheduling and fixed runtime costs are plausible contributors but have not been independently profiled. The compiler reports approximately 3 MiB OCM allocation; this is not a measurement of total physical OCM capacity.

### 8.2 Matrix scaling and output quantization

The direct QuantAxModel graph was resized while retaining the signed lookup table and input quantization parameters. For a square matrix of dimension $n$, the packed input contains $n^2/8$ bytes. The first 1024 × 1024 build retained the 512 × 512 output scale, 0.7228459715843201, with UINT8 output and zero point 132. Its increased error and nonzero inversion residual were consistent with output clipping. For independent zero-mean unit-variance activations and independent binary weights, the variance of a dot product grows proportionally to its inner dimension. We therefore tested the heuristic $s_n=s_{512}\sqrt{n/512}$, updating both the MatMul output scale and the dequantizer input scale while leaving the zero point unchanged. This is not calibration on real language-model activations.

  Metric                       512² S8 LUT   1024² original   1024² adjusted
  -------------------------- ------------- ---------------- ----------------
  Packed input bytes                32,768          131,072          131,072
  Mean latency (ms)               0.949725         1.582888         1.558269
  Median latency (ms)             0.948757         1.580175         1.544955
  P95 latency (ms)                0.961828         1.602976         1.586266
  Maximum latency (ms)            0.989888         1.616352         2.114534
  Million weights/s                276.021          662.445          672.911
  Mean relative error           0.01396056       0.02423417       0.01361477
  Worst relative error          0.01700628       0.04645226       0.01424889
  Mean cosine                   0.99990919       0.99968843       0.99991512
  Inversion relative error               0       0.01583426                0

The adjusted graph reduces mean relative error by 43.8% relative to the unadjusted 1024 graph and restores zero reported inversion error for the tested pair. Throughput is 2.44 times that of the 512 graph, with four times as many weights per call. The small timing difference between the two 1024 variants should not be attributed to the scale change without repeated trials. These are synthetic matrix tests, not language-model quality measurements. Inversion is a diagnostic rather than a proof of absence of clipping; UINT8 output with zero point 132 has asymmetric representable limits.

### 8.3 AxCast backend overflow and blocked layout workaround

The flattened 2048 × 2048 model with packed input shape `[1, 524288]` failed in Pulsar2 4.2 with `AxCast, integer 131071 does not fit 'uint16_t'`. The failing internal Cast tile had shape `(1, 131072)`. This identifies a backend indexing or descriptor limit in the observed compilation path, not a demonstrated universal hardware dimension limit.

Changing only the packed input layout to `[1, 16, 32768]`, retaining byte order and the final `[2048, 2048]` reshape, and doubling the original 512 output scale produced a successful build. The compiler reported one fused subgraph and an approximately 23 KiB AXModel. The packed payload remains 524,288 bytes (one bit per weight). The blocked layout avoids the observed compilation failure; subsequent physical hardware tests validate correctness and latency (Section 8.4).

  -------------------------------------------------------------------------------------
  Compiler resource estimate          512² S8 LUT     1024² original      2048² blocked
  ---------------------------- ------------------ ------------------ ------------------
  DDR reads (bytes)                        37,184            137,568          4,851,200

  DDR writes (bytes)                        2,048              4,096         16,785,408

  OCM reads (bytes)                       843,392          3,278,336         12,691,456

  OCM writes (bytes)                    1,483,872          5,931,104         11,053,440

  Parameter buffer (bytes)                  4,156              4,216              2,724
  -------------------------------------------------------------------------------------

The blocked 2048 graph additionally reports a 4,194,304-byte DDR swap allocation. Its DDR write estimate is 16 MiB plus 8 KiB, much larger than its packed input. This is evidence of substantial intermediate traffic in the compiler plan, consistent with spilling expanded intermediates beyond OCM; exact tensor lifetimes and physical traffic require profiling. These estimates are not PCIe transfer measurements. A small AXModel file is not evidence that all working memory remains packed. Subsequent experiments validate the blocked graph and explicit tiles; matched static and dynamic INT8 baselines remain outstanding. No 4096 result is available.

### 8.4 Blocked 2048 hardware validation and device residency

The blocked 2048 graph was executed on the Pi with ten random numerical tests, ten warmup calls and 100 timed calls. Mean relative error was 0.0139022, worst 0.0173937, mean cosine 0.9999102 and inversion residual zero. Mean latency was 4.687496 ms (P95 4.708342 ms), equivalent to 894.786 million weights/s.

The AXEngine runtime allocates persistent device input/output buffers but its normal `run` method copies every supplied input on each invocation. A standalone wrapper uses the existing private AXCL runtime bindings to upload packed weights once, upload only the activation on subsequent calls, execute the existing engine context, and download the output. It does not modify installed libraries or drivers. Buffer shape, dtype and capacity are checked; the session must remain alive and calls must be serialized. A normal session call can overwrite resident inputs. Replacement with complemented packed weights and comparison against standard execution produced identical outputs in the tested cases.

  Matched 2048² test                  Standard upload   Resident packed input
  --------------------------------- ----------------- -----------------------
  Mean latency (ms)                          4.705764                2.991317
  P95 (ms)                                   4.738529                3.009386
  Million weights/s                           891.312                1402.160
  Host-facing input payload (KiB)                 520                       8

One-time weight upload took 1.689 ms. Residency reduces latency by 36.43% in this test. Host-facing input plus output payload falls from 528 to 16 KiB per invocation; this is a byte-count calculation, not measured PCIe traffic. Internal expansion and DDR spilling may still occur.

A separate instrumented resident run measured the following host-observed timing components (100 calls after ten warmups):

  ----------------------------------------------------------------------------------------------------
  Dimension     Context/upload ms   Execute ms   Download ms   Other ms   Total ms   Million weights/s
  ----------- ------------------- ------------ ------------- ---------- ---------- -------------------
  512                    0.175785     0.325737      0.153451   0.009247   0.664221              394.66

  1024                   0.181260     0.660115      0.158336   0.008705   1.008416             1039.82

  2048                   0.193125     2.554752      0.170259   0.009530   2.927665             1432.64
  ----------------------------------------------------------------------------------------------------

Execute timing includes host API overhead and is not a hardware cycle counter. A 60-second sustained workload on the original blocked graph completed 19,937 calls at 332.268 calls/s, or 1.393633 billion weights/s (83,621,838,848 weight uses). The experimenter observed NPU activity during this run. No utilization trace, power measurement or temperature series was captured; the observation does not establish per-operator placement.

### 8.5 Explicit output-column tiling

Eight alternative packed input layouts for the 2048² graph produced identical compiler cycle estimates. Rectangular graphs instead changed the compiler plan. Each uses inner dimension 2048 and the same output scale heuristic. The measured resident timings below are from independent graphs, not a single combined graph.

  ------------------------------------------------------------------------------------------------------------
  Output width     Estimated cycles   Cycles/weight   Gather share   Total ms   Execute ms   Million weights/s
  -------------- ------------------ --------------- -------------- ---------- ------------ -------------------
  256                        153809        0.293367         53.57%   0.850843     0.446619              616.20

  512                        308074        0.293802         53.34%   1.080000     0.683748              970.90

  1024                      1339484        0.638716         62.70%   1.853087     1.435823             1131.71

  2048                      2680545        0.639092         62.73%   3.037061     2.609664             1381.04
  ------------------------------------------------------------------------------------------------------------

All four passed resident validation; mean relative errors ranged from 1.3405% to 1.4070%. Four independent 512-column execute calls extrapolate to 2.735 ms, slower than the original 2.610 ms. Compiler estimates alone therefore do not predict hardware latency.

A single graph was constructed from four renamed 2048 × 512 branches sharing one activation input, with independent packed inputs `[1,4,32768]` and concatenated outputs. The compiler lowered concatenation to assignment operations. Each tile must be packed from the corresponding output-column slice of the original matrix, not from consecutive segments of its flattened packed bytes.

  Compiler operator         Original cycles   Tiled cycles
  ----------------------- ----------------- --------------
  Gather                            1681624         657260
  Slice                              472609          53029
  Quantized MatMul                   428440         434640
  Cast                                82145          82820
  Total (all operators)             2680545        1232765

Estimated total cycles fall by 54.01%. The matched hardware test used the same binary matrix and activation vectors, ten numerical comparisons, ten warmups and 100 timed calls per graph.

  Metric                      Original    Four tiles
  ---------------------- ------------- -------------
  Packed bytes                  524288        524288
  Mean latency (ms)           2.984930      2.473691
  Execute (ms)                2.571803      2.051518
  P95 (ms)                    3.020435      2.749155
  Billion weights/s           1.405160      1.695565
  Mean relative error      0.013690894   0.013690894
  Worst relative error     0.014266692   0.014266692
  Mean cosine                0.9999137     0.9999137

Maximum absolute output difference between graphs was zero across the ten tested vectors. The measured speedup is 1.20667× (17.127% latency reduction), smaller than the 2.17× compiler cycle ratio. This is the highest measured throughput at this cutoff, not a sustained tiled benchmark or a native binary arithmetic rate. No tiled working-memory high-water mark was measured.

### 8.6 Preparation of trained 14B factor tiles

The best projection QAT checkpoint was exported to `models/gate_proj_14b_packed.npz`. The stored factors are signed int32 words containing LSB-first bits, with zero representing +1. The archive contains four FP32 scale vectors. For dynamic MatMul, unpack each row, validate repacking against the original bytes, transpose to `[in,out]`, slice output columns and repack each tile LSB-first.

  -------------------------------------------------------------------------------
  Factor       Stored shape   MatMul shape     Tiles (width 256)     Packed bytes
  ------------ -------------- -------------- ------------------- ----------------
  V            3712 × 5120    5120 × 3712                     15          2375680

  U            13824 × 3712   3712 × 13824                    54          6414336

  Total                                                       69          8790016
  -------------------------------------------------------------------------------

The final V tile has width 128. Binary payload is 8.3828125 MiB; four FP32 scales add 105472 bytes, yielding 8.483398 MiB before metadata. Original archive size is 8.485292 MiB; tiled archive size is 8.515945 MiB including metadata and a redundant precomputed rank scale. Packing validation passed; subsequent CPU reconstruction and physical execution are documented below. Width 256 was selected from a compiler sweep of widths 128, 256, 512 and 1024 for these factor dimensions; it is not a universal optimum.

### 8.7 Complete trained packed projection (v0.4)

The CPU tiled reconstruction passed (V error zero; full reconstruction relative error approximately 6.9e-11). Separate compiled V and U graphs concatenate 15 and 54 output-column tiles respectively. Their AXModel files are approximately 107 KiB and 266 KiB. The Pi runtime uploads all 69 packed buffers once and keeps the sessions alive. Host FP32 scaling is applied before V, between V and U, and after U. Each factor graph uses UINT8 packed inputs, signed INT8 LUT expansion and quantized MatMul. This is not a native binary dot-product instruction.

| Measurement | Initial packed | Calibrated packed |
|---|---:|---:|
| Relative error vs binary student | 10.8684% | 2.2815% |
| Cosine vs student | 0.994076 | 0.999767 |
| Relative error vs dense teacher | 55.6424% | 54.8448% |
| Mean latency (ms) | 30.991 | 30.948 |
| P95 latency (ms) | 32.192 | 32.200 |
| V execute call (ms) | 8.773 | 8.760 |
| U execute call (ms) | 21.180 | 21.182 |

Calibration uses V input/output scales 0.0045/0.35 and U input/output scales 0.0075/0.65, output zero point 128. These were chosen for the earlier synthetic-trained factors, not the new real-trained checkpoint. Factor isolation errors after calibration are 1.586% (V) and 1.640% (U). On 100 unseen Gaussian inputs (seed 2027), mean relative error is 2.2564%, P95 2.3258%, worst 2.4328%, mean cosine 0.999773 and mean latency 31.046 ms. Estimated V input saturation is 0.00352%; other measured saturation estimates are zero. This validates hardware fidelity to the binary student, not fidelity to the original dense model.

### 8.8 Physical memory and sustained performance

| Metric | Resident packed | Static INT8 |
|---|---:|---:|
| Baseline CMM (MiB) | 18 | 18 |
| Loaded CMM (MiB) | 29 | 88 |
| Incremental CMM (MiB) | 11 | 70 |
| Sustained executions | 973 | 7698 |
| Duration (s) | 30.030 | 30.003 |
| Executions/s | 32.401 | 256.573 |
| Mean sustained latency (ms) | 30.863 | 3.898 |
| Temperature at sustained snapshot | 48 C | 50 C |
| NPU utilization snapshot | 69% | 69% |

Incremental CMM falls 84.29% (6.36x smaller); sustained latency rises 7.92x. Packed throughput is 2.278 billion binary factor weight uses/s. CMM returned to baseline after packed session exit. These are sampled allocations, not transient peak memory or physical DDR bandwidth measurements. No energy comparison was performed. The static graph and packed graph represent the same earlier trained projection but use different quantization paths.

### 8.9 Physical real-QAT validation (v0.5)

The new graphs and tiled archive were transferred to the Raspberry Pi. `runtime/gate14b_real.py` differs from the earlier calibrated runtime only in two model paths. All packed inputs are uploaded once; subsequent calls upload activations and download outputs. The independent reference archive contains all 4,096 inputs and both FP32 student and dense teacher outputs (512 MiB of arrays). The test ran using AXCLRTExecutionProvider, with ten warmup calls, one CPU BLAS thread, and a separate 30-second sustained loop. The original reference error was reproduced to within 1e-4 absolute tolerance.

| Comparison | Aggregate relative L2 | Normalized MSE | Mean token cosine | P95 token relative error | Worst token relative error |
|---|---:|---:|---:|---:|---:|
| Student vs teacher | 0.247650337 | 0.061330690 | 0.970506 | 0.278804 | 0.352610 |
| NPU vs teacher | 0.249714485 | 0.062357324 | 0.970010 | 0.280775 | 0.353949 |
| NPU vs student | 0.029632480 | 0.000878084 | 0.999557 | 0.040340 | 0.063820 |

All predefined checks passed: reference consistency, aggregate NPU/student error below 3%, and mean cosine above 0.999. The 3% threshold is aggregate, not a per-token bound: mean token error is 3.0215%, P95 4.0340%, worst 6.3820%, and minimum cosine 0.998321. The hardware increases teacher-relative error by 0.2064 percentage points, not by the sum of the two relative errors. Compared with synthetic-best software, deployed teacher-relative error is 34.4% lower.

| Timing / memory | Result |
|---|---:|
| Model load | 0.413849 s |
| First inference | 31.176711 ms |
| Min / median / mean | 28.427 / 30.922 / 30.798 ms |
| P95 / max | 31.547 / 32.041 ms |
| Mean V / U execute calls | 8.693 / 21.005 ms |
| Full evaluation wall time | 127.655 s |
| Sustained executions / duration | 977 / 30.011688 s |
| Sustained projections/s | 32.553983 |
| Sustained mean latency | 30.718207 ms |
| Effective factor weight uses/s | 2.289200281 billion |
| CMM baseline / loaded / evaluated / sustained | 18 / 29 / 29 / 29 MiB |
| Device system memory baseline / loaded | 156 / 171 MiB |
| Temperature baseline / final snapshot | 43 / 50 °C |
| NPU utilization after evaluation / sustained | 93% / 95% |

The incremental CMM is 11 MiB, matching the earlier packed run. Relative to the earlier static INT8 checkpoint's 70 MiB increment, this is 84.29% lower. This cross-checkpoint comparison is a storage comparison, not a controlled same-checkpoint latency or accuracy comparison; Section 8.8 provides the earlier paired experiment. The effective weight-use rate counts factor elements per completed projection, not native binary operations or measured bandwidth. Execute calls are host-observed. Utilization and temperature are snapshots, not averages or maxima. Post-exit cleanup for this particular run was requested but not supplied at the cutoff. No power or transient peak CMM measurements were made.

### 8.10 Simultaneous gate/up residency and SwiGLU hardware evaluation (v0.6)

Both real-trained projections were loaded simultaneously on the Pi, using four NPU sessions and 138 resident packed buffers. Each projection has 15 V and 54 U buffers; total binary payload is 16.765625 MiB, excluding scales. The host computes the SiLU and elementwise product from the two NPU projection outputs. This is not yet a complete MLP or a single fused NPU SwiGLU graph.

| Measurement | Result |
|---|---:|
| CMM baseline / gate / gate + up / after evaluation (MiB) | 18 / 29 / 40 / 40 |
| Incremental CMM for two projections (MiB) | 22 |
| Device system memory baseline / both loaded (MiB) | 157 / 172 |
| Combined load time (s) | 1.015209 |
| Evaluation rows | 256 |
| Min / median / mean latency (ms) | 59.920 / 62.133 / 62.069 |
| P95 / max latency (ms) | 63.572 / 63.852 |
| Temperature baseline / final snapshot | 44 / 45 °C |
| NPU utilization final snapshot | 77% |

The second projection adds the same reported 11 MiB CMM as the first. This establishes additive sampled allocation for two compatible projections only; it does not prove linear scaling to 48 layers or bound transient peaks. Combined latency corresponds to about 16.11 paired operations/s, not generated tokens/s.

| Comparison | Aggregate relative L2 | Mean cosine (where reported) |
|---|---:|---:|
| Gate NPU vs student | 0.0292522 | — |
| Up NPU vs student | 0.0329228 | — |
| SwiGLU student vs teacher | 0.2620475 | — |
| SwiGLU NPU vs student | 0.1880376 | 0.9957411 |
| SwiGLU NPU vs teacher | 0.3672104 | 0.9775163 |

The up projection exceeds the earlier 3% aggregate hardware-error target on this subset. More importantly, individually small projection errors do not guarantee accurate SwiGLU output. The nonlinear product can amplify errors in high-magnitude activations. A diagnostic script was generated to isolate gate-only and up-only quantization contributions; its detailed raw output is not included in the evidence for this revision. Joint calibration below directly tests the outlier-clipping hypothesis.

### 8.11 Operation-aware joint SwiGLU calibration (GPU simulation)

For frozen binary students G and A, define the reference H = SiLU(G(x)) ⊙ A(x). Instead of minimizing each projection's error independently, coordinate search minimizes aggregate relative L2 between simulated quantized H and the FP32 binary-student H. The eight scalar scales are searched with the existing signed round/clip simulator (range −128 to 127, LUT gain 127 × 2/255). Seed 2032 selects 1024 search and 1024 separate verification rows from the training tensor. The multiplier grid is 0.5, 0.7, 0.85, 1, 1.15, 1.3, 1.5, 1.75, 2, 2.5, 3, 4; at most five sweeps, stopping when improvement is below 1e-5. Three sweeps were executed. Search error decreased from 0.247008 to 0.028464; search time 2.889 s, peak GPU allocation 1557.37 MiB.

| Scale | Gate before | Gate after | Up before | Up after |
|---|---:|---:|---:|---:|
| V input | 0.0010296 | 0.00118404 | 0.000943133839 | 0.001084603915 |
| V output | 0.041217 | 0.041217 | 0.039673606242 | 0.039673606242 |
| U input | 0.000928 | 0.000928 | 0.000908461260 | 0.000908461260 |
| U output | 0.2307448 | 0.4038034 | 0.222500931747 | 0.333751397621 |

| Verification metric | Before | After |
|---|---:|---:|
| Aggregate relative L2 | 0.24295977 | 0.03118684 |
| Mean token relative error | 0.10195654 | 0.03099268 |
| Median token relative error | 0.03182217 | 0.02965722 |
| P95 token relative error | 0.39137277 | 0.04689239 |
| Worst token relative error | 0.67895061 | 0.16031934 |
| Mean cosine | 0.99389899 | 0.99962080 |
| Output/reference L2 norm ratio | 0.87093860 | 0.98278052 |
| Gate projection relative L2 | 0.03060419 | 0.04086741 |
| Up projection relative L2 | 0.03366551 | 0.04185341 |

Aggregate simulated SwiGLU error decreases by 87.16% (7.79× lower). All proposed simulation targets pass: aggregate error below 5%, P95 below 10%, mean cosine above 0.999. The worst token still exceeds 16% error. Individual projection errors increase, illustrating the trade-off between local accuracy and downstream operation fidelity.

| Simulated saturation (parts per million) | Gate before | Gate after | Up before | Up after |
|---|---:|---:|---:|---:|
| V input | 16.785 | 2.861 | 47.684 | 11.826 |
| V output | 109.969 | 108.127 | 92.342 | 91.816 |
| U input | 62.351 | 63.140 | 25.519 | 25.782 |
| U output | 33.767 | 0.141 | 31.507 | 0.706 |

Widening U output scales by 75% (gate) and 50% (up) substantially reduces clipping, consistent with rare high-energy activations dominating product error. These are simulator saturation counts, not hardware counters. The simulator is not bit-exact and verification rows are drawn from the training corpus. The 18.80% physical error in Section 8.10 and 3.12% optimized simulated error use different samples and execution paths; they must not be presented as a measured hardware improvement.

### 8.12 Joint calibration deployment and physical acceptance (v0.7)

Four QuantAxModel graphs were compiled and transferred to the Pi. The original packed weights and tile layout were retained; only factor quantization scales and runtime model paths changed. The V and U graphs are approximately 107 KiB and 266 KiB per branch. The matched physical regression uses the same 256 evenly spaced rows from the previously examined 4096-row reference set. The host still performs scaling, SiLU and elementwise multiplication.

| Physical metric | Independent calibration | Joint calibration |
|---|---:|---:|
| Gate NPU/student relative L2 | 0.0292522 | 0.0410546 |
| Up NPU/student relative L2 | 0.0329228 | 0.0426333 |
| SwiGLU NPU/student relative L2 | 0.1880376 | 0.0280006 |
| SwiGLU NPU/teacher relative L2 | 0.3672104 | 0.2716593 |
| SwiGLU NPU/student mean cosine | 0.9957411 | 0.9996160 |
| P95 token relative error | 0.316645 | 0.0461897 |
| Worst token relative error | 0.477303 | 0.0594517 |
| Top ten rows' share of squared error | 50.30% | 9.24% |
| Mean paired latency, matched diagnostic (ms) | 62.0033 | 62.0174 |
| Incremental CMM (MiB) | 22 | 22 |
| Packed binary payload (MiB) | 16.765625 | 16.765625 |

Aggregate error falls by 85.11%; mean latency increases by 0.023% in the matched diagnostic (the earlier separate run measured 62.069 ms). All four predeclared numerical/latency checks pass: aggregate error <5%, P95 <10%, cosine >0.999, latency no more than 5% above the original 62.069 ms baseline. Sampled CMM remains unchanged. This demonstrates operation-aware calibration on hardware, not independent generalization or dense-teacher equivalence. The simulator and hardware are not assumed bit-exact. The increase in isolated projection errors is an intentional trade-off for better functional output fidelity.

### 8.13 Standalone up-projection hardware validation

The individually calibrated up projection was also evaluated on all 4096 reference rows before joint calibration. Aggregate NPU/student relative L2 was 0.0335105, mean cosine 0.9994016; student/teacher error 0.2741795 and NPU/teacher error 0.2764788. Mean latency 30.7976 ms, P95 31.5314 ms; 973 operations in 30.0147 s (32.4175/s). Incremental CMM 11 MiB, 69 resident buffers and 8.3828125 MiB packed binary factors. The standalone 3% error criterion failed, while reference consistency and cosine checks passed. This result is distinct from the jointly calibrated 256-row regression.

### 8.14 Direct FP32 output from quantized operators (v0.9)

An SDK dynamic S8 MatMul control with output width 1000 compiled but failed execution (0x8030070C); width 1024 executed successfully with both FP32 and U8 output variants. This implicates shape/alignment constraints but does not establish their exact cause. The packed S8 LUT graph was modified through QuantAxModel: set AxQuantizedMatMul output_dtype FP32, output_scales [1.0], output_zeropoints [0], remove the following AxDequantizeLinear and rewire the output. Input quantization and signed LUT values remain unchanged. FP32 output means scaled integer accumulation returned in floating point, not FP32 multiplication.

| Matched 512 × 512 test (100 cases) | U8 output | Direct FP32 |
|---|---:|---:|
| Mean relative error | 0.01394376 | 0.01010874 |
| P95 relative error | 0.01547455 | 0.01097767 |
| Worst relative error | 0.02666278 | 0.01636678 |
| Mean cosine | 0.99990946 | 0.99995640 |
| Mean latency (ms) | 0.959121 | 0.959624 |

FP32 output agrees with the scaled CPU integer accumulator reference to mean relative error 6.59e-8 (worst 7.06e-8). Error against the unquantized signs falls 27.5%, with negligible observed latency change. Input quantization and LUT gain 127 × 2/255 remain.

### 8.15 Full-size direct FP32 SwiGLU

All 138 tile MatMuls across the four factor graphs were converted to direct FP32 output, retaining joint-calibrated input scales and packed weights. V/U AXModels are approximately 102/243 KiB per branch. The matched 256-row regression gives:

| Metric | Joint U8 | Direct FP32 |
|---|---:|---:|
| Gate NPU/student error | 0.0410546 | 0.0167236 |
| Up NPU/student error | 0.0426333 | 0.0179653 |
| SwiGLU NPU/student error | 0.0280006 | 0.0191719 |
| SwiGLU NPU/teacher error | 0.2716593 | 0.2717062 |
| SwiGLU NPU/student cosine | 0.9996160 | 0.9999439 |
| P95 token error | 0.0461897 | 0.0243335 |
| Worst token error | 0.0594517 | 0.0284022 |
| Mean latency (ms) | 62.0174 | 61.3228 |
| Incremental CMM (MiB) | 22 | 22 |

Hardware/student error falls 31.53%; teacher error does not improve. Gate/up RMS ratios are approximately 0.992, consistent with two successive LUT gains, but a gain correction has not been validated. All four regression acceptance checks pass. The copied benchmark initially overwrote the joint results JSON; the FP32 JSON was subsequently copied to its own filename and the script corrected. The original joint log remains available; the overwritten JSON must not be treated as independent baseline evidence.

## 9. Practical use and scaling limits

The technique is applicable when a supported accelerator accepts dynamic weights, integer Gather and quantized MatMul, and when weight storage or transfer dominates the workload. Potential uses include offline coding assistants, portable AI systems, embedded robotics and compressed neural-network storage. These are prospective applications, not validated product deployments.

For the studied gate projection, the measured resident implementation trades memory for latency. Extrapolating the measured incremental CMM to 48 identical gates gives 528 MiB packed versus 3360 MiB static; extrapolating latency gives 1.48 s versus 0.187 s per token for gates alone. These are illustrative arithmetic projections, not full-model measurements. Other projections, attention, embeddings, output head, KV caches and runtime buffers are excluded. At BF16, the untied 14B embedding and output matrices alone occupy about 2.90 GiB. A practical coding model requires a mixed-precision allocation and a substantially faster packed execution path; the subsequent paged S4 throughput is measured in Section 9.15; full residency remains unestablished.

### 9.1 Integrated MLP design and decision gates

Layer zero uses SwiGLU: `down_proj(silu(gate_proj(x)) * up_proj(x))`. Gate and up weights are 13824 × 5120; down weights are 5120 × 13824. At rank 3712 each would have 8.383 MiB of packed factors, giving 25.148 MiB for all three before scales and graph overhead. Assuming identical incremental CMM and latency (unverified, especially for the transposed down geometry), a block would require about 33 MiB and 92.4 ms for projections alone. Across 48 layers that implies roughly 1,584 MiB and 4.44 s/token for MLP projections only. Attention, KV cache, output head, embeddings, host operations and runtime overhead are excluded. This is a feasibility warning, not a throughput prediction.

Gate/up training, simultaneous residency and joint calibration hardware regression are complete. At the measured 62.017 ms paired latency plus an assumed 30.8 ms down projection, a complete MLP would take approximately 92.8 ms and 33 MiB incremental CMM. Across 48 layers this is about 4.46 s and 1584 MiB, or at most about 0.224 tokens/s for serial MLP execution alone under those assumptions. Down geometry, attention and all other costs remain unmeasured; these are not full-model predictions.

### 9.2 Hardware-aware down-projection activation dataset (completed)

On OMEN, `training/swiglu_simulator.py` extracts reusable definitions from `export/calibrate_swiglu_joint.py` without running the search again. `training/prepare_down_activations.py` loads original layer-zero gate, up and down weights in FP32, freezes the trained packed upstream factors, and uses the joint scales from Section 8.11. TF32 is disabled. Batches of 128 produce aligned FP32 tensors: teacher_hidden and student_hidden (N × 13824), and teacher_output (N × 5120). The student hidden tensor is generated with the existing signed round/clip simulator and LUT gain, not directly on the NPU. No test split was generated.

| Metric | Training | Validation |
|---|---:|---:|
| Rows | 32768 | 4096 |
| Simulated SwiGLU / teacher relative L2 | 0.21947115 | 0.25666770 |
| Simulated SwiGLU / binary reference relative L2 | 0.02978673 | 0.03010866 |
| MLP error with original down projection | 0.19084595 | 0.22500724 |
| MLP mean cosine with original down projection | 0.99468863 | 0.99337916 |
| Preparation seconds | 6.28488 | 0.76785 |
| Archive MiB | 4096.00156 | 512.00169 |

Peak allocated GPU memory was 1745.23 MiB. Total tensor payload is 4.5 GiB. The dense down projection maps the upstream error to a smaller relative error in its output space (12.34% relative decrease on validation); the two metrics have different reference norms and dimensions. This is not evidence that the compressed down projection has learned compensation. The original down baseline is 22.501% validation error.

### 9.3 Controlled compensating QAT experiment (completed)

Let h_T = SiLU(G_T(x)) ⊙ A_T(x), h_S = SiLU(Ĝ_S(x)) ⊙ Â_S(x), and y_T = D_T(h_T), where hats denote simulated NPU execution with frozen joint scales. Train D_S using normalized MSE, ||D_S(h) − y_T||² / max(||y_T||², epsilon adjusted for batch mean). Conventional QAT uses h_T; compensating QAT uses h_S. Both are selected using the same deployment-style validation inputs h_S and targets y_T; teacher-input validation is also recorded. This isolates the training input as the intended experimental difference.

| Configuration | Both candidates |
|---|---|
| Weight shape | 5120 × 13824 |
| Effective bit target / expected rank | 1.0 / 3712 |
| Initialization | Joint-ITQ, 10 iterations, seed 42 |
| Training | 1000 steps, batch 64, AdamW LR 1e-4, weight decay 0 |
| Gradient clipping | norm 1.0 |
| Validation interval | 100 steps |
| Shuffle seed | 12345 |
| Checkpoints | Packed state, latent parameters, optimizer, RNG and cursor |

The generator `training/build_down_training.py` adapts the verified up training script to aligned precomputed targets. The original targets were at least 10% relative improvement over conventional QAT, aggregate error below 30%, and cosine above 0.98. Results below supersede the proposed decision gates. Down projection's own NPU quantization was not included in QAT.

### 9.4 Down-projection training results and dense control (v0.8)

All candidates are evaluated on the same deployment-style validation inputs and dense teacher targets. The rank sweep retains the 1000-step training budget; it is not an exhaustive optimization study.

| Candidate | Rank | Relative L2 | Mean cosine |
|---|---:|---:|---:|
| Original dense down | — | 0.225007 | 0.993379 |
| Conventional binary, 1 bit | 3712 | 0.435399 | 0.927454 |
| Compensating binary, 1 bit | 3712 | 0.399594 | 0.929517 |
| Compensating binary, 1.15 bit | 4272 | 0.382376 | 0.935876 |
| Compensating binary, 1.25 bit | 4648 | 0.371979 | 0.939633 |
| Compensating binary, 1.35 bit | 5016 | 0.363419 | 0.942621 |
| Dense compensated FP32 | — | 0.129275 | 0.994734 |

Compensating binary training improves over conventional by 8.22%, but misses the 10% improvement and absolute fidelity targets. Increasing rank helps without reaching the original dense baseline. The dense control starts from the original down weights and uses the same student inputs and teacher outputs, AdamW and 1000-step budget. Training takes 32.26 s with peak allocated GPU memory approximately 6444 MiB. Its 42.55% relative error reduction over original dense down supports the usefulness of compensation independently of binary factorization. It does not establish generalization beyond layer zero or the existing corpus.

### 9.5 Weight-only quantization and physical INT8 baseline

Symmetric per-row or input-channel-group weight quantization uses FP16-rounded scales, signed integer range ±(2^(b−1)−1), and FP32 dequantized matrix multiplication. These are software weight-only simulations, not NPU activation quantization measurements.

| Compensated down format | Weight payload MiB | Teacher relative L2 | Mean cosine |
|---|---:|---:|---:|
| FP32 | 270 | 0.129275 | 0.994734 |
| INT8 row | 67.510 | 0.129440 | 0.994714 |
| INT4 row | 33.760 | 0.173170 | 0.988027 |
| INT4 group 128 | 34.805 | 0.147327 | 0.992176 |
| INT4 group 64 | 35.859 | 0.144192 | 0.992636 |
| INT4 group 32 | 37.969 | 0.141242 | 0.993062 |

Group 128 is selected as a storage/fidelity compromise. Standalone S4 compiler support remains unverified. A static FP32 MatMul ONNX export compiled using standard Pulsar2 MinMax calibration (128 training rows) produces a 70.341 MiB AXModel. The compiler quantized graph uses per-row S8 weights and asymmetric U8 input/output: input scale 0.0919026211, zero point 140; output scale 0.0401504375, zero point 116. Across all 4096 validation rows, physical NPU/student error is 0.186248, NPU/teacher error 0.223741, teacher cosine 0.976371, mean latency 3.919 ms and incremental CMM 70 MiB. Weight-only accuracy does not predict physical activation-quantized accuracy.

### 9.6 Activation outliers and residual quantization

Training-only calibration reveals highly skewed SwiGLU activations: median absolute value 0.006326, 99.9th percentile 0.417612 and maximum 15.57603 in the sampled set. Baseline quantization maps 93.96% of values to zero. Static scale search, SmoothQuant and grouped channel experiments were simulated, not compiled. Their respective verification student errors were 0.155546, 0.138757 and 0.162173 (the static search used a different seed; these are not strictly matched comparisons).

Residual quantization reuses the same physical INT8 AXModel for two passes. For residual r, define a per-row scale a = H × max(max(r,0)/((255−ZI)SI), max(−r,0)/(ZI SI), 1e−8). Quantize r/a using the existing U8 scale and zero point, execute the model on the dequantized input, multiply its output by a, accumulate, and subtract the reconstructed component from r. The chosen headrooms H=(2,16) were selected on training-only search rows; the second pass captures smaller residual values. The first implementation had an incorrect residual diagnostic; v2 corrects it to ||r||/||x|| and searches independent headrooms.

| Residual simulation, training verification | Student error | Teacher error |
|---|---:|---:|
| Single static pass | 0.178321 | 0.189021 |
| Two passes, H=(2,16) | 0.071643 | 0.097458 |
| Three passes, H=(2,16,12) | 0.069713 | 0.096084 |

Two passes were selected for the modest incremental benefit of a third. Physical validation on 4096 rows gives student error 7.187%, teacher error 14.716%, teacher cosine 0.989881, mean latency 8.047 ms and unchanged 70 MiB incremental CMM. Worst teacher-relative token error increases to 45.40% from 41.32% for the static pass. Intermediate aggregate targets (student <8%, teacher <15%) pass, but strict student <3% and teacher cosine >0.99 fail. The simulation verification subset is drawn from training data and is distinct from the physical validation set.

### 9.7 Complete hybrid MLP: physical validation

`runtime/hybrid_mlp_v1.py` combines four resident packed factor graphs (gate V/U and up V/U), host SwiGLU and one static INT8 down AXModel invoked twice with residual scaling. The five sessions coexist. No driver modifications are needed. The reference uses the simulated upstream hidden tensor and compensated FP32 down weights. All 4096 validation rows are evaluated; timing includes host orchestration.

| Metric | Physical result |
|---|---:|
| Hidden vs simulator relative L2 | 0.001528 |
| Hidden vs simulator mean cosine | 0.99999868 |
| FP32 student vs teacher relative L2 | 0.129275 |
| NPU vs student relative L2 | 0.071875 |
| NPU vs student mean cosine | 0.995171 |
| NPU vs teacher relative L2 | 0.147158 |
| NPU vs teacher mean cosine | 0.989881 |
| Worst teacher-relative token error | 45.40% |
| Mean / median / p95 latency (ms) | 70.153 / 70.131 / 71.478 |
| Gate / up / host SwiGLU / down (ms) | 30.900 / 30.883 / 0.225 / 8.145 |
| Sustained throughput (30 s) | 14.195 MLP/s |
| CMM baseline / loaded / sustained (MiB) | 18 / 111 / 111 |
| Incremental CMM | 93 MiB |
| Resident packed buffers / payload | 138 / 16.766 MiB |
| Load time | 1.602 s |
| Sustained temperature / NPU utilization snapshot | 51 °C / 90% |

Six of seven acceptance checks pass; teacher cosine >0.99 fails. This is a layer-zero MLP, not a complete transformer block. Gate/up account for approximately 88.1% of measured latency. The earlier all-binary MLP estimates in Section 9.1 are historical hypothetical alternatives, superseded for the selected hybrid design by the measured results here.

### 9.8 Full-model feasibility budget

Assuming identical costs across 48 layers, MLPs alone require 4464 MiB CMM and 3.367 s/token. Illustrative additional allocations are 1440 MiB S4 attention weights, 742.5 MiB S8 output head, 384 MiB BF16 KV cache at 2048 tokens and 18 MiB baseline. Total 7048.5 MiB exceeds the 7040 MiB device allocation before metadata, scratch and other runtime costs. Host embeddings are assumed. A hypothetical 36 MiB down allocation instead of 70 MiB saves 1632 MiB and reduces the estimate to 5416.5 MiB. Neither S4 down residency nor complete model fit is measured. The serial MLP latency alone is incompatible with a 10 token/s target; attention and head add further costs.

### 9.9 Native S4 investigation and compiler scalability

The standalone `convert_to_4w8f_cli` experiment produces an ONNX file with identical graph serialization and weight SHA256 to the FP32 source; IR version changes from 8 to 10, but weights remain FLOAT and no quantization annotations are present. This is not evidence of standalone INT4 support. The supported `llm_build --weight_type s4` route is therefore tested using a one-layer Qwen2 checkpoint with original embeddings, head, attention, gate and up, and the compensated dense down weights rounded to BF16. The original 48-layer checkpoint is unchanged.

The experimental checkpoint contains 15 tensors, 1,832,409,088 parameters and 3495.043 MiB payload. Down weight BF16 relative rounding error is 0.00165684. The compiler reports correct one-layer Qwen2 geometry, quant=False, quant_bits=4 and quant_group_size=128. These configuration defaults do not prove the actual emitted weight format or group size. The theoretical S4 payload for seven transformer matrices is 131.25 MiB, excluding scales and overhead. A monolithic layer does not establish standalone down-projection reuse.

The OMEN filesystem was cleaned before compilation: available storage increased from approximately 41 GiB (93% used) to 76.54 GiB (86% used). No particular deletion is asserted without a cleanup transcript. The build runs inside the existing GPU-enabled Pulsar2 4.2 container with 16 logical CPUs, 30.93 GiB RAM limit, 127-token KV length, 128-token prefill, parallel=1 and FLOAT_MATMUL_USE_CONV_EU=1. Model preparation succeeds; no compiled output is present at the observed cutoff.

| Compiler diagnostic | Observation |
|---|---|
| Container CPU | 100.10% (approximately one logical CPU) |
| Main Python process | 99.9% CPU, 3 threads |
| Inductor workers | 16, idle in process snapshot |
| CPU affinity | 0–15 |
| Container RAM | 6.231 GiB |
| Host available RAM | 26 GiB |
| Active swapping / I/O wait | Zero in subsequent vmstat intervals |
| py-spy sample count / GIL | 300 / 95% |

The sampled stack runs through `dump_layers → compile_graphs → graph_sched → graph_tiling.run → backend.build → OprImpl.build → MetaCmd.rename_tensor → ConvCmd.rename_tensor → Tensor.rename/copy`. Inclusive sample percentages include Tensor.rename 22%, Tensor.copy 22%, Tensor.__init__ 18%, ConvCmd._build 17%, BaseCmd.rename_tensor 15%, ConvCmd.rename_tensor 12%; DType.__init__ 12%. Inclusive percentages overlap and are not additive. Waiting reader and refresh threads do not represent useful CPU computation. This short profile supports a serial Python graph-tiling and command-generation bottleneck at the sampled stage, not a proof of an infinite loop or of whole-build scalability. GPU availability does not accelerate Python object manipulation. Increasing BLAS threads is unlikely to address this stage; layer-level parallelism and the convolution execution flag require controlled comparisons. No protected compiler source was modified or bypassed. Compilation completion, elapsed total, emitted S4 format and hardware performance remain unknown.

### 9.10 S4 compilation completion and four-layer residency (v0.9)

The one-layer build completed its transformer AXModel in 508 s; the subsequent head build was intentionally interrupted. Removing FLOAT_MATMUL_USE_CONV_EU reduced layer compilation to 473 s. Both variants used 158 MiB incremental CMM, with decode means 11.553 and 11.574 ms and prefill means 41.884 and 41.905 ms. Twenty trials per shape group yielded identical outputs across builds (120 tensors). This is a matched compiler comparison, not validation against the original BF16 model. The flag-unset configuration is adopted.

A four-layer checkpoint (modified layer zero, original layers 1–3) compiled four layers in 531 s with parallel=4, versus 1892 s extrapolated serial time (3.56× estimated speedup). Head compilation was again interrupted. Four resident layers chained on synthetic inputs with empty caches yielded finite outputs, mean 46.995 ms, P95 47.267 ms, and CMM 637 MiB including the 18 MiB baseline. Individual layer decode means range 11.532–11.728 ms. The tested cache length is 127, not 2048. A linear fit of observed allocations gives approximately 22.5 + 153.5 L MiB, or 7390.5 MiB at 48 layers before head and additional context. This exceeds 7040 MiB. The corresponding transformer-only latency extrapolation is about 0.564 s/token; neither full residency nor full-model throughput is demonstrated. The modified layer zero uses compensated down with original gate/up and is not an appropriate unmodified coding-quality baseline.

### 9.11 Direct FP32 dense down and residual reconstruction

The compiler-emitted INT8 fully connected weights and per-output-channel scales are retained. AxQuantizedFullyConnected is changed to FP32 output with scale 1 and zero point 0, removing the output dequantizer. Input scale SI=0.09190262109041214 and zero point ZI=140 remain. For residual r, choose a positive scale c=max(max(r,0)/((255-ZI)SI), max(-r,0)/(ZI SI), 1e-8), where maxima are over the vector. Define Q(t)=SI(clip(round(t/SI)+ZI,0,255)-ZI). Each pass computes q=Q(r/c), adds c times the NPU output for q, and updates r←r-cq. Two passes use unit headroom, unlike the earlier U8 residual method (2,16). This reduces activation quantization error without changing stored weights.

| Physical method (4096 validation rows) | Student error | Teacher error | Mean ms |
|---|---:|---:|---:|
| Original U8 | 18.6248% | 22.3741% | 3.9441 |
| Fixed FP32 | 18.0870% | 21.9714% | 3.9138 |
| Dynamic FP32 | 9.6843% | 16.0002% | 3.9450 |
| Previous U8 residual | 7.1869% | 14.7162% | 8.047 |
| Two-pass FP32 residual | 0.6655% | 12.9438% | 8.0601 |

Residual FP32 student cosine is 0.99997946, P95 token error 0.7846%, worst 0.9338%, teacher cosine 0.99471344 and P95 latency 8.1857 ms. Dynamic single-pass misses its proposed 3% student error target; two-pass meets the proposed 1.5% student, 14% teacher and 9 ms targets. Both dense sessions loaded together use 159 MiB CMM including baseline; this is not a single-session allocation.

### 9.12 Integrated hybrid MLP v2 physical validation

The existing hybrid runtime replaces gate/up with direct FP32 factor graphs and down with two-pass FP32 residual inference. Host scaling and SwiGLU remain. The first launch failed due to the obsolete headroom constructor argument; replacing it with passes=2 resolved the mismatch. CMM returned to 18 MiB after the failed process. No model recompilation was required. The same 4096 validation inputs and original simulated-upstream compensated reference are retained for comparison. Thus NPU/student error includes changes in upstream activation semantics, not just down quantization.

| Metric | v1 | v2 |
|---|---:|---:|
| NPU/student relative L2 | 0.071875 | 0.016323945 |
| NPU/teacher relative L2 | 0.147158 | 0.128722176 |
| Student cosine | 0.995171 | 0.999874206 |
| Teacher cosine | 0.989881 | 0.994815422 |
| Mean latency (ms) | 70.153 | 68.860029 |
| P95 latency (ms) | 71.478 | 70.890702 |
| Sustained MLP/s | 14.195 | 14.560288 |
| Incremental CMM (MiB) | 93 | 93 |

V2 load time 1.579073 s; validation wall time 282.422936 s; sustained 437 calls in 30.013142 s. Mean gate/up/host SwiGLU/down times are 30.240362/30.226383/0.225250/8.168034 ms. CMM baseline/loaded/evaluated/sustained is 18/111/111/111 MiB. Device temperature 42 °C baseline, 49 °C sustained snapshot; NPU utilization 90% sustained snapshot. Packed payload 16.765625 MiB across 138 buffers. Physical SwiGLU vs old simulated hidden error is 2.392657%, cosine 0.99964838. MLP student P95/worst token errors are 2.0289%/9.3859%; teacher P95/worst are 20.8058%/38.2643%. All seven recorded acceptance checks pass (4096 rows, reference reproduced, teacher error <15%, cosine >0.99, mean <75 ms, P95 <80 ms, sustained 30 s). The stricter proposed v2 targets of student error <3%, teacher error <14% and mean ≤71 ms also pass. Teacher error is slightly below the old software reference (12.9275%); this does not establish a general quality advantage. No fresh independent corpus or full-model generation had been tested at this historical v2 benchmark cutoff; subsequent separate S4 and GPU tests follow.

### 9.13 Revised feasibility and next experiment

At v2 measured latency, 48 identical serial MLPs extrapolate to 3.3053 s/token (0.30255 tokens/s MLP-only), excluding attention, head and runtime costs. The Section 9.8 memory budget remains 7048.5 MiB before extra overhead; hypothetical 36 MiB down allocation saves 1632 MiB. Standalone S4 down is still unproven. Gate/up account for about 87.8% of v2 latency. Prioritize a conventional original-checkpoint S4 14B coding baseline on the Pi using memory-aware partial residency or host assistance, then compare progressively substituted hybrid layers. Layer swapping may be prohibitively slow and requires explicit cache preservation; the subsequent paged runtime and measured speed are documented below. Use identical prompts and executable unit tests, then fresh file-disjoint coding evaluation. Do not confuse the modified four-layer checkpoint with the original teacher baseline.

### 9.14 Original-checkpoint S4 compilation and runtime design

The unmodified Qwen2.5-Coder-14B-Instruct checkpoint was compiled with S4 transformer weights, S8 output head, BF16 hidden states, 1023 cached positions and 128-token prefill. All 48 layers and the head completed in 117m 57.864s with parallel=4. The 49 AXModels occupy approximately 7.9 GiB; the host-mapped BF16 embedding table is exactly 1485 MiB (152064 × 5120 × 2 bytes). Total deployment is approximately 9.3 GiB. This is conventional quantization, not LittleBit factorization.

The runtime `runtime/qwen14b_paged.py` uses a local tokenizer, memory-mapped embeddings, host-managed per-layer BF16 K/V arrays (191.8125 MiB total), and greedy sampling. Group 1 prefill uses input [1,128,5120], indices [1,128], mask [1,128,128] and dummy K/V [1,1,5120]; output K/V are [1,128,1024]. Group 0 decode uses input [1,1,5120], indices [1,1], mask [1,1,1024], and K/V [1,1023,1024]; output K/V are [1,1,1024]. The output head returns [1,1,152064] BF16 logits. Prefill retains only real prompt cache entries; each decode writes the new position. The current prompt limit is 128 tokens. Cache reset clears host arrays, not model weights.

Execution flow: tokenize → embedding lookup → 35 resident layers → 13 sequential load/execute/unload layers → resident head → greedy token selection → repeat until EOS. All layers execute in original order. Private axengine unload/registry handling is used only in this standalone process; concurrent service safety is not established. The first-token all-paged test produced token 73594 with probability approximately 0.9692 in 158.05 s. A subsequent resident load measured 6367 MiB CMM including head and idle allocation. Initial failures due to monitoring contention and tokenizer return type were corrected before successful generation.

### 9.15 Complete physical autoregressive generation (M15)

Prompt: `Write a Python function add_numbers(a, b) that returns their sum. Output only code.`

Response:

```python
def add_numbers(a, b):
    return a + b
```

The decoded response includes Python Markdown fences and matches the BF16 baseline text. EOS was reported. The JSON contains 17 response token IDs and 16 recorded decode intervals; the terminal additionally reports a final EOS decode. Do not equate these counts or infer an exact time-to-first-token from the difference in wall times.

| Metric | Result |
|---|---:|
| Prompt tokens | 39 |
| Response tokens (excluding EOS) | 17 |
| Recorded decode intervals | 16 |
| Mean recorded decode latency | 32.233179 s |
| P95 (linear interpolation) | 32.308173 s |
| Population standard deviation | 0.060569 s |
| Recorded decode throughput | 0.031024 tokens/s |
| Sum of recorded intervals | 515.730860 s |
| Reported total seconds | 598.189945 |
| Resident / paged layers | 35 / 13 |
| CMM after cleanup | 18 MiB |
| Final temperature snapshot | 46 °C |

No remaining accelerator processes were reported. The log-file permission warning was nonfatal. The timing excludes the EOS step from the JSON interval statistics. The residual wall time is not a measured prefill or loading breakdown. One simple prompt demonstrates functional generation, not broad coding competence or repeated-run reliability. The reported throughput is unsuitable for interactive use.

### 9.16 GPU end-to-end layer-zero hybrid quality experiment

The original BF16 model and a model replacing only layer-zero MLP were evaluated with identical five prompts, greedy decoding and a 256-token limit. The hybrid uses expanded binary factors with FP32 scales and compensated dense down weights, not the physical quantized execution path. The other 47 layers remain original BF16. The RTX 4070 SUPER hosts embeddings and layers 0–12; the remaining layers and head are CPU-offloaded via Accelerate. Transfer overhead dominates speed.

| Prompt | BF16 tokens (incl. EOS when reached) | Hybrid tokens | Decoded comparison |
|---|---:|---:|---|
| Addition | 18 | 18 | Identical; correct |
| Binary search | 89 | 89 | Identical; correct |
| Palindrome | 61 | 61 | Identical; correct |
| Factorial debugging | 57 | 57 | Identical; correct |
| LRU cache | 152 | 256 | Different; baseline O(n) operations, hybrid truncated |

Manual review gives four correct responses for each variant; no executable unit-test suite was run. The hybrid LRU begins a dictionary/doubly-linked-list approach but is incomplete and cannot be awarded a pass. Aggregate reported generation rates are approximately 0.508 and 0.518 tokens/s respectively, not evidence of accelerator speedup. An extended LRU test is proposed, not reported complete. The sample is too small to establish equivalence or generalization.

### 9.17 Next steps and engineering decision gates (revised v0.12)

The earlier v0.10 plan prioritized an S4 output head and reduced NPU residency overhead. The documented `llm_build` post-weight choices are BF16, S8 and two FP8 formats, not S4; no supported post-only build was established. The CPU INT4 head and CPU transformer projection benchmarks now motivate a heterogeneous conventional quantization baseline instead.

| Priority | Work | Proposed acceptance gate |
|---|---|---|
| P0 | Preserve baseline and release documentation | Reviewed source, reproducible commands, raw results retained, no unlicensed binaries or secrets |
| P1 | Validate complete CPU transformer layer | Independent attention/RoPE/cache checks, real hidden-state comparison, finite outputs and measured latency |
| P2 | Integrate 42 NPU + 6 CPU layers and CPU head | No NPU model paging, measured CMM headroom, correct generation and reset, at least 1 token/s sustained decode |
| P3 | Train independent LittleBit MLP substitutions; assess progressive compensation selectively | First layer 1, then cumulative 2, 4, 8, 16, 32 and 48 MLPs subject to layer-specific and cumulative quality gates |
| P4 | Optimize packed execution | Profile Gather, expansion and spills; compare static S4 and packed variants at matched quality and memory |
| P5 | Independent coding evaluation | File-disjoint corpus, executable tests, perplexity and predeclared quality tolerance |
| P6 | Persistent service | Serialize requests, reset KV without reloading weights, test cancellation and repeated requests |

The historical four-layer short-context fit projects 7390.5 MiB before the head; adding the measured S8 head increment of 815 MiB gives 8205.5 MiB. The long-context 35-layer snapshot projects approximately 8422.5 MiB including head and baseline. Neither is a measured full-model allocation. Even removing the head is insufficient for all 48 long-context layers. A standalone S4 compensated down path remains unverified. The paging-free baseline is now established (Section 9.22). The 1 token/s target was unmet at the v0.12 cutoff; it is now exceeded by the persistent-cache runtime (Section 9.24). Two tokens/s remains a stretch goal.

### 9.18 CPU INT4 output head: format and native kernel

The original untied BF16 output matrix has shape [152064,5120] and occupies 1485 MiB. The CPU export uses groups of 32 weights, each represented by one little-endian FP32 scale and 16 packed bytes (20 bytes/group, effective 5 bits/weight). For each group, scale = max(max(w)/7, -min(w)/8, 1e-12); quantize by rounding and clipping to [-8,7], add 8, and pack the first 16 values into low nibbles and the second 16 into high nibbles. This is a custom conventional INT4 format, not LittleBit or Pulsar2 S4. The real output matrix occupies 486604800 bytes (464.0625 MiB); relative weight RMSE was reported as 0.0942567. The final RMSNorm vector is stored in FP32 (20 KiB), epsilon 1e-6. All transferred head files passed checksum verification.

The C++ kernel uses Cortex-A76 NEON dot-product instructions (`vdotq_s32`) with OpenMP row parallelism. Activations are dynamically quantized to signed INT8 per 32-element group using max-absolute-value/127. Integer dot products are scaled by the activation and weight scales and accumulated in FP32. RMSNorm is computed in FP32 without intermediate BF16 rounding. Python uses ctypes and read-only memory-mapped weights. The Pi exposes four Cortex-A76 cores and the dot-product extension.

| Real-weight head, synthetic activation | Result |
|---|---:|
| Cold call | 48.66 ms |
| One thread mean | 74.293 ms |
| Two threads mean / P95 | 37.747 / 38.178 ms |
| Four threads mean | 39.349 ms |
| Selected 256 rows, kernel/reference RMSE | 0.0054774 |
| Selected rows cosine | 0.9999851 |
| Device CMM | 18 MiB (idle) |

The selected-row comparison is against unpacked INT4 weights, not the original BF16 head. All outputs were finite; the tested top index matched. Two threads were selected from these measurements. Actual hidden-state logits comparison against the NPU S8 head remains outstanding.

### 9.19 Physical 14B inference with CPU output head

A separate runtime, `runtime/qwen14b_cpu_head.py`, retains the existing host-managed NPU KV cache and shape-group execution but replaces the NPU output head with the CPU kernel. The original paged runtime remains intact. With the conservative 6500 MiB loading budget, 40 transformer layers were resident and eight still paged. The four-token smoke test returned the prefix `` ```python\ndef ``; it was deliberately short and does not establish a correct complete answer or EOS behavior.

| Metric | Original paged runtime | CPU-head smoke test |
|---|---:|---:|
| Resident / paged layers | 35 / 13 | 40 / 8 |
| Loaded CMM | 6367 MiB | 6342 MiB |
| Mean decode interval | 32.233 s | 20.274 s |
| Decode throughput | 0.0310 tok/s | 0.0493 tok/s |
| Total wall time | 598.19 s | 88.00 s |

The CPU-head run has only three measured decode intervals (20.302, 20.234, 20.286 s), versus 16 in the original run; total wall times are not directly comparable because output lengths differ. Decode throughput improves approximately 59%, primarily consistent with five fewer paged layers. First CPU head call took 1161.367 ms, subsequent calls 88.065, 57.612 and 59.880 ms. Cold memory-map faults are a plausible explanation, not a measured attribution. CMM returned to 18 MiB after cleanup; no throttling was reported. The saved first hidden state and CPU logits (`benchmarks/cpu_head_first_logits.npz`) enable a future same-input NPU head comparison. The copied runtime may overwrite the original `qwen14b_paged_run1.json`; the original baseline was separately preserved on OMEN. Use unique result filenames in subsequent tests.

### 9.20 Native CPU transformer projection benchmark

The general `int4_matvec` kernel uses the same group format and dynamic INT8 activation quantization, without RMSNorm. Synthetic matrices and independent synthetic activations exercise all seven projection geometries. This is not a full decoder layer benchmark.

| Projection | Input → output | Packed MiB | Two-thread mean ms |
|---|---|---:|---:|
| Q | 5120 → 5120 | 15.625 | 1.346 |
| K | 5120 → 1024 | 3.125 | 0.297 |
| V | 5120 → 1024 | 3.125 | 0.293 |
| O | 5120 → 5120 | 15.625 | 1.320 |
| Gate | 5120 → 13824 | 42.1875 | 3.489 |
| Up | 5120 → 13824 | 42.1875 | 3.511 |
| Down | 13824 → 5120 | 42.1875 | 3.725 |
| Total | | 164.0625 | 14.000 (measured combined) |

Combined means for one, two and four threads were 27.159, 14.000 and 14.251 ms; two-thread P95 was 14.147 ms. Selected Q rows gave kernel/reference RMSE 0.0062628. All outputs were finite and no throttling was reported. The implied payload-use rate is about 12.29 GB/s, not a measured DRAM bandwidth counter. Attention, normalization, residuals, nonlinearities, cache operations and real activation distributions are excluded.

### 9.21 Six-layer export and original paging-free architecture proposal

The original checkpoint layers 42–47 were exported using the CPU group format, with seven matrices, two FP32 RMSNorm vectors, three FP32 Q/K/V biases and metadata per layer. Matrix payload is 984.375 MiB across six layers; directory usage is approximately 985 MiB. All 78 files passed SHA-256 verification on the Pi. Exported layers are conventional INT4, not trained LittleBit factors. The CPU head plus six matrix payloads total 1448.4375 MiB, excluding vectors, caches and runtime overhead.

The checkpoint configuration confirms 48 layers, hidden 5120, intermediate 13824, 40 query heads, eight KV heads, inferred head dimension 128, RMSNorm epsilon 1e-6, RoPE theta 1000000, no RoPE scaling, SiLU, no sliding window, zero attention dropout and maximum position embeddings 32768. The deployed NPU context remains 1023 cached positions with 128-token prefill; the original checkpoint maximum does not expand compiled context capacity.

Proposed execution: BF16 embedding lookup → NPU S4 layers 0–41 → CPU INT4 layers 42–47 → CPU INT4 head → greedy sampling. CPU layers require independent KV caches, split-half RoPE, grouped-query attention (five query heads per KV head), stable causal softmax, Q/K/V biases, both RMSNorms, residual additions and SwiGLU. Implement a sequential causal prefill reference using only real prompt tokens; compare against incremental decode. Validate real boundary activations and quantify differences against an independent reference or the corresponding NPU layer; different quantizers need not be bit-identical.

| Planning component | Estimated cost |
|---|---:|
| 42 NPU layers, CMM including idle | ~6658 MiB |
| Remaining CMM | ~382 MiB |
| 42 NPU layers, serial decode (short-context proxy) | ~494 ms |
| Six CPU layers, matrix products only | ~84 ms |
| Other CPU layer work (unmeasured allowance) | ~30 ms |
| Warm CPU head allowance | ~60 ms |
| Illustrative total | ~668 ms/token (~1.5 tok/s) |

The latency budget uses a short-context NPU chain as a proxy and synthetic CPU projections; it omits or approximates runtime overhead, cache transfers, sampling and longer-context effects. It is not a measured throughput or guarantee. Load exactly 42 NPU layers only after checking CMM headroom; fail cleanly if they cannot fit. No silent paging fallback. Remove per-token `axcl-smi` polling from the timed path; its rate limiting can distort results. Validate cache reset, repeated requests, EOS, full correct addition response, then broader coding tests. Report cold load, prefill, TTFT, decode mean/P95, visible-token throughput, RAM/swap, CMM and thermal stability. Distinguish NPU model paging from OS memory-map page faults.

Operational note: an interrupted weight transfer coincided with a Pi reboot while mains power was connected through the battery pack. Battery readings fluctuated despite charging status. Persistent journaling was enabled; no prior-boot journal was available to establish cause. Cache cleanup increased free disk space from 5.6 to approximately 17 GiB; resumed transfer and all checksums succeeded, with throttling flag 0x0. Direct Pi power was planned, but the final physical power arrangement and sustained stability must be confirmed before extended load. Do not reset the shared PCIe switch or reboot automatically.

OMEN is the proposed authoritative development workspace; Pi is the physical test target. Codex CLI 0.146.0 was confirmed installed, latest CPU source synchronized, and `AGENTS.md`, `docs/HANDOVER.md`, `docs/NEXT_TASK.md` installed. These are engineering handover records, not evidence that the proposed runtime has been implemented. Preserve existing environments and working runtimes; no new training or compilation is required for the immediate CPU integration task.

### 9.22 Paging-free heterogeneous 14B inference (v0.12)

The operator supplied the Copilot findings dated 1 December 2026. `runtime/cpu_transformer_int4.py` implements the complete CPU decoder layer using the existing native INT4 matvec kernel, read-only validated memory maps, FP32 RMSNorm, Q/K/V biases, split-half RoPE, GQA, stable softmax, residuals and SwiGLU. Independent CPU KV caches support sequential prefill, incremental steps and reset. `runtime/qwen14b_hybrid_cpu.py` retains exactly 42 NPU S4 sessions (layers 0–41), executes CPU INT4 layers 42–47 and the CPU INT4 head, and disallows silent NPU paging. Prefill uses the compiled dummy K/V tensors [1,1,5120]; decode uses the full cache interface. Per-token CMM polling was removed. Initial attention einsum-axis and prefill-interface bugs were corrected. Independent RoPE, GQA and incremental-versus-sequential cache checks reportedly passed; complete layer fidelity against the original BF16 model and actual-hidden-state head fidelity remain outstanding.

| Physical metric | Result |
|---|---:|
| Initial / loaded / released CMM | 65 / 6701 / 66 MiB |
| Remaining CMM | 339 MiB |
| Incremental CMM | 6636 MiB |
| Addition visible tokens, each run | 17 |
| Prefill, runs 1 / 2 | 5.763 / 5.631 s |
| Mean decode, runs 1 / 2 | 1.093 / 1.092 s |
| Decode P95 | ~1.115 s |
| Reported total, runs 1 / 2 | 24.347 / 24.195 s |
| Warm decode throughput | ~0.915 tok/s |
| Four-thread comparison | 1.124 s/token |
| Five-prompt sustained decode | 0.910–0.912 tok/s |
| Five-prompt decode P95 | 1.123–1.126 s |
| Session counters before/after generation | 42 loads / 42 loads; zero unloads |

Both addition responses were correct and visible token IDs matched after reset. The five-prompt pass retained all sessions and used a 64-token bound for addition, binary search, palindrome, factorial debugging and LRU cache; addition reached EOS, while the other four were bounded outputs. This is runtime validation, not a five-task coding-quality pass. CMM stayed at 6701 MiB and returned to 66 MiB after cleanup. Two CPU threads remain the default. The operator confirmed direct stable mains USB-C power and authorized sustained testing. No privileged change was made to resolve the nonfatal AXCL log permission warning. The reported residency log labels are ambiguous by one layer; the final 42-session counters and total CMM are used here rather than inferring a 43rd layer.

Relative to the original 0.0310 tok/s paged runtime, warm throughput improves approximately 29.5x; relative to the CPU-head partially paged runtime (0.0493 tok/s), approximately 18.6x. These are cross-configuration comparisons, not isolated kernel speedups. The 1 tok/s target requires about 92 ms less mean decode latency; 2 tok/s remains unachieved. The original ~668 ms estimate underpredicted measured latency by ~424 ms. Timing boundaries for reported totals and detailed telemetry require inspection of raw logs. No NPU model paging does not imply absence of host OS page faults.

### 9.23 Historical compression and performance investigation plan (v0.12)

Preserve the validated conventional S4/INT4 runtime as the control. Begin with layer 1 gate/up real-activation QAT and compensated down training, using layer-specific teacher activations rather than reusing layer-zero inputs. Reproduce the layer-zero v2 methodology, retain continuous latent checkpoints, and compare teacher-input and upstream-student-input training to address cumulative error. Evaluate layer 1 alone and layers 0–1 together before extending to 4, 8, 16, 32 and 48 MLPs. Use fresh file-disjoint validation and final test data, record aggregate and tail errors, residual-stream fidelity, logits/perplexity and executable coding tests. Use the layer-zero results as provisional comparison targets, not universal thresholds. Keep attention conventional initially. Down-projection S4 deployment remains unverified; do not assume the standalone INT8 down graph can be substituted into a fused S4 transformer AXModel. Establish an attention-only execution boundary and measure total memory and latency before claiming a physical compressed-layer replacement.

Profile the conventional baseline separately: NPU transfers/execute, CPU layers, head and orchestration. If full BF16 K/V inputs [1,1023,1024] are uploaded every decode, logical K/V payload is 167.836 MiB/token across 42 layers. This is conditional arithmetic, not measured PCIe traffic. Investigate persistent device buffers and partial updates only after verifying runtime semantics and reset correctness. The existing packed MLP takes 68.860 ms versus a much shorter complete conventional S4 layer proxy; compression alone is not expected to accelerate inference. Report memory savings and speed independently, and retain the working baseline if a compressed variant is slower or less accurate. Do not start bulk training or compiler jobs until the first additional layer and cumulative quality gates are reviewed.

### 9.24 Persistent device-side KV cache (v0.13)

The deployment track retains the conventional S4 NPU layers 0–41, CPU INT4 layers 42–47 and CPU INT4 head. Profiling three decode steps identified repeated full-cache uploads as a major bottleneck. Each NPU layer has two BF16 cache inputs [1,1023,1024]; their logical aggregate payload is 167.836 MiB/token across 42 layers. Instrumented host-to-device transfers include other inputs as well. These are host-observed timings, not hardware cycle counters.

| Profile component | Approximate time/token |
|---|---:|
| Total profiled decode | 1.148 s |
| NPU calls | 0.936–0.941 s |
| Host-to-device transfer | 0.543 s |
| Engine execution | 0.374 s |
| Device-to-host transfer | 0.0208 s |
| Six CPU layers | 0.095–0.120 s |
| CPU head | 0.041 s |

The separate persistent runtime retains NPU KV inputs in existing device buffers, uploads hidden state, index and mask during decode, and copies each returned K/V entry device-to-device into its corresponding cache slot. Prefill must copy each source position, not repeatedly copy slot zero. An initial fast implementation failed correctness because of this indexing bug; its throughput is not accepted evidence. After correction, two addition runs reproduce the conventional completion through EOS, including reset. Separate sequential conventional and persistent runs at prompt lengths 8, 20 and 39 compare prefill and three successive decode logit vectors (12 comparisons, arrays [3,4,152064]); maximum and mean absolute differences are zero, with identical selected token IDs.

| Runtime | Measured decode tokens/s | Status |
|---|---:|---|
| Original 35-resident/13-paged S4 | 0.0310 | Historical baseline |
| 40 resident + CPU head, eight paged | 0.0493 | Historical baseline |
| 42 resident + six CPU layers + CPU head | 0.915 | Paging-free control |
| Same heterogeneous model, persistent KV | 1.772–1.774 | Initial correctness validation passed |

The corrected runtime is approximately 1.94x faster than the paging-free control and 57x faster than the original paged baseline. CMM remains 6701 MiB; reported NPU temperatures are 47–48 °C, maximum CPU temperatures 55.65/56.75 °C for conventional/persistent comparison, throttle flags 0x0, host RAM 1.29–1.39 GiB and stable swap approximately 781–783 MiB. These observations do not establish long-duration thermal limits. The initial 1 token/s target is met on the tested workload. The 2 token/s stretch target would require reducing approximately 564 ms/token to 500 ms/token; no additional optimization is required before correctness validation.

Retain the conventional runtime as control. Before promoting the persistent implementation to the validated deployment baseline, compare complete token IDs and text on five coding prompts with a 256-token cap, test around the 128-token prefill boundary and context limit, long/short request reset, and a 30-minute sustained run with telemetry. These extended results have not been supplied at this cutoff. Private runtime buffer ownership, serialization, cache bounds and session lifetime remain engineering constraints.

### 9.25 M16: layer-one independent and joint functional QAT

The OMEN research track uses the same original file-disjoint corpus manifests and token windows as layer zero, replaying the original BF16 predecessor and verifying file hashes, token hashes and activation offsets. Layer-one activations are extracted after attention and post-attention RMSNorm. Teacher extraction matches the original decoder pre-hook exactly on tested inputs. Train/validation/test sizes remain 32768/4096/4096 tokens. This controlled comparison does not provide a new independent corpus.

Independent gate/up training uses rank 3712, ten Joint-ITQ iterations, 1000 steps, batch 64 and AdamW LR 1e-4. The gate best is step 1000 and up best step 700. Packed/latent sign checks pass. Each projection has 8.483398 MiB including FP32 scales (1.00544 bpw).

| Projection | Initial validation error | Best validation error | Test error | Test cosine |
|---|---:|---:|---:|---:|
| Gate | 0.307492 | 0.008352 | 0.008503 | 0.999963 |
| Up | 0.397678 | 0.043616 | 0.043586 | 0.998962 |

Despite these small projection errors, independent packed SwiGLU test error is 0.478422. The layer-one gate output is predominantly suppressed by SiLU; a small global projection error does not guarantee fidelity in the active product. Input energy is highly concentrated: the four largest channels account for 60.57% of energy on the diagnostic subset. Gate-only and up-only packed substitutions produce SwiGLU errors 0.415699 and 0.178408 on the training verification subset. These findings motivate joint functional training, not a universal claim about layer compressibility.

Restore continuous latent factors with exact packed-state equivalence and optimize normalized SwiGLU MSE plus 0.01 times each normalized gate and up MSE. Use fresh AdamW LR 1e-5, batch 64, 2000 steps, gradient clipping 1, FP32 and TF32 disabled. Select by validation SwiGLU error. All twelve parameter gradients are finite and nonzero at the first step. Best step 2000, training time 153.733 s, peak allocated VRAM approximately 4254 MiB.

| Held-out metric | Independent | Joint |
|---|---:|---:|
| Gate relative L2 | 0.008503 | 0.013883 |
| Up relative L2 | 0.043586 | 0.065107 |
| SwiGLU relative L2 | 0.478422 | 0.234695 |
| MLP relative L2, original dense down | 0.362314 | 0.173899 |
| MLP mean cosine | 0.951937 | 0.990041 |
| MLP P95 token error | 0.474804 | 0.215751 |

Joint training sacrifices local projection fidelity for functional accuracy without increasing the 16.966797 MiB combined gate/up payload.

### 9.26 Layer-one residual activation quantization and compensated down

Simulate signed INT8 input quantization and direct FP32 scaled accumulator outputs with LUT gain 127 × 2/255. Compare static quantization, dynamic single pass, two-pass residual V, residual U and both. Dynamic residual quantization reconstructs the first quantized input, quantizes its residual with a second per-token scale, and sums the two contributions. The simulator combines reconstructed inputs before matrix multiplication using linearity; physical separate calls and rounding are not bit-exact equivalents.

| Validation arithmetic | SwiGLU error vs teacher | MLP error vs teacher |
|---|---:|---:|
| Ideal packed | 0.208006 | 0.149682 |
| Static V/U | 0.334553 | 0.284352 |
| Dynamic single pass | 0.342773 | 0.267663 |
| Residual V only | 0.209945 | 0.153493 |
| Residual U only | 0.334108 | 0.284238 |
| Residual V and U | 0.209431 | 0.153359 |

Select two dynamic passes at V and one static pass at U. Gate scales are 0.09636519274373692 and 0.004220255498341688; up scales 0.03767159980113112 and 0.0018708269072799234. V-only residual execution increases the projected tile count from 138 to 168 across both branches; this is not a measured latency. Frozen held-out MLP error is 0.178633 versus teacher and 0.025555 versus ideal packed MLP.

Train a dense down projection on frozen simulated upstream hidden states, targeting clean teacher MLP output. AdamW LR 1e-4, 1000 steps, batch 64; best validation step 900 gives FP32 error 0.124497. Quantize weights symmetrically in groups with FP16 scales, signed INT4 codes -7 to +7. Select group size 32 on validation before test. The experiment reconstructs quantized weights into FP32; down activation quantization and physical S4 execution are not included.

| Complete MLP arithmetic | Validation relative L2 | Test relative L2 |
|---|---:|---:|
| Original FP32 down | 0.153493 | 0.178633 |
| Compensated FP32 down | 0.124497 | 0.152828 |
| Original INT4 G32 | 0.159078 | 0.183093 |
| Compensated INT4 G128 | 0.147144 | 0.170837 |
| Compensated INT4 G32 (selected) | 0.132215 | 0.158784 |

Selected test cosine 0.992064, P95 token error 0.198950, P99 0.243665. The aspirational 10% validation and 12% test error targets are not met. The payload is 16.966797 MiB gate/up plus 37.968750 MiB down = 54.935547 MiB, approximately 2.1703 effective bpw and 7.37x smaller than the 405 MiB BF16 MLP. This is a packed weight accounting estimate, not compiled size or CMM.

### 9.27 M16 cumulative and progressive compensation

Replay identical sequences through two transformer blocks with original BF16 attention, norms and residual additions. Layer zero uses ideal packed gate/up and compensated dense FP32 down; layer one uses residual V simulation and compensated reconstructed INT4 G32 down. This is mixed software arithmetic, not physical v2 layer-zero execution. Compare A (teacher/teacher), B (compressed zero only), C (compressed one only), D (both independent) and E (both with progressive layer-one down). Teacher activation regression and causal consistency checks pass.

Progressive training freezes upstream compressed factors and trains only layer-one down on perturbed predecessor activations. The target is clean teacher block output minus the perturbed pre-MLP residual. Loss uses constant teacher block energy normalization; fresh AdamW LR 1e-5, batch 64, 1000 steps. Select by reconstructed INT4 G32 block error. The preparation reproduces cumulative validation error 0.07922476118571858 exactly; trainer baseline differs by only 4.18e-11. Best step 1000, 27.982 s, peak VRAM 6078 MiB. Validation block error falls to 0.079057678 (0.2109% relative improvement), while local MLP error increases from 0.129484 to 0.133797.

| Held-out variant | Layer-one MLP error vs clean teacher | Layer-one block error | Block cosine | Block P95 | Block P99 |
|---|---:|---:|---:|---:|---:|
| B: zero only | 0.161625 | 0.081037 | 0.997671 | 0.135402 | 0.174373 |
| C: one only | 0.158749 | 0.026504 | 0.999802 | 0.028131 | 0.039897 |
| D: both independent | 0.238456 | 0.086325 | 0.997461 | 0.137984 | 0.178082 |
| E: progressive | 0.239899 | 0.086239 | 0.997499 | 0.138287 | 0.177642 |

Progressive compensation improves aggregate held-out block error by only 0.09979% relative, while P95 worsens slightly and local MLP error on perturbed input increases from 0.142787 to 0.147132. Inherited error relative to teacher MLP energy is 0.466807; current MLP error against the progressive target is 0.464847. These observations suggest limited benefit from the tested down-only correction; they do not rule out other progressive objectives or schedules. Residual-stream error and MLP error have different denominators and must be reported separately. The test corpus has been examined repeatedly and is now development evidence.

### 9.28 Revised architecture and scaling gates

Two independent workstreams are maintained: Pi deployment (Copilot, conventional S4/INT4 persistent KV) and OMEN compression research (operator-run commands with ChatGPT assistance). Their eventual integration requires an attention-only execution boundary, compatible packed kernels, verified down arithmetic and measured memory/latency. Neither track establishes the combined architecture today.

Proposed default: independent layer-specific training with joint functional QAT, operation-aware calibration and compensated down selection; progressive correction only when justified by measured cumulative degradation. Retain all existing checkpoints and controls. Keep attention conventional initially. Do not start bulk compilation or training until the current two-layer coding evaluation is reviewed.

| MLP weight budget, 48 layers | GiB |
|---|---:|
| BF16 | 18.9844 |
| Ideal INT4, excluding scales | 4.7461 |
| Layer-one hybrid payload extrapolation | 2.5751 |

The extrapolation assumes identical rank and down group size across all layers; approximately 86.4% less than BF16 and 45.7% less than ideal INT4. Excludes attention, embeddings, head, KV, metadata and runtime buffers. Existing physical layer-zero packed MLP latency of 68.860 ms extrapolates to 3.305 s for 48 serial MLPs alone; no speedup is implied by compression. Physical layer-one residency and latency remain unmeasured.

| Milestone | Cumulative compressed MLPs | Gate/status |
|---|---:|---|
| M16 | 2 | Numerical experiments complete; full-model coding evaluation pending |
| M17 | 4 | Review M16 quality and storage plan first |
| M18 | 8 | Repeat layer-specific and cumulative quality checks |
| M19 | 16 | Review logits, perplexity and executable coding tests |
| M20 | 32 | Review cumulative quality and physical feasibility |
| M21 | 48 | Independent final corpus and integrated hardware validation required |

These are proposed research gates, not completed milestones or fixed universal numerical thresholds. Freeze evaluation protocol and acceptance tolerances before each expansion. Preserve the existing narrow corpus for controlled comparisons and collect a new diverse file-disjoint final corpus. The two-layer evaluator has been created and syntax checked, but no generation result is available at this cutoff.

Storage is a near-term constraint: latest OMEN snapshot shows 40 GiB available on a 525 GiB filesystem (93% used), 28 GiB available host RAM and idle GPU 58 MiB. Progressive preparation occupies about 2.72 GiB; its training ended with 39.394 GiB free. Before M17, inventory checkpoints, activations, compiled artifacts and logs; archive with checksums and verify restoration before deleting any redundant copies. Preserve selected continuous latent/optimizer states and raw evidence. No deletion or archival has been performed by the report editor.

### 9.29 Full-model LittleBit V1 development and storage

The standardized compact format is `littlebit_compact_v1`. Layers 01–47 use
the same dimensions and encoding:

```text
hidden size:        5120
intermediate size:  13824
binary rank:        3712
residual passes:    [2, 1]
down quantization:  signed INT4, group size 32
gate/up scales:     layer-local FP32
down scales:        layer-local FP16
```

Each layer archive contains `manifest.json`, `validation.json` and
`weights.npz`. Layer 04 is representative:

| Component | Bytes |
|---|---:|
| Gate binary U and V | 8,790,016 |
| Gate/up scale vectors | 210,944 |
| Down packed INT4 | 35,389,440 |
| Down FP16 scales | 4,423,680 |
| Measured payload | 57,604,096 |
| Measured archive | 57,607,602 |

The 47 standardized archives occupy 2,707,726,338 bytes in the audited
workspace. The corresponding dense BF16 gate, up and down MLP weights would
occupy 424,673,280 bytes per layer, or approximately 18.59 GiB for 47 layers.
The compact representation is therefore approximately 7.37x smaller
(86.43% less storage) for this standardized subset. These figures exclude
non-MLP transformer weights, tokenizer files, optimizer state, compiler
padding, runtime buffers and KV cache.

Layer zero has no standardized compact manifest. It uses the earlier legacy
hybrid implementation and must not be included in the standardized ratio.
The full software model loads original non-MLP BF16 weights, installs the
legacy layer-zero MLP and installs compact layers 01–47. This integration has
passed software construction and finite-logit smoke checks and produced
partial coding/HumanEval outputs.

Three evidence levels must remain separate:

1. **Software simulation:** compact arithmetic is reconstructed in PyTorch and
   validated against layer-local references.
2. **Compact serialization:** packed factors, scales and INT4 down weights are
   stored and reloaded exactly; validation reports zero serialization
   difference where checked.
3. **Physical NPU deployment:** only component-level AX8850 factor graphs and
   the conventional persistent-KV transformer runtime are physically
   validated. A full-model LittleBit NPU deployment has not been demonstrated.

### 9.30 Full-model quality evidence

Manual coding evaluation remains bounded historical evidence. The two-layer
software experiment was manually assessed as 4/5, matching the historical
BF16 score; exact response equivalence and broad coding quality were not
established.

The retained HumanEval generation is partial:

| Model | Generated | Matched |
|---|---:|---:|
| BF16 | 30/50 | 26 |
| LittleBit V1 | 26/50 | 26 |

Functional execution/scoring remains pending. These counts are generation
completion counts, not pass rates. No HumanEval pass@1 or functional quality
claim is made in this revision.

### 9.31 M22A–M22E compression-quality investigation

M22A confirmed that standardized layers 01–47 share rank, dimensions, format,
calibration scheme and 4096-token held-out splits. The complete held-out test
MLP errors show substantial layer dependence:

| Layer | Complete MLP L2 | Gate RMSE | Up RMSE | Mean cosine |
|---:|---:|---:|---:|---:|
| 4 | 5.25% | 3.84% | 14.87% | 0.9581 |
| 5 | 5.81% | 5.24% | 28.20% | 0.9324 |
| 6 | 46.81% | 6.19% | 28.68% | 0.9105 |
| 27 | 38.55% | 36.34% | 51.69% | 0.8033 |
| 38 | 61.06% | 37.15% | 54.23% | 0.7936 |
| 41 | 68.96% | 43.00% | 57.28% | 0.7387 |
| 42 | 69.45% | 43.82% | 57.42% | 0.7406 |
| 43 | 67.20% | 42.22% | 55.28% | 0.7591 |
| 47 | 35.27% | 25.15% | 26.63% | 0.9165 |

The layer 05→06 discontinuity and contiguous 38–44 difficult region are
supported layer-dependent behavior, not evidence of a single indexing or
serialization defect. Layer 42 changes only from 69.14% compensated FP32 MLP
error to 69.45% compensated INT4 G32 error; layer 04 changes from 3.79% to
5.25%. Thus binary factor/SwiGLU approximation dominates difficult layers,
while down INT4 is a secondary cost for already-good layers.

M22D independently reproduced the V1 aggregate metrics on layers 04, 05, 06,
27, 42 and 47. It also separated aggregate hidden/final MLP L2 from mean
per-token error, median, RMS, P95/P99 and cosine. For example, layer 05 final
aggregate L2 is 5.81% while mean token error is 36.23%; layer 42 remains
broadly bad after high-energy exclusions. These metrics are not interchangeable.

M22C found strong differences in teacher activation energy distributions. The
top 1% of hidden-output energy accounts for approximately 99.47% of layer 04
energy, 98.70% of layer 05 energy, 19.51% of layer 06 energy and 3.10% of
layer 42 energy. Excluding the top 1% or 5% changes layer 04/05 mean token
error by less than 0.5 percentage points, so energy concentration is
diagnostic but not a complete explanation of the layer discontinuity.

The V1 projection, joint SwiGLU and dense-down objectives all normalize global
MSE by teacher energy and select checkpoints by aggregate relative L2. M22C
prepared global, token-normalized, combined and combined-plus-cosine
objectives, with near-zero norm guards and expanded checkpoint metrics.
These objectives are experimental; no claim is made that token normalization
is universally superior.

M22E independently substituted packed gate/up branches using the same layer-04
coding activations and the original frozen dense down projection. The complete
projection A/B table is:

| Split | Gate A | Up B | Hidden relative L2 | Hidden cosine | Final MLP relative L2 | MLP cosine |
|---|---|---:|---:|---:|---:|---:|
| validation | V1 | V1 | 25.9946% | 0.834076 | 27.8915% | 0.887500 |
| validation | token-normalized | V1 | **15.0372%** | 0.834898 | **16.3627%** | 0.888881 |
| validation | V1 | token-normalized | 26.4692% | 0.836054 | 28.3910% | 0.887484 |
| validation | token-normalized | token-normalized | 15.5446% | **0.837244** | 16.9395% | 0.888866 |
| test | V1 | V1 | 25.6070% | 0.822912 | 27.5897% | 0.881047 |
| test | token-normalized | V1 | **15.3473%** | 0.821751 | **16.7652%** | 0.882439 |
| test | V1 | token-normalized | 26.0417% | 0.824282 | 28.0141% | 0.880555 |
| test | token-normalized | token-normalized | 15.8161% | 0.824353 | 17.2567% | 0.882296 |

The gate token-normalized checkpoint accounts for nearly all of the
independent-substitution improvement. Relative to V1/V1 on the test split,
token-normalized gate gives approximately 40.1% lower hidden error and 39.2%
lower final MLP error. Its standalone gate reconstruction metrics are
marginally worse, demonstrating that projection error alone is a poor
predictor of downstream MLP quality. This is an independent substitution
experiment with frozen original down weights; it is **not** a measured
improvement over the fully joint-trained and compensated V1 MLP.

M22E also recovered the retained continuous pre-binarization factors and
training state for layer 04. Projection and joint checkpoints retain latent
parameters, optimizer state, RNG state, batch ordering/cursor, configuration,
validation history and selected metrics. The new isolated trainer separates
compact deployment exports (`best.pt`, `final.pt`) from full training-state
files (`best_training.pt`, `final_training.pt`).

M22 diagnostics include Joint-ITQ convergence, bounded randomized spectral
diagnostics, activation energy distributions, projection cross-substitution,
independent reconstruction audits and controlled global-MSE versus
token-normalized-MSE preparation. The randomized spectra cover only sampled
leading singular values and are not an effective-rank proof. Spectral,
activation-weighted and nonlinear interaction evidence must therefore be kept
distinct.

### 9.32 Mathematical interpretation and research hypothesis

For SwiGLU hidden output

$$h=\operatorname{SiLU}(g)\odot u,$$

small gate and up perturbations obey the first-order approximation

$$\delta h\approx
\operatorname{diag}(u\odot\operatorname{SiLU}'(g))\,\delta g+
\operatorname{diag}(\operatorname{SiLU}(g))\,\delta u.$$

For a down projection $y=hW_d^T$, the corresponding first-order output error
is

$$\delta y\approx\delta hW_d^T+h\,\delta W_d^T.$$

The diagonal coefficients depend on the teacher gate and up activations.
Consequently, a modest projection error can be amplified for some tokens,
attenuated for others, or partially cancelled between branches. This explains
why standalone gate/up reconstruction metrics and aggregate MLP error can
rank candidates differently.

Downstream-aware projection objectives, including token-normalized,
activation-weighted, gate/up interaction-aware or direct MLP-loss objectives,
are therefore research hypotheses. M22E does not establish a production
design improvement, and the proposed objectives must be tested through
faithful joint retraining, down compensation and full-model validation.

### 9.33 Training-state and activation reproducibility policy

Compact deployment archives are not sufficient for faithful retraining. When
retraining is required, preserve continuous pre-binarization latent factors
for U, V and all scale vectors, optimizer state, RNG states, deterministic
batch ordering and cursor, exact configuration, activation manifests,
calibration parameters, checkpoint-selection metrics and the selected
checkpoint itself. Packed signs alone cannot reconstruct the original
optimization state.

The automated cleanup pipeline intentionally retains compact manifests,
validation results, packed weights, logs and held-out test activations while
removing many intermediate checkpoints and train/validation tensors after
successful export. Missing activation tensors must be regenerated from the
same corpus and manifest; regeneration is not equivalent to retaining the
original tensor files unless provenance, ordering, tokenizer and extraction
settings are independently verified.

### 9.34 Updated research priorities (historical; superseded by Section 9.45)

The following Sections 9.34–9.40 preserve the M23 planning record at its
earlier evidence cutoff. Their proposals and present-tense priorities are
historical; completed M23 results and the current deployment direction are
recorded in Sections 9.41–9.46. The earlier cutoff predates the finalized
Pareto and physical reports dated 2 December 2026.

Compression quality is now the critical path. The immediate experiments are:

1. M22F faithful joint retraining with preserved continuous factors and
   controlled objective comparison.
2. Down compensation against the resulting joint activations.
3. Compact export, independent reload and held-out validation.

HumanEval completion and functional scoring follow compact-quality validation.
Physical LittleBit deployment on the AX8850 remains a subsequent milestone;
component-level NPU evidence must not be promoted to full-model deployment
evidence. The validated conventional persistent-KV runtime and all historical
measurements remain preserved.

### 9.35 M22F-M22M consolidation and strategic stop (historical record)

M22F-M22M are now a closed, bounded research record. They should not be
treated as a single successful optimization line:

- **M22F/M22G operation-aware objectives.** Token-normalized gate training
  reduced layer-04 exact nonlinear gate substitution error from 24.841% to
  13.606%, and sensitivity/nonlinear objectives reduced it to 4.1273% and
  4.1142%. After joint SwiGLU QAT, M22G-D reached **4.0685% joint-stage
  MLP validation error**, followed by **3.9587% compensated FP32-down
  validation error** and **5.3605% simulated INT4-G32 validation error**.
  These are downstream-aware layer-04 improvements, not general LittleBit
  guarantees.
- **Difficult-layer replication.** M22H recovered the layer-06 and layer-42
  activation datasets from hash-verified Python and system-header sources.
  Regenerated test tensors were bit-exact with retained test tensors. The
  M22G objective was worse on layer 06 after compensation and only neutral on
  layer 42 on validation, with slightly worse held-out test error. The
  layer-42 V1 test final-MLP error remained 69.4032% with INT4-G32 down
  weights versus 69.5256% for the nonlinear-gate candidate.
- **FP32 representation controls.** M22I activation-fitted FP32 rank-3712
  factors achieved 31.22% layer-42 test final-MLP error, compared with
  69.45% for production-style binary V1 and 74.19% for the unbinarized
  retained LittleBit latent diagnostic. Matched FP32 joint/down control
  reached 30.37% test MLP error with INT4-G32 down at 31.59%. Naive
  post-training sign conversion of the FP32 factors was much worse. The
  binary-U/binary-V case reached **96.24% test hidden error** and
  **96.43% test final-MLP error**. These are distinct hidden and final-output
  metrics. The controls establish a remaining representation-quality gap;
  they do not prove that rank is the sole cause.
- **Activation-fitted and balanced initialization.** M22J compared
  historical weight-space Joint-ITQ, activation-fitted factors followed by
  Joint-ITQ, and product-preserving diagonal scale balancing followed by
  Joint-ITQ. Historical initialization was best on layer-42 validation and
  test after joint/down evaluation: 69.1012% test FP32-down error and
  69.3896% INT4-G32 error. The activation-fitted and balanced variants were
  worse. Activation-weighted binary basis optimization, block rotations and
  structured Givens searches remain untested.
- **Alternating STE and scale-only controls.** M22K alternating U/V STE
  updates improved projection validation error by about 1.06% for gate and
  1.08% for up relative to the M22J historical projection controls.
  The improvement largely disappeared after joint QAT and did not improve
  held-out down-compensation test error. Scale-only optimization was
  insufficient. Lower sign-flip rates and larger scale gradients are
  optimization diagnostics, not evidence of a better representation.
- **Storage-constrained rank and mixed precision.** M22L rank-2912,
  nonuniform rank allocations and binary-U/2-bit-V variants did not match
  the rank-3712 historical functional control. The nominal 2-bit V codebook
  occupied only its inner `-1,+1` levels, so it was effectively binary;
  the dominant measured loss was rank reduction. M22M confirmed the codebook
  thresholds, the unchanged binary scale extraction and the collapse
  mechanism. Row normalization, block rotation and truncated activation-fitted
  initialization produced nonzero outer-code occupancy but worse bounded
  activation error, so no GPU continuation was justified.

The negative results above close the tested M22 paths; they do not disprove
every possible factorization, codebook, basis-search or objective variant.
However, the repeated layer-42 controls, the large FP32 gap, the failure to
transfer the layer-04 mechanism and the model-level sensitivity result make
open-ended local factorization no longer the critical path. Further work must
earn its cost by improving full-model coding quality or deployment resources,
not only local projection metrics.

### 9.36 M23 objective and initial software evidence (historical; superseded)

M23 changes the primary objective to a useful, resource-efficient
Qwen2.5-Coder-14B coding model on Raspberry Pi and AX8850. Uniform LittleBit
compression and the 7.37x per-MLP compression ratio are no longer mandatory.
Candidate selection will optimize model-level coding quality, total packed
model storage, actual resident host RAM and device CMM, inference throughput,
power consumption and deployment complexity as a Pareto decision.

The proposed software policy is layer-dependent: retain LittleBit V1 where it
is resource-efficient and replace sensitive MLPs with conventional dense
INT4-G32 representations where model-level evaluation justifies the cost.
The initial candidate is dense INT4-G32 MLPs for layers 38–44 and existing
LittleBit V1 for the remaining standardized layers. This candidate has not
yet been built, evaluated or physically deployed.

#### M23 teacher-forced screen

The finalized artifact `research/m22c_energy_aware/M23_INITIAL_RESULTS.md`
used identical padded token IDs, masks and continuation boundaries. Metrics
are averaged over continuation tokens:

| Configuration | NLL | KL | Top-1 agreement | NLL deficit recovered |
|---|---:|---:|---:|---:|
| BF16 | 0.3637437 | 0 | 100% | 100% |
| V1 | 0.6034931 | 3.4907138 | 46.80% | 0% |
| V1 + BF16 layer 42 | 0.5810022 | 3.4777226 | 46.60% | 9.38% |
| V1 + BF16 layers 38–44 | 0.5271738 | 2.8987288 | 49.20% | 31.83% |
| V1 + BF16 layers 4–5 | 0.5971127 | 3.5529339 | 47.20% | 2.66% |

Here `KL` is `KL(teacher || candidate)`. Define the V1 NLL deficit as
$D_\mathrm{V1}=NLL_\mathrm{V1}-NLL_\mathrm{BF16}=0.2397494$. For candidate
$c$, NLL deficit recovery is

$$
R(c)=100\frac{NLL_\mathrm{V1}-NLL_c}
{NLL_\mathrm{V1}-NLL_\mathrm{BF16}}.
$$

The seven-layer difficult-region restoration is the strongest tested initial
signal, recovering 31.83% of the V1 deficit, reducing KL by 16.96% and
raising top-1 agreement by 2.40 percentage points. Layer 42 alone recovers
only 9.38%; layers 4–5 recover 2.66%. The five-sequence corpus is a smoke
test and regression check, not sufficient for final model selection. A larger,
disjoint coding corpus and independent coding validation are required.

The teacher was run twice with maximum and mean absolute logit differences of
zero, self-KL zero and self top-1 agreement 100%. Loading and two deterministic
forwards took 23.21 seconds. The paired HumanEval artifact contains 26 matched
tasks: BF16 passed 5 and LittleBit V1 passed 6; there were 5 regressions,
6 improvements and 15 unchanged statuses. Malformed Python dominated both
sets (21 BF16 and 19 LittleBit outputs), with one LittleBit runtime failure.
The extraction/prompting methodology is unresolved, so this diagnostic is
not a claim that LittleBit outperforms BF16 and must not select the hybrid.

The initial software comparison therefore remains:

1. build the dense INT4-G32 layers 38–44 candidate;
2. compare it with V1, BF16 restoration and smaller restoration subsets;
3. evaluate the same layers as a conventional dense-INT4 reference, broaden
   model-sensitivity screening beyond the five-row smoke corpus, and run an
   independent coding validation set;
4. measure exact packed bytes, resident memory, NLL/KL/top-1, runtime and
   coding behavior.

No newer M23 result is included here unless its artifact is finalized and
verified at the 2 December 2026 evidence cutoff.

#### Theoretical storage accounting

For dimensions 5120 x 13824 and group size 32, one conventional dense INT4
matrix has 35,389,440 packed weight bytes and 2,211,840 groups. The final
scale dtype is not fixed until the conventional INT4 implementation is
finalized, so both cases remain explicit:

| Scale dtype | Scale bytes per matrix | Dense INT4-G32 MLP payload |
|---|---:|---:|
| FP32 | 8,847,360 | **132,710,400 bytes** |
| FP16 | 4,423,680 | **119,439,360 bytes** |

These figures exclude metadata, alignment and runtime buffers. A standardized
V1 MLP is **57,604,096 bytes** of measured payload and **57,607,602 bytes**
as the representative NPZ archive.

Across standardized layers 01–47, a 7-layer dense-INT4 region and 40-layer
V1 remainder have theoretical payloads of:

$$40(57{,}604{,}096)+7(132{,}710{,}400)
=3{,}233{,}136{,}640\ \mathrm{bytes}\ (3.0111\ \mathrm{GiB}).$$

With FP16 scales, the corresponding hybrid payload is

$$40(57{,}604{,}096)+7(119{,}439{,}360)
=3{,}140{,}239{,}360\ \mathrm{bytes}\ (2.9246\ \mathrm{GiB}).$$

The all-V1 payload is 2,707,392,512 bytes (2.5215 GiB), so the FP32-scale and
FP16-scale candidates are respectively 1.1942x and 1.1599x the V1 MLP
payload before archive metadata. These are theoretical payload calculations
mixed with the measured V1 payload; they are not measured serialized dense
hybrid, resident host RAM or device CMM values. The layer-zero legacy
implementation and all non-MLP weights are excluded.

The **full conventional INT4-G32 model remains an explicit quality and
storage comparator**, not merely an implementation detail. For standardized
layers 01–47 its theoretical MLP payload is 6,237,388,800 bytes (5.8090 GiB)
with FP32 scales or 5,613,649,920 bytes (5.2281 GiB) with FP16 scales. It
must be evaluated alongside all-V1 and layer-dependent hybrids before a
deployment choice.

### 9.37 Accepted physical baseline and M23 deployment policy (historical proposal)

The latest accepted Pi persistent-KV smoke test is the conventional
42-NPU/6-CPU baseline, not a fully compressed LittleBit model. It used the
validated **system Python** `axengine` 0.1.3 environment because the project
virtual environment does not contain `axengine`, and recorded:

- correct addition function;
- reset reproducibility passed;
- warm decode **1.81–1.83 tokens/s**;
- runtime CMM **6658/7040 MiB**;
- remaining CMM **382 MiB**;
- post-cleanup CMM **18 MiB**;
- post-run available host RAM **7529 MiB**;
- no remaining active NPU processes.

These values replace any earlier estimate when discussing the accepted
physical control. They do not measure a LittleBit hybrid, and no claim about
energy advantage is made without a power measurement.

The proposed first physical LittleBit experiment retains conventional NPU
layers 0–41 unchanged, retains conventional CPU attention and KV handling for
layers 42–47, and replaces exactly one CPU tail-layer MLP, preferably layer
46 or 47, with `CompactMLPPhysical`. NPU packed factor projections, host
intermediates and the ARM compact down projection would be reused at that
boundary. Artifact staging on the Pi and graph reusability are unresolved
prerequisites. The experiment must first pass isolated numerical validation,
then measure actual CMM, host RAM, latency, token behavior, cleanup and
thermal/power conditions. A provisional 128 MiB minimum CMM safety reserve is
required; the nominal additional allocation budget is 254 MiB against the
6658 MiB baseline, giving a 6912 MiB planning point below the 7040 MiB limit.
This is a budget, not an integration result.

### 9.38 Vendor AX-LLM audit and runtime decision (historical audit retained)

The read-only audit in `M23_VENDOR_RUNTIME_AUDIT.md` covers
`AXERA-TECH/ax-llm`, branch `axllm`, revision `c4cb2e2`. The vendor runtime
supports per-index complete-transformer `.axmodel` substitution, persistent
KV handling, dynamic LRU layer loading and CMM memory safeguards. Dynamic
loading is incompatible with decode IO sharing, and the source exposes no
MLP-only replacement hook. Existing LittleBit factor graphs are projection
graphs with host intermediates, not complete transformer layers with the
vendor attention/KV contract.

Decision: retain `runtime/qwen14b_hybrid_persistent_kv.py`. Borrow memory
protection and resource-management concepts where useful, but plan no vendor
runtime migration. A future complete-layer replacement would need matching
prefill/decode groups, hidden-state IO, masks, indices and KV inputs/outputs;
no such graph is validated.

### 9.39 Retention and reproducibility after cleanup (historical cutoff retained)

The completed cleanup is recorded in
`research/m22c_energy_aware/M22_CHECKPOINT_CLEANUP_LEDGER.md`. It deleted the
exact 53-file set of redundant or rejected M22F-M22H weight checkpoints,
31,671,713,792 bytes allocated before deletion, and recovered
31,671,603,200 bytes. All paths were verified absent; retained reports,
histories, manifests, activation data, corpora, metrics, scripts, selected
controls, deployed V1 assets and the ledger remain.

Retained authoritative controls include M22F-A gate/up/joint/down,
M22G-D gate/joint/down and M22H layer-06/layer-42 V1 controls. Deleted
weights are regenerable only subject to retained corpus and activation
provenance and the named scripts; exact historical checkpoint bytes,
optimizer states and some train/validation tensors are no longer
reproducible from deployment artifacts alone. This limitation must remain
visible when interpreting M22 comparisons. Selected models, teacher
checkpoints, deployed artifacts, corpus provenance, scripts, metrics and
necessary training states remain protected.

### 9.40 Historical M23 decision gates — superseded by Section 9.45

- **OMEN gate (historical):** establish the smallest quality-preserving hybrid
  using a representative teacher-forced corpus, independent coding validation
  and exact storage/resource accounting.
- **Pi gate (historical):** establish correct physical single-MLP integration
  at the existing persistent-KV boundary, then compare measured CMM, host RAM,
  throughput, power and cleanup against the conventional baseline.
- **Deployment gate (historical):** do not call the proposed hybrid validated
  until both model-level quality and physical resource measurements pass; do
  not infer physical success from software payloads or component graph tests.

### 9.41 Completed M23 recovered-corpus Pareto results

The authoritative `research/m22c_energy_aware/M23_HYBRID_PARETO_RESULTS.md`
screen used 32 sequences from the recovered M22H corpus, with a fresh
subprocess for each model load. These are teacher-forced continuation-token
measurements, not functional coding success rates:

The corpus is recovered from the earlier M22H Python and system-header
activation datasets. Its provenance, file hashes, split manifests and
tokenization settings are retained in the M22 records, but independence from
the original training and development datasets has not been established.
The source split used only three validation files and three test files, so
near-duplicate leakage and representativeness remain unresolved. These 32
sequences are therefore a recovered development/regression corpus, not an
independent final coding benchmark.

| Configuration | Target NLL | V1 deficit recovered | KL | Top-1 agreement |
|---|---:|---:|---:|---:|
| BF16 | 1.379922 | 100% | 0 | 1.0000 |
| LittleBit V1 | 2.095555 | 0% | 0.748596 | 0.7146 |
| 6 INT4 layers | 1.741928 | 49.41% | 0.427752 | 0.7740 |
| 12 INT4 layers | 1.662410 | 60.53% | 0.335608 | 0.8027 |
| 24 INT4 layers | 1.538702 | 77.81% | 0.193938 | 0.8505 |
| 36 INT4 layers | 1.432342 | 92.68% | 0.068823 | 0.9144 |
| Full dense INT4 | 1.394926 | 97.90% | 0.022831 | 0.9488 |

Relative to the BF16 target, the NLL percentage increase is
`100 * (NLL - 1.379922) / 1.379922`. Using the exact restored layer indices
from the authoritative artifact, and FP16 group scales for the dense
INT4-G32 payload, the corresponding storage accounting is:

| Configuration | Restored INT4 MLP layers | NLL | NLL increase vs BF16 | Standardized theoretical MLP payload (bytes) | Actual serialized research artifacts (bytes) |
|---|---|---:|---:|---:|---:|
| LittleBit V1 | none; LittleBit at all 48 layers in the theoretical basis | 2.095555 | 51.8604% | 2,764,996,608 | 3,858,256,200 |
| 6-layer INT4 hybrid | 42–47 | 1.741928 | 26.2338% | 3,136,008,192 | 4,229,241,416 |
| 12-layer INT4 hybrid | 36–47 | 1.662410 | 20.4713% | 3,507,019,776 | 4,600,226,629 |
| 24-layer INT4 hybrid | 12–23 and 36–47 | 1.538702 | 11.5064% | 4,249,042,944 | 5,342,197,052 |
| 36-layer INT4 hybrid | 12–47 | 1.432342 | 3.7988% | 4,991,066,112 | 6,084,167,466 |
| Full dense INT4 | 0–47 | 1.394926 | 1.0873% | 5,733,089,280 | 5,733,219,230 |

The theoretical basis treats layer zero as a standardized 57,604,096-byte
LittleBit MLP payload. The actual LittleBit V1 and selective-hybrid artifact
totals instead include the legacy layer-zero implementation
(`1,150,529,862` bytes), including its dense compensating down checkpoint.
Thus the actual V1 total is derived from the 47 standardized archives plus
that legacy layer-zero artifact; it is not comparable to the standardized
layer-zero payload without this qualification. Actual serialized totals
exclude complete compiled model storage, host resident memory, CMM, runtime
buffers and KV cache.

The BF16 top-1 value is corrected here to `1.0000`. The earlier `0.9488`
transcription belonged to the full dense INT4 candidate, not the teacher;
the evaluator and candidate measurements were not changed. The NLL deficit
recovery remains

$$
R(c)=100\frac{NLL_\mathrm{V1}-NLL_c}
{NLL_\mathrm{V1}-NLL_\mathrm{BF16}}.
$$

The five-task functional evaluation was not complete at this evidence cutoff.
It remains pending, and the two identical short physical coding responses do
not constitute a coding success rate or statistical equivalence test. The
Pareto table establishes model-level teacher-forced quality ordering and
storage/quality candidates; it does not by itself establish interactive
coding quality.

The 24-layer candidate remains a credible quality/storage candidate, while
the 36-layer candidate is the leading selective quality point. No additional
LittleBit V1 training or split-layer engineering is justified by this screen
alone.

The dense INT4-G32 values in this section are a software quality and storage
reference using exported signed INT4 group weights. They are distinct from
the physically deployed Pulsar2 S4 transformer layers in the conventional
Pi runtime. No numerical equivalence between the software dense INT4-G32
reference and the compiled S4 path is assumed without a matched validation.

### 9.42 Storage, residency and deployment accounting

Storage quantities in this report refer to different resources and must not
be conflated:

| Quantity | Meaning |
|---|---|
| Standardized theoretical MLP payload | Dimension/format arithmetic for comparable 01–47 MLPs; excludes metadata and runtime allocation |
| Serialized research artifacts | Actual NPZ/checkpoint/archive bytes, including legacy anomalies and archive overhead |
| Complete compiled model storage | Layer AXModels, output head, embeddings and tokenizer on disk |
| Host resident memory | Mapped or allocated CPU weights, intermediates, runtime state and process overhead |
| Accelerator CMM | AXCL device allocation for loaded graphs, buffers and runtime state |
| Runtime buffers and KV cache | Prefill/decode workspaces, persistent K/V state and other allocations not represented by weight archives |

The 47 standardized LittleBit archives occupy **2,707,726,338 bytes**.
The legacy layer-zero software V1 checkpoint is anomalous: two packed
projection archives total 17,794,948 bytes, but the retained dense
compensating down checkpoint is 1,132,734,914 bytes, so layer zero contributes
**1,150,529,862 bytes** to selective serialized-artifact totals. It is not
representative of the standardized 01–47 LittleBit format. The full dense
INT4 research artifact is separately measured and must not be inferred from
the theoretical payload.

On the standardized theoretical basis with FP16 INT4 group scales, a hybrid
containing 12 LittleBit MLPs and 36 conventional INT4 MLPs saves approximately
**742,023,168 bytes (707.65 MiB, approximately 708 MiB)** relative to 48
dense INT4 MLPs. This is a standardized MLP payload comparison, not a
whole-model compression ratio. Equivalent savings in compiled model storage,
host resident memory, accelerator CMM, runtime buffers or KV cache have not
been demonstrated.

The conventional compiled 14B artifact occupies approximately **9.3 GiB** on
disk and includes 48 S4 transformer AXModels, the S8 output graph and the
host-mapped BF16 embedding table. The validated runtime measures approximately
6658 MiB CMM, not 9.3 GiB, because disk artifacts, host mappings and device
allocations are different resources.

### 9.43 Physical LittleBit execution and scaling

The finalized `M23_PHYSICAL_HYBRID_REPORT.md` and
`M23_PHYSICAL_SCALING_REPORT.md` establish successful physical integration of
layer 47 only. Conventional NPU layers 0–41, CPU attention/KV handling,
conventional CPU layers 42–46 and the CPU INT4 output head remain unchanged;
only the layer-47 CPU MLP is replaced by `CompactMLPPhysical`.

The four existing packed factor AXModels were reused without recompilation.
Layer-47 packed weights, scales and down weights were independently staged
from its manifest and verified against an independent NumPy packed-factor
reference. Physical output relative L2 was 0.0087615, mean row cosine
0.9999614 and maximum absolute difference 0.123137. The factor graphs
uploaded 17,580,032 bytes; the complete layer payload remained 57,604,096
bytes. Isolated MLP mean latency was 82.23 ms and isolated CMM increased
from 18 to 40 MiB, a 22 MiB delta.

The first integrated comparison inherited the nonpersistent `HybridLLM`
instead of the accepted `PersistentHybrid`, causing an approximately
1148.5 ms/token result. That runtime inheritance error was corrected; the
matched persistent-KV comparison is:

| Measurement | Conventional baseline | Corrected layer-47 hybrid |
|---|---:|---:|
| Decode mean | 544.15 ms/token | 624.97 ms/token |
| Sustained decode | 1.838 tokens/s | 1.600 tokens/s |
| Runtime CMM | 6658 MiB | 6680 MiB |
| NPU execute total | 3916.88 ms | 3914.20 ms |

The corrected hybrid adds approximately 80.82 ms/token of host-mediated
LittleBit/compact execution overhead while NPU execution remains nearly
unchanged. The integrated layer-47 run passed reset reproducibility and
matched the short measured output, but it does not establish broad coding
quality.

Six independent LittleBit MLP instances for layers 42–47 also passed
numerical checks, repeat digests and cross-instance resident-weight isolation.
Measured idle CMM was 18 MiB, six-instance peak was 151 MiB and incremental
peak was 133 MiB, within the provisional 254 MiB budget. This demonstrates
isolated allocation feasibility only. It does not establish six-layer
full-model integration, throughput, memory benefit or energy benefit. No
current LittleBit implementation has demonstrated an integrated performance,
memory or energy advantage over the conventional runtime.

### 9.44 Conventional 14B residency constraints

The accepted conventional build uses:

- S4 transformer weights;
- S8 compiled output head in the original artifact, with the validated
  runtime using the CPU INT4 output head;
- BF16 hidden states;
- KV capacity of approximately 1024 positions (`kv_cache_len=1023`);
- prefill length 128;
- 48 compiled transformer layers;
- exactly **157,701,456 bytes per layer AXModel**;
- 42 NPU-resident layers and six CPU INT4 layers in the validated runtime;
- host-mapped BF16 embeddings;
- approximately 6658 MiB measured CMM out of 7040 MiB available.

The six remaining compiled layer files require approximately 902 MiB before
runtime overhead. Linear extrapolation from the measured 42-layer allocation
places all 48 transformer layers near **7560 MiB**, excluding the accelerator
output head; these are estimates, not measured full-residency results. With a
256 MiB safety reserve, the estimated shortfall is approximately **776 MiB**.
The 42-layer allocation and six-layer CPU tail are measured; the 48-layer
extrapolation is not.

Reducing KV capacity alone cannot solve the residency problem: reducing from
1023 to 511 positions saves approximately 84 MiB for 42 resident layers or
96 MiB for 48 layers, far below the estimated gap. Reducing prefill length
may save additional workspace, but its effect is unmeasured and shorter
context or chunking is undesirable for a coding assistant. The decision is
therefore not to launch reduced-context compilation. The validated compiled
artifacts and persistent-KV runtime remain unchanged.

### 9.45 Revised project priorities and practical success criteria (historical; superseded by 9.50)

**Priority A — conventional 14B performance.** Preserve the validated model
and runtime. Profile NPU execution, CPU tail MLPs, the output head, host-device
transfers and synchronization. Pursue only measurable, bounded opportunities,
including vendor AX-LLM compatibility investigation without assuming that
the vendor complete-layer interface can accept LittleBit factor graphs.
Establish a realistic hardware performance ceiling.

**Priority B — conventional 7B fallback.** Use Qwen2.5-Coder-7B-Instruct.
The original Hugging Face checkpoint download is currently incomplete.
Complete verification, then perform conventional quantization and Pulsar2
compilation, preferring full accelerator residency where feasible. Investigate
practical context capacities of 2048, 4096 and 8192 tokens and compare
functional coding quality against conventional 14B. Measure physical
performance before selecting the deployment model.

**Priority C — LittleBit research.** Preserve research artifacts, code,
reports and experimental findings. Suspend further factorization training
and split-layer engineering. Resume only if a credible new approach offers a
measurable advantage over conventional quantization.

The following are provisional engineering objectives, not achieved results:

- 14B: initial improvement target of 3 tokens/s; preferred target of 5 tokens/s;
- 7B: investigate whether 8–10 tokens/s is achievable;
- preserve useful coding intelligence and practical context capacity;
- maintain stable memory usage and thermal behavior;
- measure energy per generated token where possible;
- prioritize time to a correct coding solution over parameter count or
  compression ratio.

If conventional 14B cannot reach acceptable usability within a bounded
optimization effort, prioritize the conventional 7B deployment.

### 9.46 Research lessons

The completed work supports these maintenance principles:

1. Compression ratio is not a sufficient optimization objective.
2. Local reconstruction metrics cannot replace model-level quality evaluation.
3. Conventional quantization must be established as a strong baseline early.
4. Smaller serialized weights do not guarantee lower resident memory or faster
   inference.
5. Negative experimental results are valuable and should redirect research.
6. Engineering effort should be proportional to demonstrated practical
   benefit.

### 9.47 Conventional CPU optimization

The isolated 14B INT4 workspace-reuse implementation preserves exact layer
and head outputs (maximum absolute difference zero) and identical smoke-test
token IDs. It removes allocation churn without reducing arithmetic or weight
traffic. At two threads the original and workspace paths measured 542.84 and
547.19 ms/token; a second decode-only pair measured 547.21 and 542.93 ms/token.
The sign reversal indicates no repeatable speedup. Four threads were slower
than two in the matched control run (551.25 versus 542.84 ms/token). Retain
the original two-thread runtime; do not adopt the experimental workspace path.
CMM remained 6658 MiB and no throttling was reported.

### 9.48 Fully resident 7B deployment

The verified Qwen2.5-Coder-7B-Instruct checkpoint was compiled with Pulsar2
4.2, BF16 hidden states, S4 transformer weights (compiler group size 128),
S8 post weights, prefill length 128, KV capacity 2047, AX650 target, four
parallel workers and check level zero. This physical S4 path is distinct
from the software dense INT4-G32 quality reference in M23.
Compilation completed in approximately 62 minutes, including 51:39 for
28 transformer layers and 10:05 for the post layer. Each transformer AXModel
is 133,896,748 bytes; total AXModels occupy 4,343,157,808 bytes. The exported
BF16 embedding table has shape (152064, 3584) and 1,089,994,752 bytes.
All 30 AXModel/embedding SHA-256 checks passed after transfer to the Pi.

The isolated `runtime/qwen7b_persistent_kv.py` loads all 28 layers and the
S8 NPU head, with hidden size 3584, KV width 512 and persistent device KV.

| Metric | Result |
|---|---:|
| Loaded CMM | 4354 MiB |
| Remaining CMM | 2686 MiB |
| Cleanup CMM | 18 MiB |
| Model load time | 97.6 s |
| TTFT, 39-token prompt | 1.571 s |
| Smoke decode | 3.767 tokens/s |
| Coding decode | 3.721 tokens/s |
| Coding decode mean | 268.8 ms/token |

The 64-token generation request ended naturally after 17 generated tokens,
producing the correct addition function. It is not a 64-token sustained run
or a representative coding-quality benchmark. Reported NPU temperature was
43–44 C, CPU temperature 47–51 C and throttling 0x0. Energy was not measured.
The earlier 14B benchmark remains a historical reference; its Pi model files
were targeted for removal to make space, not a simultaneous resident baseline.

### 9.49 Decode profile and performance ceiling

A separate warm 80-token profile reports 268.25 ms/token (3.728 tokens/s).

| Phase | ms/token |
|---|---:|
| Transformer NPU execution | 208.58 |
| S8 head NPU execution | 26.38 |
| Hidden-state H2D/D2H | 21.70 |
| Persistent KV D2D | 9.18 |
| Host/sampling | 1.24 |
| Unaccounted difference | 1.17 |
| Total | 268.25 |

The reported NPU-only sum is approximately 234.96 ms/token (4.256 tokens/s;
the reported unrounded sum is 234.95 ms). Even eliminating all other time
would not reach 8 tokens/s. This is an optimistic runtime-only ceiling for
unchanged sequential single-token graphs, not a universal AX8850 hardware
limit. The 8-token/s requirement implies 125 ms/token, a 53.4% reduction from
the measured profile; 10 tokens/s requires 100 ms/token. Suspend standalone
transfer, allocator and runtime migration optimizations as primary speedup
strategies. They may become enabling work for a different execution design.

### 9.50 Active engineering priorities (historical; superseded by 9.56)

The owner accepts 8 tokens/s as the minimum usable throughput, preferably
10 or more, with a target model of at least 7B and preferably 14B or larger.
Do not substitute a smaller target model. Preserve coding quality; practical
context (4096–8192 tokens as a proposed engineering goal), memory stability,
thermal behavior and energy per token remain important. Only 2048-class
context is currently demonstrated for the 7B deployment.

The next step is a bounded read-only speculative decoding feasibility audit:
inspect Pulsar2 multi-token verification, continuation prefill against existing
KV, per-position logits, causal masking, selective KV commitment/rollback,
and vendor AX-LLM support. Check tokenizer compatibility and memory/latency
cost of the existing 0.5B draft candidate. A draft model is not a replacement
for the target. Greedy verification must reproduce the target token sequence;
quantized multi-token graph equivalence must be tested rather than assumed.

For average emitted tokens A and complete cycle latency T milliseconds,
throughput is 1000A/T. Reaching 8 tokens/s requires T <= 125A, including draft,
verification, transfers and cache management. Measure acceptance on realistic
coding prompts before claiming benefit. No speculative graph, acceptance rate,
cache rollback implementation or speedup has yet been validated. Do not
compile or implement until feasibility is established. If no credible path
meets the minimum, reconsider accelerator hardware rather than target-model
capability. LittleBit training and split-layer engineering remain suspended.

### 9.51 Bounded negative acceleration results

The conventional 7B sequential baseline remains the deployment control. The
following experiments do not establish an alternative meeting the owner’s
minimum 8 tokens/s requirement.

| Experiment | Measured result | Decision |
|---|---|---|
| M24 native C++ two-layer chain, Pulsar2 4.2 | Host-mediated 15.166 ms; direct synchronous 14.806 ms; asynchronous chain 14.775 ms | 2.58% latency reduction; defer standalone runtime migration |
| M25 equivalent Pulsar2 7.0-patch1 build | Asynchronous two-layer chain 14.810 ms versus 14.775 ms | No meaningful improvement from compiler upgrade alone |
| Lossless weight compression | Best tested DEFLATE-6 ratio 1.196 including scales; simple byte RLE 0.519 | Insufficient benefit; no demonstrated inline decompression |
| Causal n-gram draft replay | Best accepted-token coverage 15.25%; approximately 1.18 emitted tokens/cycle | Reject tested n-gram strategy; learned draft remains open |

M24 uses two layers, fixed position zero, real embedding input and unchanged
KV. Twenty warmups and 200 timed calls per mode were used. All six output
tensors matched within each build before and after timing. This is not a
cross-compiler quality test or a complete native runtime. M25 used the same
hardware and existing driver/firmware, without upgrades. Pulsar2 7.0-patch1
(commit 29f4c81a) is retained for new experiments alongside 4.2.

The compression experiment samples original BF16 matrices at layers 0, 14
and 27, synthesizes symmetric INT4 G128 weights and FP16 scales, and tests
packed bytes and bitplanes. It does not inspect actual compiled S4 weight
streams. DEFLATE-6 decoding on OMEN is approximately 304–329 MB/s; the
16.4% storage reduction including scales is not an inference speedup.
The n-gram experiment is retrospective causal replay on three coding traces,
not an integrated speculative decoder. Neither result excludes all possible
compression or drafting methods.

The independent Axera-AX8850-GGUF-Support project motivated native chaining,
prequantized INT4 and chunk verification experiments. Its small-model
throughput is not a measured 7B result. The inspected revision was `3d6b719`.

### 9.52 M26 prequantized-format probe

A reduced checkpoint retains actual Qwen2.5-Coder-7B layers 0 and 1, hidden
3584, intermediate 18944, 28 query heads and four KV heads. Vocabulary is
truncated to 4096 for this probe only. All fourteen projection matrices use
symmetric round-to-nearest INT4 G128, FP16 scales and legacy GPTQ-format
qweight/qzeros/g_idx packing. Packing round-trip passed. This is not a
calibrated GPTQ checkpoint or a deployable coding model. The probe safetensors
file is 301,255,024 bytes. No full GPTQ checkpoint was downloaded.

Pulsar2 7.0 `llm_build2`, max_context 2048, prefill_len 128 and
prefill_step_size 64, BF16 hidden, S4 weights and S8 head, produced two
137,557,811-byte layer graphs. Decode and two m64 prefill groups were exposed;
the continuation group has a fixed 64-token prefix capacity.

| Two-layer execution mode | M26 mean (ms) |
|---|---:|
| Synchronous host-mediated | 12.662 |
| Synchronous device chain | 12.304 |
| Async with per-layer wait | 12.607 |
| Async chained | 12.387 |

Within-build output checks passed. Best latency is 16.9% lower than the
M25 best (14.810 ms), or 20.4% higher throughput. Quantization, builder and
shape configuration changed together; causation cannot be isolated. A
sequential 28-layer extrapolation plus the old 26.38 ms head is approximately
198.6 ms/token (5.03 tokens/s), excluding other overhead. No full-model
quality or residency conclusion follows.

### 9.53 M27 four-token verification

The same probe was built using `llm_build2 --max_context 2048 --prefill_len 8
--prefill_step_size 4`, retaining S4/BF16/S8 settings. Three shape groups
provide m1 decode, initial m4 and m4 with a fixed four-token prefix. Each
verification call returns all four hidden rows and four new K/V rows.
Separate exact-size IO buffers are allocated per group.

The Pi benchmark compares eight sequential positions with two four-token
calls using real BF16 embedding rows. On each of layers 0 and 1 independently,
all hidden and K/V elements agree bitwise (36,864 elements per layer across
eight rows), with no unwritten or invalid outputs. Reference-prefix replay
also agrees, while replacing valid prefix K/V with zeros changes hidden
outputs substantially. The layers were not chained in this test.

| Layer | Warm m1 (ms) | Warm m4 initial (ms) | Warm m4 prefix (ms) | Four-m1 / m4 prefix |
|---|---:|---:|---:|---:|
| 0 | 6.156006 | 5.795512 | 5.785365 | 4.256261 |
| 1 | 6.149395 | 5.796629 | 5.786303 | 4.251001 |

Timing is execute-call only, after ten warmups and 100 timed calls. This
establishes working m4 outputs for this geometry and compiler configuration,
not a universal result for all architectures or compiler paths. CMM returned
to 18 MiB after each run.

### 9.54 M28 selective capacities and variable prefixes

The older `llm_build` interface in 7.0-patch1 accepts repeated
`--last_kv_cache_len` arguments. M28A used the same reduced checkpoint,
`--kv_cache_len 2047 --prefill_len 4 --last_kv_cache_len 4
--last_kv_cache_len 128 --last_kv_cache_len 512`, BF16/S4/S8, AX650,
parallel 2 and check level 0. Compilation and compiler check completed.
Inspection confirms exactly five groups, without intermediate capacities.

| Group | New rows | Prefix capacity | Mask width |
|---|---:|---:|---:|
| 0 | 1 | 2047 | 2048 |
| 1 | 4 | Dummy | 4 |
| 2 | 4 | 4 | 8 |
| 3 | 4 | 128 | 132 |
| 4 | 4 | 512 | 516 |

Verification hidden tensors are [1,4,3584], new K/V [1,4,512], indices
[1,4] uint32 and mask [1,4,capacity+4] BF16. The prefix tensors are
[1,capacity,512] BF16. Actual RoPE indices are logical token positions,
not bucket offsets. The mask exposes only valid cached positions and causal
new-token positions at columns capacity through capacity+3. Unused cached
positions and future new-token positions are masked with BF16 -65536.

M28B generates a 516-position sequential reference on layer zero, using
real embedding rows in a deterministic synthetic sequence. For each of 15
prefix/capacity combinations, unused cache positions are tested with zero
and finite nonzero padding. Outputs are poisoned before execution. Hidden,
K and V outputs must match the sequential reference bitwise, and padding
must not change any output. All 30 cases passed. Full-capacity cases have
no unused padding and therefore are duplicate padding controls.

| Capacity | Tested logical prefixes | Mean execute (approx. ms) | Four sequential / batch |
|---:|---|---:|---:|
| 4 | 0, 1, 2, 3, 4 | 5.798 | 4.26x |
| 128 | 4, 32, 80, 127, 128 | 5.872 | 4.20x |
| 512 | 4, 128, 256, 511, 512 | 6.098 | 4.05x |

Sequential mean execute is 6.170233 ms. Each verification timing uses ten
warmups and 50 calls. The increase from capacity 4 to 512 is approximately
5.2%. No full-model or transfer-inclusive throughput was measured.

| Memory observation | CMM MiB |
|---|---:|
| Idle | 18 |
| Loaded layer and decode buffers | 157 |
| Group 2 active | 157 |
| Group 3 active | 157 |
| Group 4 active | 158 |
| After cleanup | 18 |

The compiler-reported requirement is 673,237,144 bytes (642.05 MiB), not
measured resident memory. Actual incremental sampled CMM is 139–140 MiB.
The layer file is approximately 134 MiB versus 132 MiB for M27. These
observations support shared resident weights across groups but do not prove
all internal allocation lifetimes or simultaneous full-model residency.
Groups were allocated individually alongside decode buffers. Temperature
snapshots reached 48 C; no sustained power or peak-memory trace was taken.
The AXCL log permission warning was nonfatal.

### 9.55 Speculative runtime design and budget

The proposed runtime retains a conventional quantized target of at least
7B parameters. A smaller learned draft proposes tokens only; it never
replaces target verification. Existing 0.5B and 7B tokenizer files were
reported byte-identical, but padded vocabulary sizes differ (151936 versus
152064); special IDs and valid token ranges must be enforced. Draft and
target caches are independent.

For greedy decoding, maintain a committed prefix and a pending target token.
A four-row target call can consume the pending token plus three draft tokens;
compare each proposed token against the preceding target logit row. Commit
only the consumed pending token and matching draft prefix, discard rejected
KV rows, and emit the target correction or bonus token as appropriate.
The newly emitted correction/bonus remains pending until consumed. This
alignment must be verified against ordinary greedy generation, including EOS,
context boundaries, reset and rejection at every position. Stochastic
sampling would require a separate exact speculative acceptance algorithm.

The batched head must return per-row full-vocabulary logits or demonstrably
equivalent greedy argmax results. Do not truncate vocabulary to improve
speed. Use device-resident KV and hidden chaining where beneficial, and
measure cache commitment, mask preparation, transfers and draft execution.
The current m4 proof uses isolated layers, not a transactional cache runtime.

At capacity 512, 28 x 6.098 ms = 170.744 ms projected transformer execution
per cycle. Assuming (not measuring) 35 ms batched head and 40 ms draft plus
runtime overhead yields 245.744 ms/cycle. For mean emitted tokens A, speed
is 1000A/245.744; 8 tokens/s requires A >= 1.966 and 10 requires A >= 2.458.
These are conditional budgets, not measured generation rates. A sequential
head called four times may materially reduce the benefit.

Indicative CMM budget: 28 x 140 + 567 + 18 = 4505 MiB, leaving 2535 MiB of
7040 MiB. The 567 MiB term is the approximate existing S8 head file size,
not a measured batched-head allocation. Additional context buffers, draft,
workspace, fragmentation and transient peaks must be measured. BF16 KV
payload for 28 layers at 8192 positions is 448 MiB (two tensors, 512
values/position, two bytes/value); do not double count caches already included
in measured layer allocations. This budget does not establish residency.

### 9.56 Active roadmap and acceptance gates (historical; superseded by 9.63)

LittleBit V1 training and split-layer engineering remain suspended. The
primary development direction is exact greedy speculative verification of a
conventional target of at least 7B, preferably 14B or larger, without
substantial coding-quality degradation. Minimum usable throughput is 8
emitted tokens/s, preferably 10 or more. Context 4096–8192 is a proposed
engineering goal, not an already demonstrated capability.

1. M29 (planned, not validated): reduced-probe build with decode cache 8191,
   m4 prefill and selected prefix capacities 128, 512, 1024, 2048, 4096 and
   8188. Inspect actual geometry; test logical prefixes, nonzero masked
   padding, boundary positions, timing and resident memory. No full model
   build is authorized by this result alone.
2. Establish a full-vocabulary m4 head and compare every row against the
   sequential head. Measure actual latency and memory. A reduced-vocabulary
   probe cannot establish full-head performance.
3. Measure learned draft acceptance and complete draft cost on independent
   coding prompts; do not infer acceptance from isolated verification speed.
4. Validate target quantization quality versus the existing conventional 7B
   and BF16 references. Select a production checkpoint only after quality
   evidence; RTN packing is not calibrated GPTQ.
5. Integrate and validate multi-layer target execution, transactional cache
   commitment and greedy token equivalence. Measure simultaneous residency,
   cleanup and peak memory before sustained deployment.
6. Measure end-to-end emitted tokens/s, time to first token, time to correct
   coding solution, context scaling, energy and thermal stability. Require
   at least 8 tokens/s without substantial quality degradation. If no credible
   path meets the requirement, reconsider hardware rather than target size.

Preserve original compiler logs, probe generation source, benchmark sources
and raw results on OMEN and Pi. Synchronize only selected evidence; avoid
committing model weights, compiled graphs, binaries or unrelated working-tree
changes. No firmware changes or additional checkpoint downloads are required
for the immediate reduced-probe tests.

### 9.57 M29 long-context verification

A reduced two-layer RTN-format checkpoint was compiled with decode capacity
8191, four-position prefill and prefix capacities 128, 512, 1024, 2048,
4096 and 8188. Layer zero was tested against sequential execution over 8192
positions. All 38 K/V and padding-invariance checks passed; 32 hidden-state
comparisons differed and six passed exactly. Relative L2 differences were
approximately 0.00349–0.00735, cosine 0.999973–0.999994, maximum absolute
error 0.03125. The strict bitwise gate failed. This does not establish a
functional quality loss, but does not authorize an 8K production build.

| Prefix capacity | Approximate m4 layer execution (ms) |
|---:|---:|
| 128 | 5.87 |
| 512 | 6.10 |
| 1024 | 6.90 |
| 2048 | 8.52 |
| 4096 | 12.57 |
| 8188 | 19.79 |

Sequential mean was 8.808 ms/layer over the long reference. Live CMM was
181–197 MiB, returning to 18 MiB. Longer context increases verification
cost substantially. Long-context work is deferred until short-context
speculation is validated and its speed measured. Evidence:
`benchmarks/m29/verify_long_prefix.cpp`, `experiments/m29/build.log`.

### 9.58 M30–M32 target and draft deployment

M30 used the existing BF16 0.5B checkpoint on OMEN to teacher-force an
80-token coding trace from the original compiled 7B target. Top-1 agreement
was 81.25%; simulated k=1,2,3 emitted tokens/cycle were 1.756, 2.469, 2.926.
This was a single trace, not measured speculative execution.

M31 converted all 28 layers of Qwen2.5-Coder-7B-Instruct to groupwise
RTN INT4 (group 128, symmetric, legacy GPTQ packing). This is not calibrated
GPTQ. Full vocabulary 152064, hidden 3584, KV width 512, BF16 hidden states,
S8 head, decode capacity 2047, m4 prefix groups 4/128/512. Pulsar2
7.0-patch1 compiled the model with the following historical command:

```bash
pulsar2 llm_build --input_path checkpoints/m31_qwen7b_rtn_int4 \
  --output_path compiled/m31_qwen7b_m4_ctx2048 \
  --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 \
  --kv_cache_len 2047 --prefill_len 4 \
  --last_kv_cache_len 4 --last_kv_cache_len 128 --last_kv_cache_len 512 \
  --chip AX650 --parallel 2 --check_level 0
```

This records the actual historical build, not a recommendation to change
established parallelism. Compilation took about 176 minutes after preparation;
29 AXModels totalled 4,520,400,507 bytes and passed transfer SHA256 checks.
Layer-zero M28-style verification passed all 30 cases. The full model loaded
in 90.7 s, occupied 4481 MiB CMM, and returned to 18 MiB after cleanup.
The 39-token add_numbers prompt generated 17 correct completion tokens at
4.270 tokens/s (234.179 ms/token). Prompt ingestion used sequential decode
including unnecessary per-token head calls (TTFT 9.459 s), not optimized
prefill. The original embedding file was reused; exact equivalence to the
RTN checkpoint's FP16-converted embedding has not been independently checked.
HumanEval quality evaluation on OMEN was blocked by missing GPTQ loading
support; no quality equivalence claim is made.

M32 reused the existing compiled Qwen2.5-Coder-0.5B-Instruct model (24 layers,
hidden 896, KV width 128, decode capacity 1023, vocabulary 151936) with a
separate persistent-KV runtime. The same 39-token prompt took 0.498 s to
first token; 64 generated tokens averaged 52.913 ms/token (18.899 tokens/s).
The draft produced correct simple code followed by unwanted explanation.
CMM was 399 MiB resident, 18 MiB after cleanup. The draft is a proposal
mechanism only, not a replacement for the minimum 7B target.

### 9.59 M33 co-residency and acceptance

Both models ran in one process with independent caches. Resident CMM was
4862 MiB (2178 MiB headroom), cleanup 18 MiB. Three coding traces supplied
178 prediction comparisons, 149 matching (83.71%). Mean target decode
235.245 ms, draft decode 54.862 ms, vocabulary head 27.774 ms. Teacher-forced
acceptance replay is not a live speculative loop.

| Draft proposals k | Accepted proposal fraction | Mean emitted tokens/cycle |
|---:|---:|---:|
| 1 | 83.67% | 1.806 |
| 2 | 74.83% | 2.458 |
| 3 | 71.35% | 3.052 |

Initial throughput estimates omitted the full 28-layer cost and undercounted
head calls. Those estimates were rejected and corrected in the saved M33
report. Draft resynchronization, cache commitment and orchestration costs
remain unmeasured. Acceptance on these three traces is not a population
estimate for arbitrary coding workloads.

### 9.60 M34 and M34B correctness

M34 initially produced NaNs on synthetic token streams and finite but
incorrect outputs on the real coding prompt. The source review identified
host-array snapshots in place of authoritative device-resident K/V, group-0
IO reuse for group-4 execution, host-only immutability checks, and an
incorrect same-position proposal comparison. These invalidated the original
comparison. M34B used dedicated exact-sized group-specific IO, actual device
cache reads and corrected comparison shapes and token alignment.

For the 39-token add_numbers prompt and candidate IDs
`[73594, 12669, 198, 750]`, M34B passed layer zero, then all 28 layers and
four positions: hidden states, K/V and vocabulary logits matched exactly;
committed device cache remained unchanged; all outputs were finite.
Resident CMM was 4511 MiB (30 MiB above M31), cleanup 18 MiB. Sequential
latency was approximately 232.7 ms/candidate; head latency 27.9 ms/call.
The reported early rejection at index zero required one head call rather
than four for that test. This is not an aggregate acceptance measurement.
The original synthetic NaN behavior was not independently isolated.

This is full-model verification correctness for one tested sequence, not
proof of arbitrary-prefix equivalence or a complete speculative generation
algorithm. In particular, it does not establish BF16 coding-quality parity.

### 9.61 M34C timing

M34C preserved the validated M34B path, using one load, three warm-ups and
ten measured cycles as requested. The operator reported correctness before
and after timing. Dedicated group-4 execution used fresh exact-sized cache
and input buffers. Loading, correctness checks and vocabulary heads were
excluded from full verification timing.

| Metric | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|
| Full verification excluding heads | 314.279 | 314.352 | 314.966 |
| Cache management | 12.429 | 12.446 | 12.627 |
| Host-to-device | 112.266 | 112.354 | 112.436 |
| NPU execution | 172.741 | 172.747 | 172.900 |
| Device-to-host | 16.615 | 16.560 | 16.980 |
| Vocabulary head | 27.725 | 27.776 | 27.897 |

Phase means sum to 314.051 ms; residual 0.228 ms is unassigned overhead.
NPU execution accounts for 55.0%, host-to-device 35.7%, and total
non-execution time 45.0%. CMM was 4511 MiB resident and 18 MiB after cleanup.
The principal measured software optimization opportunity is redundant cache
transfer. Not all non-execution time is necessarily removable.

### 9.62 Updated throughput budget

For k=3 proposals, use M33 draft cost 3 × 54.862 = 164.586 ms and mean
3.052 emitted tokens/cycle. The pending authoritative token plus three draft
proposals consume four target positions. With the M34C measurements, the
illustrative cycle cost is

`164.586 + 172.741 + verification_overhead + head_calls * 27.725` ms.

| Scenario | Cycle ms | Projected tokens/s |
|---|---:|---:|
| Measured verification, four heads | 589.765 | 5.18 |
| Measured verification, estimated 3.052 heads | 563.482 | 5.42 |
| Zero verification overhead, estimated 3.052 heads | 421.944 | 7.23 |
| 15 ms verification overhead, hypothetical one-head-equivalent batch | 380.052 | 8.03 |
| Zero verification overhead, zero head cost | 337.327 | 9.05 |

The early-head count is an illustrative approximation, not a measured
aggregate head count; actual acceptance and EOS alignment must be replayed.
All scenarios exclude additional draft catch-up, cache commit/discard and
loop overhead. A batched head taking one sequential-head latency is an
unverified assumption, not a benchmark. The 8 tokens/s budget is 381.5 ms;
10 tokens/s allows 305.2 ms. With the measured serial draft and NPU costs
alone, 10 tokens/s is infeasible at this acceptance rate. Reaching 8 may
require both transfer optimization and head acceleration or other changes.
At the v0.20 cutoff, no end-to-end speculative throughput had been measured; Sections 9.65–9.68 supersede that status.

### 9.63 Active roadmap (historical; superseded by 9.70)

1. M35 (pending): persistent exact-sized group-4 IO and device-to-device
   prefix K/V copying, avoiding redundant host transfers. Initially retain
   hidden-state transfer path to isolate the KV change. Match M34C prompt,
   candidates and timing protocol; require exact hidden/K/V/logit equality
   and device-cache immutability before and after timing. Record phase
   timings, residency and cleanup. No new compilation required.
2. Reassess the measured cycle budget before further engineering. If useful,
   validate hidden chaining and head optimization separately. A batched
   full-vocabulary head requires a justified, separately approved build.
3. Implement a complete greedy speculative loop only when the budget is
   credible. Validate preceding-logit alignment, pending token, rejection,
   EOS, draft catch-up, transactional cache commitment and context limits.
   Compare emitted IDs with ordinary M31 generation on independent prompts.
4. Evaluate independent executable coding tasks against the original 7B
   and BF16 references. Preserve raw and normalized scoring separately.
5. Revisit at least 8K practical context, sustained thermals, power, energy
   and time to correct solution. Minimum target 7B, preferably 14B or larger;
   minimum 8 tokens/s, preferred 10 or more, without substantial quality loss.
   Reconsider hardware if these requirements cannot be met.

LittleBit V1 research remains suspended. Do not silently change material
build parameters, model selection, quantization or context. Reuse existing
artifacts and obtain owner approval before expensive compilation. Preserve
raw evidence and use scoped changes; do not commit or push unrelated files.

### 9.64 M35–M36 resident verification

M35 retains dedicated exact-size group-4 buffers, copies committed prefix
K/V directly on device and avoids repeated allocation and unchanged
mask/index transfers. M36 additionally binds consecutive transformer hidden
states on device. Both retain the M31 compiled target and M34B correctness
reference. All 28 layers, four positions, hidden states, K/V outputs and logits
remain exact in the tested sequence, with finite outputs and unchanged
committed device cache before and after timing.

| Mean phase latency (ms) | M34C | M35 | M36 |
|---|---:|---:|---:|
| Verification excluding heads | 314.279 | 206.503 | 193.907 |
| NPU execution | 172.741 | 172.514 | 172.619 |
| Prefix KV preparation/copy | 12.429 | 10.235 | 10.472 |
| H2D | 112.266 | 7.507 | 0.288 |
| D2H | 16.615 | 16.139 | 10.414 |
| Vocabulary head per call | 27.725 | 27.733 | 27.740 |

Phase timings are host-observed; residual overhead and measurement boundaries
prevent assuming exact additivity. M35 median/P95 verification is
206.483/206.703 ms; M36 is 194.202/194.523 ms. M36 reduces mean verification
latency by 38.3% relative to M34C. NPU execution remains approximately 89%
of verification time excluding heads. Four separate head calls cost about
111 ms, not 27.740 ms in total (clarified by M37). Both experiments report
4511 MiB resident CMM and 18 MiB after cleanup. These are sampled allocations,
not transient peaks. Neither experiment alone measures generation throughput.

### 9.65 M37 end-to-end correctness and performance failure

M37 integrates the resident M31 target and M32 draft into a complete greedy
speculative loop. All three M33 coding prompts reproduce conventional M31
output token IDs exactly. However, the initial implementation reaches only
1.863 tokens/s. Source review identifies rejection-triggered full-prefix
draft replay, inefficient candidate ordering (proposals followed by the
pending authoritative token), separate target correction decode and four
unconditional vocabulary heads. The fourth head is unused in that schedule.

| Metric | M37 |
|---|---:|
| Accepted/proposed draft tokens | 149/216 |
| Acceptance | 68.981% |
| Cycles accepting 0/1/2/3 proposals | 15/7/8/42 |
| Mean emitted tokens/cycle | 2.458 |
| Mean/median/P95 cycle (ms) | 1319.651/499.399/4840.017 |
| Mean draft replay (ms) | 733.539 |
| Mean target verification plus heads (ms) | 307.301 |
| Mean draft generation (ms) | 164.619 |
| Mean target correction (ms) | 94.351 |
| Mean KV commit (ms) | 17.256 |
| Resident/cleanup CMM (MiB) | 4862/18 |

Replay accounts for 55.6% of mean cycle latency. The acceptance histogram
counts accepted proposals, not necessarily returned tokens; the emitted
count must be taken from actual generation accounting, not inferred as
accepted proposals plus cycles. M37 is a correctness milestone and a negative
performance result, not a demonstration of acceleration.

### 9.66 M38 draft rollback

M38 replaces full-prefix draft replay after rejection with logical rollback
to the accepted prefix and processing of the authoritative correction token.
Validation is exact against the replay reference for rejection positions
0–2, repeated rejections and prefixes exceeding 128 tokens. The existing
M37 scheduling and four heads are retained to isolate the change.

| Metric | M37 | M38 |
|---|---:|---:|
| Throughput (tokens/s) | 1.863 | 4.045 |
| Mean cycle (ms) | 1319.651 | 607.787 |
| Median cycle (ms) | 499.399 | 496.451 |
| P95 cycle (ms) | 4840.017 | 784.267 |
| Draft replay or rollback/correction (ms) | 733.539 | 25.503 |

Acceptance and emitted-token statistics are unchanged; all three outputs
remain exact against conventional M31. Resident/cleanup CMM is 4862/18 MiB.
Throughput improves 2.17x, but remains below the earlier 4.270 tokens/s M31
smoke-test rate. The implementation still clears rejected draft slots;
removal of this clearing is a separate, unvalidated optimization.

### 9.67 M39 pending-token-first scheduling

Maintain a target committed prefix excluding the pending authoritative token.
Condition the draft on that token, generate three proposals and verify
[pending, proposal1, proposal2, proposal3] in a single four-position target
pass. Compare each proposal against the preceding row's target prediction.
Commit the pending token and accepted proposal prefix only. Carry the
correction prediction (or the final row prediction on full acceptance) as
the next pending token, eliminating a separate target correction decode.
Use validated draft rollback and catch-up to maintain alignment. Handle EOS
and output limits without counting unreturned tokens.

M39 reports exact generated IDs on all three prompts and passes the M38
rollback validation cases. Acceptance is 120/174 (68.966%), with 0/1/2/3
accepted proposals in 11/7/7/33 cycles. Mean emitted tokens/cycle is 3.052;
mean draft calls/cycle is 4.017. Mean/median/P95 cycle latency is
554.432/555.958/611.768 ms. Target correction decode is eliminated (0 ms).
End-to-end decode throughput is 5.504 tokens/s, 28.9% above the earlier
M31 sequential smoke-test rate. Resident/cleanup CMM remains 4862/18 MiB.
This is the first reported complete speculative acceleration in this project;
the comparison with the earlier smoke test is not a matched speed trial.

### 9.68 M40 controlled runtime optimization

M40 isolates early vocabulary-head termination (A) and contiguous accepted
KV-prefix commitment (B), then combines them (AB). A executes only the heads
needed to determine the accepted prefix and next pending token. B replaces
individual row copies with a contiguous accepted-prefix copy per K/V tensor
per layer. The M39 schedule, model artifacts and rollback remain unchanged.

| Configuration | Heads/cycle | Mean KV commit (ms) | Mean cycle (ms) | Tokens/s |
|---|---:|---:|---:|---:|
| Baseline | 4.000 | 24.800 | 547.675 | 5.572 |
| A | 3.052 | 24.777 | 522.295 | 5.843 |
| B | 4.000 | 8.835 | 531.319 | 5.744 |
| AB | 3.052 | 8.841 | 506.038 | 6.031 |

All four configurations reproduce conventional M31 token IDs exactly on
all three prompts. Acceptance remains 120/174 (68.966%), emitted tokens/cycle
3.052 and draft calls/cycle 4.017. Resident CMM remains 4862 MiB, leaving
2178 MiB of the reported 7040 MiB total; cleanup returns to 18 MiB.
A saves 25.380 ms and B saves 16.356 ms per cycle. AB saves 41.637 ms,
within 0.099 ms of the sum of the individual savings. The combined matched
throughput gain is 8.24% over the M40 baseline. This is a controlled
configuration comparison, not a statistical confidence interval.

| Historical measured decode result | Tokens/s |
|---|---:|
| Original conventional 7B warm profile | 3.728 |
| M31 sequential smoke test | 4.270 |
| M37 speculative | 1.863 |
| M38 speculative | 4.045 |
| M39 speculative | 5.504 |
| M40 AB speculative | 6.031 |

M40 AB is the new reference speculative implementation. Relative to the
historical sequential rates, the throughput gains are 41.2% over M31 and
61.8% over the original conventional 7B. Those cross-run comparisons are
not controlled quality or matched throughput comparisons. Exact output
preservation is relative to the RTN INT4 M31 target on the tested prompts,
not proof of equivalence to the original quantized or BF16 checkpoint.

### 9.69 Remaining latency budget

At 3.052 emitted tokens/cycle, 8 tokens/s requires 381.5 ms/cycle and
10 tokens/s requires 305.2 ms/cycle. Relative to M40 AB's 506.038 ms, the
required savings are 124.538 ms (24.6%) and 200.838 ms (39.7%).

Using the earlier 27.740 ms single-head timing, the 3.052 heads/cycle
represent approximately 84.7 ms. A hypothetical batched head taking 27.740 ms
would save approximately 56.9 ms and yield about 6.80 tokens/s, holding
all other costs and acceptance fixed. This is not a measured batched-head
result or a guarantee of equivalent logits. Using the earlier draft latency
54.862 ms and 4.017 calls/cycle gives approximately 220.4 ms of draft work.
Draft-only optimization would need to save about 31.0 ms/call to reach 8
or 50.0 ms/call to reach 10. Combining the hypothetical batched head with
about 16.8 ms/call draft savings could reach 8 under the same assumptions.
These estimates combine measurements from different experiments and must
be replaced by matched complete-cycle profiles. No new build is authorized
by this budget.

### 9.70 Active roadmap (historical)

1. M41 (pending): profile M32 draft decode by execution, hidden transfers,
   mask/index uploads, KV copies, head and host overhead. Independently test
   device-resident hidden chaining, logical rollback without zeroing rejected
   slots (including deliberately nonzero masked suffixes), and shared
   device-resident mask/index buffers where existing bindings permit.
   Validate sizes, ownership and lifetimes; require exact draft logits and
   proposals, then exact target output IDs on the three M40 prompts. Combine
   only correct, beneficial changes. Preserve M40 AB as the control.
2. Reassess the measured complete-cycle budget, including draft catch-up.
   Consider a batched vocabulary head only if its expected benefit justifies
   compilation time and owner approval. Do not silently change quantization,
   parallelism, model selection or context capacity.
3. Run matched conventional M31 versus speculative throughput tests and
   independent executable coding evaluation against original 7B and BF16.
   Report raw and normalized scoring separately, prompt processing and time
   to correct solution as well as decode throughput.
4. Revisit practical context of at least 8K. M29 failed strict hidden-state
   equality; the current selective speculative prefix capacities end at 512.
   Validate boundary behavior and fallback before claiming general context
   support. Measure sustained thermals, peak memory, power and energy/token.
5. Retain the minimum 7B capability and 8 tokens/s requirement, preferably
   14B or larger and 10 tokens/s or more, without substantial quality loss.
   Consider alternative hardware if a credible route cannot meet these goals.

LittleBit V1 research remains suspended. Reuse existing compiled artifacts,
conserve implementation-assistant credits and preserve raw evidence. M41
requires no compilation, downloads, installations or quantization changes.
Obtain explicit owner approval before expensive builds or material changes.

### 9.71 M41 draft optimization

M41A/B shared-buffer aliasing in Python failed with invalid-free errors; no valid timing result. Session-owned input ownership was a suspected cause, not independently proven. M41C retains owned buffers and validates logical rollback including nonzero rejected suffixes and repeated rejection. Draft profile: 54.312 ms total, NPU 19.342, KV copies 7.923, H2D 13.668, hidden D2H 4.361, head 8.398, host 0.620 ms. Matched M40 AB control 5.976 versus logical rollback 6.032 tokens/s, exact outputs and proposals. M41D uses D2D copies into owned inputs: isolated draft 53.679 to 48.986 ms; end-to-end 5.926 to 6.204 tokens/s also includes logical rollback, so is not an isolated D2D gain.

M41E defers the last proposal decode until acceptance is known and uses cache-only decode on full acceptance. Matched D2D/rollback control 6.276 versus 6.625 tokens/s; cycle 486.23 to 460.63 ms, draft 173.80 to 148.60 ms, verification 281.44 to 281.26 ms. 25 unnecessary decodes eliminated. Both return 177 exact M31 token IDs, acceptance 68.97%; rollback checks pass and cleanup returns CMM to 18 MiB. The 19-minute benchmark incurred repeated model loads; future tests should reuse resident models where safe. Historical throttle flags do not establish active throttling.

### 9.72 M42 head feasibility

Standalone batched vocabulary projection is suspended: no verified supported generic compiler path reproduces the existing BF16-input S8 head, and no supported extraction of compiled head weights/scales was established. This is not proof of impossibility. Raw combined target/draft BF16 KV payload is 68 KiB/token, or 544 MiB at 8192 tokens, excluding allocation overhead. Existing M29 long-context results remain a negative strict equivalence result.

### 9.73 M44 native runtime

M44A native C++ uses explicit owned AXCL buffers and synchronous execution. All 23 fixed-position vocabulary outputs match Python bitwise. Python 48.654 ms versus native 44.848 ms (22.297 tokens/s). M44B tests four modes with one resident draft load:

| Mode | Mean ms | Tokens/s |
|---|---:|---:|
| Control | 44.5825 | 22.4303 |
| Shared mask/index | 36.5915 | 27.3287 |
| Direct hidden chaining | 41.2867 | 24.2209 |
| Combined | 33.2668 | 30.0600 |

All modes match raw control outputs bitwise; combined also matches the Python reference. Original buffers remain allocated; IO handles are destroyed before shared buffer owners. CMM returns to 18 MiB. This is a fixed sequential draft test, not a full speculative rate.

M44C combines native target and draft, mmap embeddings, tensor contract checks, persistent KV, shared mask/index, direct hidden chaining, contiguous commitment, pending-first scheduling, early heads and deferred last draft decode. No AXModels changed. Reported CMM 4892/7040 MiB (2148 MiB headroom), 45 C snapshot. Three regression prompts match archived M31 IDs exactly:

| Prompt | Returned tokens | Decode tokens/s | Total seconds |
|---|---:|---:|---:|
| add_numbers | 17 | 8.344 | 9.31 |
| task_manager | 80 | 8.014 | 31.76 |
| csv_parser | 80 | 7.442 | 23.09 |
| Aggregate | 177 | 7.774 | — |

Aggregate rate is 17.3% higher than historical M41E and 2.085x original 7B warm profile, not a matched timing comparison. M44C raw logits/proposals and cleanup were not independently tested in the supplied session. Interactive LRU-cache request returns 256 tokens at 8.024 tokens/s, 39.03 s total; truncated output lacks requested tests and is not a functional pass. No general quality claim follows.

### 9.74 API deployment

The operator-supplied source snapshot is retained under `benchmarks/m44c/` with build and deployment instructions. It implements a resident native worker and Python HTTP server, serialized requests, text chat templates, greedy decoding, bearer authentication for LAN exposure, SSE and non-streaming responses. API model ID is `qwen2.5-coder-7b`. API default output limit is 1024; interactive launcher default remains 256 and always validates at startup. At the v0.22 cutoff no sampling or tool calling was implemented; M48 supersedes the tool-calling limitation. HTTP is not encrypted. Keep credentials outside the repository.

An operator API request reports 36 prompt tokens, 512 completion tokens, 67.7975 s decode (7.5519 tokens/s), 74.5757 s total and 7.1876 s first token. Subtraction gives 6.7782 s and 5.311 tokens/s estimated prompt processing, including host overhead. The supplied native source emits only DONE count and decode seconds; the server supports an extended protocol but currently uses its estimated timing fallback. Stop reason is inferred and acceptance counters are unavailable. The target prompt is ingested sequentially; draft uses an initial 128-row prefill followed by sequential ingestion. Speculation is restricted to prefix capacity 512, with conventional fallback. Total request budget is 2047 tokens; boundary behavior and long-context quality are not validated. Direct native prefill timing, reliable stop reasons, acceptance counters and faster prompt processing remain work items.

### 9.75 M45 and 14B roadmap (historical)

M45 applies the M31 groupwise RTN INT4 G128 legacy GPTQ representation to the original 24-layer 0.5B checkpoint (hidden 896, vocabulary 151936). Conversion saves 794 tensors and 459383592 bytes; packed round-trip checks pass. This is not calibrated GPTQ or evidence of acceptance equivalence. Planned/launched compilation uses Pulsar2 7.0-patch1, BF16 hidden, S4 weights, S8 head, KV 1023, prefill 128, AX650, parallel 4, check level 0. Build completion is not yet reported. Preserve the existing draft and compare native speed, tensor contracts, target output IDs, acceptance and complete-cycle throughput before switching. Reuse resident models where safe.

Next revisit 14B with the proven native techniques and newer weight representation. Full residency remains unresolved: previous 42-NPU/6-CPU baseline is 1.838 tokens/s and the old extrapolation exceeds device CMM before head. Calculate weight and cache allocation budget before authorizing a costly build; do not assume 7B gains transfer. Preserve minimum 7B capability, target 8–10 tokens/s and practical 8K context without substantial quality loss. Independent executable coding evaluation, boundary correctness, matched timing, sustained memory/thermal/power evidence remain outstanding. LittleBit research remains suspended. Obtain owner approval before material changes or expensive compilation.

### 9.76 M45 deployment results

The 0.5B RTN INT4 G128 draft build completed in 8 min 24.832 s using the configuration in section 9.75. All 25 AXModels were transferred and checksum-verified by the operator. The new directory is `models/m45_qwen05b_s4_ctx1024`; existing draft embeddings and tokenizer are reused. Compiled size is approximately 347 MiB versus 343 MiB for the original draft. This is not a storage reduction.

The native worker now reports measured combined target/draft prefill time, decode time, accepted/proposed counters and stop reason. Both launchers accept `--draft-model`; the API default remains the original draft unless explicitly selected. The M45 reference validation returned all 177 archived M31 token IDs, at 7.752 tokens/s versus historical M44C 7.774. Cleanup returned to 18 MiB CMM. This does not demonstrate a material draft optimization benefit or broad quality equivalence.

| API run | Prompt tokens | Completion tokens | Decode tokens/s | Stop |
|---|---:|---:|---:|---|
| Original draft, long request 1 | 39 | 1024 | 5.947 | Limit |
| Original draft, long request 2 | 39 | 1024 | 5.952 | Limit |
| M45 draft, long request | 39 | 1007 | 6.073 | EOS |

M45 long request: native prefill 7.28464 s (5.354 tokens/s), decode 165.824 s, total 173.110 s, TTFT 7.683 s; 343/393 proposals accepted (87.28%). The returned binary-search implementation and seven tests appeared complete on inspection but were not executed. The approximately 2% throughput difference is not a matched comparison because output lengths differ. Speculation remains limited to prefix 512; subsequent conventional decoding depresses long-request average throughput. No separate phase timing or matched draft-only speed measurement establishes the cause or size of any M45 gain.

### 9.77 M46–M47 context and larger-model feasibility

M46 is a proposed extension of speculative context, not a completed build. The M29 strict long-context hidden-state mismatch and increasing verification latency remain unresolved. The 8K objective is not met. No new long-context compilation is authorized at this cutoff.

For Qwen2.5-Coder-14B, 48 layers with eight KV heads of dimension 128 require 192 KiB/token of raw BF16 K/V, or 1536 MiB at 8192 tokens. This excludes graph workspaces and allocation overhead. Previous 42-layer CMM and file-size extrapolation do not establish full residency; no verified sub-4-bit or quantized-KV compiler route has been identified. Do not equate AXModel file size with resident weight bytes.

M47 investigates Qwen3.5-9B as an alternative, not a proven replacement for 14B. Its inspected configuration has 32 layers (24 linear-attention and eight full-attention), hidden 4096, intermediate 12288, four full-attention KV heads of dimension 256, vocabulary 248320 and untied embeddings. Raw full-attention BF16 KV is 32 KiB/token (256 MiB at 8K); FP32 recurrent state is approximately 48 MiB plus convolution state. Compiler layout, actual allocation, coding quality and speed are unverified. Hybrid attention may reduce context memory but does not guarantee faster decoding. Upstream small-model m32 verification reports do not establish m4 support or useful 9B speculation.

Candidate `wizardeur/Qwen3.5-9B-GPTQ-marlin` advertises legacy GPTQ, INT4 G128, symmetric, no activation ordering, int32 packing. The index includes quantized major linear-attention projections and full-attention/MLP projections, with separate extra weights. Packing convention and compiler compatibility remain to be verified. The three remote weight files total approximately 10.37 GiB; the operator reported only 37 GiB free on OMEN. HTTP-range tensor-header inventory completed without downloading weight payloads (`experiments/m47/m47_tensor_inventory.json`); the complete inventory has not been supplied for review. No full model download or compilation is recorded. Do not assume vision/MTP removal is compiler-compatible.

### 9.78 M48 tool calling

M48 extends the Python API layer, not the native inference engine or compiled graphs. The original deployed server rejected tools and accepted only text roles. The patch adds `tool_protocol.py` and updates `server.py` to translate OpenAI-style tool definitions and histories into model prompts, parse generated calls, validate basic arguments and return structured `tool_calls` with unique IDs and `finish_reason: tool_calls`. Tool execution remains client-side. Existing authentication, serialized resident-worker access, context limits, model selection and timing metrics are retained. The initial implementation supports one generated call per response, basic rather than full JSON Schema validation, and buffered tool-enabled SSE; broad SDK/agent compatibility is untested.

| Experiment | Prompt tokens | Output tokens | Decode tokens/s | Accepted/proposed | Result |
|---|---:|---:|---:|---:|---|
| M48A prompted JSON tool selection | 70 | 12 | 9.620 | 9/9 | Correct weather tool and Paris argument |
| M48B simulated tool result | 97 | 22 | 7.998 | 16/21 | Correct 7°C, light rain, 85% humidity |
| M48C structured API call | 120 | 24 | 9.525 | 18/18 | Valid function call, null content, tool_calls finish |
| M48D final answer after live tool result | 294 | 38 | 8.006 | 27/36 | Correct live values and units |

M48D completes an actual client-executed external tool round trip. The MacBook calls the resident Pi API, receives `get_weather` with city Paris, queries Open-Meteo geocoding and forecast endpoints, then appends the assistant call and a `role: tool` message referencing its call ID. The returned data at timestamp 2026-12-03T19:45 (provider timestamp as supplied) reports 8.7°C, 83% relative humidity and 4.2 km/h wind. The final model response accurately reproduces these three values and units. These are historical test readings, not a current forecast. External service data were operator-reported, not independently queried by the editor.

M48C native prefill 22.0727 s (5.437 tokens/s), decode 2.5196 s, total 24.5928 s, TTFT 22.4733 s. M48D final stage prefill 57.6302 s (5.101 tokens/s), decode 4.74638 s, total 62.3771 s, TTFT 58.0318 s. The M48C timing is a separate successful request, not a measured first-stage duration for M48D. Prompt ingestion dominates latency; the 100% acceptance observations are short samples, not a general acceptance rate. No new NPU compilation was required. The model does not itself execute external code or access the internet; the client executes an explicitly selected tool. This is one successful real agent interaction, not proof of arbitrary tool reliability or secure autonomous execution.

Reproduce using the existing Pi server with `--draft-model m45_qwen05b_s4_ctx1024`, a bearer key held outside Git, and POST `/v1/chat/completions` with `tools` containing a function definition (`get_weather`, required string `city`), `tool_choice: auto`, `stream: false`. Execute only allowlisted functions with validated arguments, append the returned assistant message and a tool message containing the matching `tool_call_id` and serialized result, then submit the conversation again. Do not commit credentials. HTTP LAN transport remains unencrypted. The operator transferred `native.cpp`, `run.py`, `server.py`, `tool_protocol.py` to OMEN; commit/push completion is not confirmed in supplied evidence.

### 9.79 Engineering priorities (historical; superseded by 9.85)

Preserve the working native 7B API. Prioritize prompt processing, longer-context correctness and practical end-to-end task latency; investigate prefix reuse and chunked prefill without assuming existing graphs support them. Continue M47 header-based feasibility before any costly larger-model build. Obtain owner approval for material configuration changes and compilation. Retain the minimum 7B capability, 8–10 tokens/s objective and practical 8K context. Broad executable coding evaluation, multi-tool tests, context-boundary behavior, matched timing, energy and sustained thermal measurements remain outstanding. LittleBit V1 research remains suspended.

### 9.80 M50D–M50F numerical compression screens

The V2 objective is full 48-layer residency of the original 14B model architecture (with compression where validated), at least 8192 context positions, preferably 16384, a co-resident 0.5B draft and at least 8 generated tokens/s (preferably 10). These are acceptance targets, not achieved results. The 7B service is preserved; Qwen3.5-9B research is suspended because the earlier linear-recurrence correctness test disabled recurrence with its mask. No deletion completion is asserted.

M50D tests ordinary SVD at ranks 1024, 1536 and 2048 with INT4 G128 factors; the tested uniform approach is inadequate. M50E tests activation-RMS-weighted rank 1536. Aggregate MLP relative L2 (fraction, not percent):

| Layer | FP32 factors | INT4 factors |
|---:|---:|---:|
| 4 | 0.036771 | 0.109488 |
| 6 | 0.748394 | 0.763161 |
| 27 | 0.488361 | 0.538562 |
| 42 | 0.879839 | 0.889068 |

M50F tests symmetric round-to-nearest with FP16 group scales: INT2 ternary, INT3 seven levels, INT4 fifteen levels. Aggregate relative L2:

| Layer | INT4 G128 | INT4 G32 | INT3 G128 | INT3 G32 | INT2 G128 | INT2 G32 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | .045329 | .037585 | .064516 | .056516 | .254623 | .147912 |
| 6 | .168250 | .135763 | .380854 | .312210 | 1.188303 | 1.034981 |
| 27 | .120729 | .097300 | .293876 | .220716 | .871115 | .737115 |
| 42 | .188542 | .153819 | .451980 | .367992 | 1.209462 | 1.133583 |

| Format | G128 payload bytes/MLP | G32 payload bytes/MLP |
|---|---:|---:|
| INT4 | 109486080 | 119439360 |
| INT3 | 82944000 | 92897280 |
| INT2 | 56401920 | 66355200 |

These are software quantization and ideal packed payload calculations, not emitted AXModels. Uniform sub-INT4 RTN is not a quality-preserving solution on the tested layers. Even ideal INT3 G128 for every MLP saves only 1215 MiB relative to INT4 G128, before other changes. Native execution is unverified.

### 9.81 M50I–M50J structured pruning

M50I selects SwiGLU channels by summed activation energy or energy multiplied by the squared norm of the corresponding down-projection column. Gate/up rows and down columns are physically sliced in original order. The first 2048 rows of the existing 4096-row diagnostic activations select channels; the remaining 2048 evaluate outputs against the original BF16 weights in FP32 arithmetic. Dense INT4 is evaluated on the same rows. The reused corpus is not an independent final test. Best aggregate INT4 relative L2 (%), across the two selection methods:

| Layer | Dense | 25% removed | 50% removed | 62.96% removed |
|---:|---:|---:|---:|---:|
| 4 | 4.5441 | 4.8877 | 5.0518 | 5.3027 |
| 6 | 16.6677 | 18.1581 | 35.4523 | 53.0432 |
| 27 | 11.7382 | 25.5026 | 37.0661 | 42.9011 |
| 42 | 19.0222 | 48.6971 | 66.8462 | 74.4661 |

At retained widths 10368, 6912 and 5120 the ideal MLP payload is 78.31, 52.21 and 38.67 MiB, versus 104.41 MiB dense. Layer 4's mean-token error nevertheless rises from 18.33% dense to 31.36% at the most aggressive width. Aggregate error alone is insufficient.

M50J extends the screen to layers 1–47 (layer-zero activations absent), with retained widths 13824, 12032, 10368, 8576, 6912 and 5120, all G128-aligned. Two channel-selection methods at each of five reduced widths yield 470 configurations. The operator log contains all 47 rows, with summed reported layer processing time 63.61 s. The allocation chooses the smallest payload satisfying both aggregate and mean-token relative L2 caps relative to matched dense INT4. Layer zero is conservatively retained dense. An initial self-test exposed a payload arithmetic error (`17//32` instead of `33//64` in the weight-count multiplier); the corrected multiplier includes one FP16 scale per 128 weights. The initial all-layer preflight stopped before screening because layer zero was absent.

| Allowed relative error increase | Pruned layers | Saved MiB | Full transformer MiB | Excess over budget MiB |
|---:|---:|---:|---:|---:|
| 5% | 6 | 198.193 | 6298.682 | 2377.682 |
| 10% | 7 | 262.002 | 6234.873 | 2313.873 |
| 20% | 8 | 302.607 | 6194.268 | 2273.268 |
| 30% | 10 | 369.316 | 6127.559 | 2206.559 |
| 50% | 10 | 420.557 | 6076.318 | 2155.318 |

At 10% the selected layers are 1–6 and 8. At 50% they are 1–8, 46 and 47; none of layers 9–45 qualifies even at the smallest tested removal. Layer 2 supports 62.96% removal with aggregate/mean-token errors of approximately 19.69%/22.77%, versus 18.82%/21.96% dense. Even the permissive 50% cap recovers only 16.3% of the required payload savings. Retain selective early-layer pruning as a secondary optimization; reject broad pruning as the primary solution under these tested criteria. These caps are local reconstruction diagnostics, not bounds on model-level quality.

### 9.82 M50K compensated pruning

M50K refits the reduced down projection around its sliced original weights W0 by ridge regression, minimizing squared output reconstruction error plus lambda times squared distance from W0. The sample-space dual avoids solving a large underdetermined channel-space system. Channel selection and initial fitting use 1536 rows, regularization selection uses 512 separate rows, final fitting uses the first 2048 rows, and evaluation uses the remaining 2048. Six regularization strengths and the uncompensated control are compared. Quantization-aware fitting uses quantized gate/up activations before fitting down; the final down weights are quantized to INT4 G128. FP32-fit controls also undergo final quantization. No gradient training or compilation is required.

Best aggregate INT4 relative L2 (%) across selection methods, uncompensated to quantization-aware compensated:

| Layer | 25% removed | 50% removed | 62.96% removed |
|---:|---:|---:|---:|
| 4 | 4.893 → 4.484 | 5.085 → 4.671 | 5.694 → 5.359 |
| 6 | 18.353 → 17.584 | 38.176 → 37.894 | 62.127 → 62.156 |
| 27 | 25.894 → 25.643 | 37.724 → 37.375 | 43.189 → 42.826 |
| 42 | 48.567 → 48.733 | 67.003 → 67.310 | 74.707 → 75.077 |

Best entries may use different selection methods; they are not all paired method-specific improvements. Layer 4 at 25% removal reaches mean-token error 16.08%; at 50% it reaches 20.72%. Layer 42 compensation worsens both metrics for all tested configurations. Summed reported layer time is 14.90 s. Compensation is retained as a selective technique, not a general recovery mechanism. The evaluation rows have already informed earlier experiments; a fresh independent final evaluation is required. No full-model compensated allocation or physical savings are established.

### 9.83 Corrected memory budget

For hidden dimension 5120, intermediate width 13824, 40 query heads, eight KV heads and head dimension 128, the three MLP matrices contain 212336640 weights per layer. Q/O each contain 5120² weights and K/V each contain 5120 × 1024, totaling 62914560 attention weights. With four-bit weights and one FP16 scale per 128 weights, ideal payload is 33/64 bytes per weight.

| Component | MiB |
|---|---:|
| MLP per layer | 104.4140625 |
| Attention per layer | 30.9375 |
| 48 MLPs | 5011.875 |
| 48 attention sets | 1485 |
| Dense transformer total | 6496.875 |
| Device CMM capacity | 7040 |
| Target 8192-position FP16/BF16 KV reserve | 1536 |
| Output head reserve | 815 |
| Draft reserve | 512 |
| Other overhead reserve (including idle baseline) | 256 |
| Available transformer budget | 3921 |
| Required savings | 2575.875 |

The KV estimate is 48 × 2 × 1024 × 8192 × 2 bytes. At 16384 positions it doubles to 3072 MiB, reducing the same provisional transformer budget to 2385 MiB. Head, draft and overhead are planning reserves, not measured allocations for this configuration. Compiler padding, scratch, cache duplication and metadata may increase residency. Host embeddings are assumed. The corrected attention payload supersedes the earlier V2 estimate of approximately 1160 MiB. With attention unchanged, the 8K deficit is 51.4% of dense MLP payload. After the 10% pruning allocation, a further 37.11% of the remaining transformer payload must be removed. Neither full residency nor speed follows from these calculations.

### 9.84 M50G and M50L–M50M hardware feasibility

M50G generic compiler inspection (7.x) identified prequantized input options but did not demonstrate INT2/INT3 execution or resident compression. M50L audits the existing Pulsar2 4.2 container without compiling or modifying it. `pulsar2 llm_build --help` exposes transformer weight choices fp16, bf16, fp32, s8, s4, fp8_e5m2 and fp8_e4m3; the post head exposes bf16, s8 and the two FP8 types. S4 is the lowest exposed LLM weight precision. `common.proto` does not enumerate even S4, so absence of lower types there is not proof of hardware impossibility. Generic `build` exposes `QuantONNX`, `QuantAxModel` and `compiler.enable_data_soft_compression`; `build_config.proto` additionally exposes quantized operator processors, constant processors, custom operators and subgraph compiler settings. None demonstrates a packed low-bit NPU execution path. The soft-compression flag is also present in the ISP schema; its tensor scope and resident behavior are unknown. Readable-source searches return no relevant implementation detail; a PyArmor runtime and compiled backend libraries are present. No protected implementation was bypassed.

M50M proposes two matched builds of the real layer-27 gate projection (5120 × 13824, INT4 G128, one decode token, theoretical 34.8047 MiB weight payload), differing only in soft compression. Compare file size, resident and sampled peak CMM, numerical equivalence and latency in isolated runtime sessions. Owner approval was obtained, but neither build started. Historical Section 4 reports only about 0.23% AXModel file savings from soft compression of static INT8 factors; Section 9.9 records an unsuccessful standalone INT4 conversion. The dedicated LLM interface does not expose the generic soft-compression flag. No supported bridge to the native S4 projection path has been established. M50M is therefore deferred pending a credible route; prior INT8 evidence does not rule out S4 resident compression. Disk size, resident allocation and inference traffic must remain separate measurements.

### 9.85 Historical V2 research priorities (superseded by 9.92)

Preserve M44C/M45/M48 7B service and its existing artifacts. Research targets only Qwen2.5-Coder-14B-Instruct on one AX8850; do not resume the suspended 9B recurrence path or V1 training. Seek a hardware-compatible compression representation with credible payload and latency budgets before additional large numerical screens or compilation. Retain selective pruning and compensation as secondary options. Require measured all-layer residency, resident draft, at least 8K context, strict sequential/speculative correctness, independent executable coding evaluation and matched complete-cycle throughput of at least 8 tokens/s (preferably 10). 16K context is desirable, not mandatory. M29 long-context equivalence remains unresolved. No superiority of 14B over the deployed 7B is established by these local diagnostics. No new downloads, installations, firmware changes, purchases, deletion or material configuration changes without owner approval; historically used parallel=4 for approved compilation (superseded by M51A safety finding in 9.87). No production service changes are authorized by this research revision.

### 9.86 M50N–M50O shared bases and joint budget

M50N tested adjacent pairs (4,5), (26,27), (41,42), shared rank 2048 across each of the three MLP projections. Shared INT4 payload was 90.234 MiB/pair versus 85.852 MiB for independent factors at ranks 1664/1664/1280 and 208.828 MiB dense. Shared INT4 aggregate relative L2 by layer was 0.3163/0.6054/0.8397/0.6596/0.8932/0.9044. Even FP32 shared factors gave 0.2896–0.8978 error. Reject this configuration; no physical sharing demonstrated. Independent L4 INT4 mean-token error was anomalously high (29.409 as a ratio); cause unverified. No matched dense control in this experiment.

M50O enumerated 432 theoretical allocations, 130 fitting the assumed budget. Inputs: CMM 7040 MiB, draft 512, overhead 256, head 815 or hypothetical 415, context 8K/16K, KV 16/8 bits, attention and MLP 4/3/2 bits, pruning caps 0/5/10/20/30/50% relative error increase. No INT4 MLP scenario fits. At 8K, INT3 attention and MLP, INT8 KV, 415 MiB head and 10% pruning cap, projected total is 6674.389 MiB, slack 365.611 MiB. All sub-INT4, reduced-head and compressed-KV assumptions are hypothetical; no physical feasibility claim. The earlier raw INT4 budget is 6496.875 MiB transformer payload versus 3921 MiB available, requiring 2575.875 MiB saving (51.396% of MLP payload). Attention is 1485 MiB and MLP 5011.875 MiB at G128 with FP16 scales.

### 9.87 M51A native 14B compilation and safety

Four original layers 4/6/27/42 were extracted and renumbered 0–3 in `checkpoints/m51a_qwen14b_probe`, with original non-layer tensors and mapping. This is an isolated probe, not a meaningful four-layer language model. Pulsar2 7.0-patch1 (29f4c81a), BF16 hidden, native S4 weights, S8 head, AX650, KV length 8191, prefill 4, prior capacities 4/128/512. Parallel 4 caused global host OOM, killed Chrome processes and one compiler worker, and produced no compiled layers. Owner approved stopping and restarting at parallel 2. Successful output `compiled/m51a_qwen14b_m4_ctx8192_p2`, exit 0; build 42m41s layers plus 12m48s head, checks complete, about 66m after preparation. Four layer files ~163 MiB each, head ~815 MiB. Minimum available RAM 8662 MiB over 65 samples. **Use parallel 2 for approved 14B 8K compilation; do not silently restore parallel 4.** No additional compilation authorized.

### 9.88 M51B physical residency, timing and numerical diagnostics

RPi transferred models to `~/m51b_models/`. Single layer 27 file 162.776 MiB, session load ~3.06s, CMM 18 to 214 MiB, cleanup 18. Cumulative four-layer and head load: 18 → 214 → 410 → 607 → 803 → 1618 MiB; increments 196/196/197/196/815 MiB. Mean layer increment 196.25 MiB. Projected 48 layers 9420 MiB, plus measured head 815, conservative draft 512, overhead 256 and idle 18 = 11021 MiB, deficit 3981 MiB. Available layer budget 5439 MiB or 113.3125 MiB/layer; required reduction 42.26% of measured layer increment. This is extrapolation from four sessions, not full residency; do not double count presumed session KV. Exact extra runtime allocations remain unmeasured.

Group 0 BF16 K/V each [1,8191,1024], hidden [1,1,5120], mask [1,1,8192], uint32 indices; outputs only new K/V rows and hidden. Group 1 initial width 4; groups 2/3/4 width 4 with prior capacities 4/128/512. Full 8K four-token verification was not compiled. Raw KV 4096 bytes/token/layer, 1535.8125 MiB for 48 layers at 8191 positions.

M51B-D synthetic timing, 3 warmups/10 samples: mean of four layer median decode execution at 8191 ~12.741 ms; width-four execution at cap 4/128/512 ~8.666/8.698/8.833 ms. At cap512 wall ~16.57 ms including H2D ~7.08 and D2H ~0.65. Extrapolated 48-layer execution-only sequential ~1.64 t/s; four-position verification ~9.43 positions/s, or ~5.03 including full uploads. Neither is complete-cycle generation; head, draft, acceptance, cache commit and long verification excluded. At four emitted tokens/cycle, 8 t/s allows 500 ms, leaving ~76 ms after 424 ms transformer execution. Hidden mismatch 0.943–1.442% relative L2 in all 12 comparisons, K/V exact, finite outputs. Not proven harmless.

E1–E9: repeat deterministic; empty prefix first row exact, self-only attention all rows exact; multi-position attention implicated, not a proven compiler defect. CPU reference on synthetic native-generated prefixes gave G128 hidden error ~44.9–46.2% versus native; per-row S4 all seven projections improved to ~9.7–11.5%. V coordinate probes favor per-row symmetric maxabs/7 (0.857% error versus ~20.4% G128). Native K/V substitution and fitted scaling reduce reference mismatch but do not establish bit-exact reference. Dense signed probe validation K/V fitted scale ~0.98; corrected K error ~1.0–1.1%, V ~0.9%; sparse small-amplitude K anomaly ~25%, unresolved. No universal correction or proof of exact quantizer for all matrices. Diagnostics closed; no further compiler reverse engineering planned. All reported cleanup returned to 18 MiB.

### 9.89 M52 shared gate/up encoder and nonlinear fitting

M52A shared rank2048 versus independent rank1664, layer27, dense down, reused coding activations. Dense G128 aggregate/mean-token L2 0.11752/0.18073; shared FP32 0.38447/0.61553, shared INT4 0.41369/0.65625, independent INT4 0.49531/0.68354. Shared payload 71,098,368 bytes (35.06% saving), independent 69,003,264 bytes. Shared representation improves on independent factors but fails quality and storage gates. Conditional residual dictionaries (AARD) remain conceptual, not tested; all resident residuals must count toward storage.

M52B ARM nonlinear encoder fitting retained initial encoder after unstable validation updates; G128 aggregate 0.413703 → 0.408426 with down compensation, per-row 0.526964 → 0.501562 but mean-token error worsened. M52B-R1 on OMEN bounded relative updates 1e-5/1e-4/1e-3, 32 steps, validation 0.407177 → best 0.400887 at step4 of 1e-4. Matched initial/selected FP32 0.385179/0.380249, G128 0.414534/0.411480, per-row 0.528925/0.528309. Dense G128 0.117382. Reject tested static shared dictionary approach as primary route; not a universal impossibility result. No physical factor execution demonstrated.

### 9.90 M53 mixed precision and corrective audit

Copilot-assisted M53A tested layers4/6/27/42, INT2/3 bulk and INT4 group/row allocation. Best mixed INT3/4 aggregate errors ~0.0444/0.2610/0.2068/0.3604. Original M53B audit found wrong teacher target (quantized output fitted to itself), incorrectly labelled GPTQ block regression, missing final requantization and incomplete scale/metadata accounting. Original M53B is superseded, not evidence against correctly implemented compensation.

M53-R1 corrects teacher residual, removes GPTQ label, fixes precision masks, rounds scales to FP16 and requantizes compensated weights; FP32 fits diagnostic only. Folded scaling modifies original unquantized weights then requantizes, not exactly equivalent to unfurled quantized scaling. Reported matched aggregate results:

| Layer | Dense G128 | Uniform INT3 | Mixed 40% INT4 | Selected compensated | Mean token mixed → compensated |
|---|---:|---:|---:|---:|---:|
|4|0.04544|0.06142|0.04625|0.04267|0.26521 → 0.41327|
|6|0.16668|0.37994|0.26629|0.26962|0.30906 → 0.29361|
|27|0.11738|0.28648|0.20698|0.19710|0.32848 → 0.31340|
|42|0.19022|0.45664|0.36065|0.34720|0.35316 → 0.33877|

Layer4 aggregate improvement conceals large token-error degradation; layer6 aggregate regresses. Validation selection on aggregate alone is insufficient. Reported payload 96,422,592 bytes (91.956 MiB) per MLP including scales/mask/indices/header, ~11.93% saving vs dense G128; hypothetical all-layer saving ~598 MiB. No actual packed decoder or native mixed precision. Corrected experiment accepted as preliminary numerical evidence, M53 closed; M53C/D not justified. Historical test.pt reuse precludes independent final evaluation. Prior audit identified scale underflow edge case, incomplete self-tests and missing explicit resource preflight. GPU compensation ~7.86s total, peak allocated/reserved ~3762/3950 MiB. Source archives `m53_audit.tar.gz`, `m53_r1_audit.tar.gz` include scripts/results; no independent hardware reproduction.

### 9.91 M54A KV feasibility and reconciled physical budget

Read-only Copilot report `training/logs/M54A_REPORT.md` (4 Dec) identifies no independent KV dtype option in llm_build/llm_build2. Observed LLM KV BF16; generic QuantAxModel S8/U8 IO and S8/S16 AxQuantizedMatMul are reported, but native compressed GQA and S4 IO are unverified. Datatype enums do not establish hardware support. External compressed storage requires BF16 expansion for current graphs. Caller-owned C++ IO, D2D slot writes and exact-size shared buffers have prior evidence; prefix aliasing remains untested. Python wrapper ownership failures remain a warning.

M54A uses historical measured draft 399 MiB (M32), rather than conservative 512 MiB, and excludes idle/overhead. Its 10634 MiB baseline and 3594 MiB deficit therefore differ from M51B's 11021/3981. Subtracting theoretical KV 1536 from projected layer residency gives 7884 MiB residual; this subtraction is an optimistic accounting assumption, not isolated physical allocation. With head and 399 MiB draft, no-KV total 9098 MiB (2058 excess), INT8 KV 9866, INT4 KV 9482. Even eliminating all KV cannot close the projected gap. Preserve conservative M51B budget for design gates. M54A's 96 MiB potential prefix alias saving assumes 48 dedicated cap512 K/V buffers; D2D latency benefit ~10–18 ms is projected, not measured for 14B. Its additional ~25 MiB other verification-buffer estimate is not independently reconciled; do not treat as measured. Custom S8 attention and aliasing experiments deferred; no new compilation approved. M54A report source references are operator/Copilot evidence, not a fresh SDK audit by editor.

### 9.92 Active M55 structured operator research (approved, results pending)

Owner requested more radical architecture exploration. Keep source Qwen2.5-Coder-14B-Instruct, 48 resident layers, one AX8850, 8K minimum/16K desirable, resident 0.5B draft, ≥8 t/s preferably 10, preserve coding capability. Architectural changes do not silently relax these constraints. M55A sum of Kronecker products, M55B block-diagonal stages with mixing/permutations, M55C butterfly/block-butterfly stages. These are established mathematical families, not novelty claims. M55D shared nonlinear primitives and M55E hardware-aware distillation are future hypotheses only, not authorized execution.

For gate/up W[13824,5120], example A[108,40] and B[128,128] give 20,704 parameters/term vs 70,778,880 dense. Matrix-free identity Y=B X A^T (column-major vectorization), with equivalent row-major formulation as appropriate; verify against explicit small matrices. Full rank possible but does not imply good approximation. Per-term MACs depend on multiplication order: B X first costs 655,360 + 552,960 = 1,208,320; A-side first costs 552,960 + 1,769,472 = 2,322,432. Thus 64 terms already exceed dense MACs even with cheaper order; screen compute before fitting. Down dimensions reversed. Include padding, FP16 scales, metadata, intermediate memory, sequential depth and actual graph operations; no dense materialization in timed inference. Generic native S4 factor graph remains unverified.

Copilot task: M55-0 analytical gate, then A terms1/2/4/8/16/32/64 and higher only justified, factors64/128/256 where divisible; B blocks128/256/512/1024, 2–3 stages; C scalar and block variants with rectangular padding accounted. Start L27, matched original BF16 weights in FP32, dense G128 and per-row INT4 controls, FP32 and final INT4 structured outputs. Disjoint fit/validation/eval, reused data disclosed; aggregate and mean token L2, percentiles and mean token cosine. Advance to L4/6/42 only if ≥55% theoretical payload reduction (or compelling complementary mechanism), credible compute/depth and both errors ≤1.25× matched dense baseline. No all-layer screen yet. These gates are engineering choices, not capability guarantees. 30-minute benchmark budget, sequential GPU trials, ≥8 GiB available RAM/VRAM, 75% allocator cap, monitor resources. Self-tests for factorized equivalence, rectangular shapes, counts, scales, finite values, actual splits, teacher targets and compressed structure. New files `experiments/m55/`, M55_REPORT.md and audit archive with all helpers/results. No installs/downloads/compilation/deletion/config changes/production edits/commit/push. Await report and independently audit before next stage.

### 9.93 M60–M60B zero-compile hybrid components and 0.5B CPU draft

M60 and M60B (`benchmarks/m60/M60_REPORT.md`, `M60B_REPORT.md`) validated the three CPU/C++ building blocks for hybrid 14B speculative execution without running Pulsar2 compilation:

- **Native C++ 1K sequential 14B hybrid (`native_14b_hybrid.cpp`):** Replicated the 42-NPU + 6-CPU 1K baseline with exact `18/18` token match against M59C, `RESET_REPRO_MATCH=PASS`, `6,660 MiB / 7,040 MiB` peak CMM (`18 MiB` idle post-cleanup), and **`1.946 tok/s`** (`513.957 ms/tok`, `5.141 s` `lru_cache` TTFT, `0.013 ms/tok` orchestration overhead) at 2 threads.
- **Pi 5 CPU 0.5B INT4 draft (`export_draft_05b_int4.cpp`, `bench_draft_05b_cpu.cpp`):** Exported `Qwen2.5-Coder-0.5B-Instruct` to block-32 asymmetric-signed INT4 (`309,011,968` B / `294.70 MiB`, reusing mmap'd BF16 embeddings). At 2 threads on Pi 5, measured **`35.154 tok/s`** full decode (`28.446 ms/tok`, `21.729 ms/tok` cache-only), `360,512 kB` (`352.1 MiB`) host RSS, **`0 MiB` AX8850 CMM**, and coherent Python output matching `17/17` tokens before EOS on `add_numbers`.
- **NEON + OpenMP batched CPU tail & head (`bench_tail_batch4.cpp`, `bench_tail_batch4_neon_attn.cpp`):** At 4 threads (`pos=64`), 6-layer batch-4 tail ran in `134.104 ms` (`2.706×` speedup vs 4× batch-1) and batch-4 CPU head ran in `55.861 ms` (`2.910×`). Vectorizing GQA attention with NEON + OpenMP (`max_abs_diff = 7.45e-9` scalar vs NEON attention, `0.0` full layer) cut `pos=512` 6-layer batch-4 tail from `204.624 ms` to **`156.304 ms`** (`6.519 ms` attention; `179.966 ms` at `pos=1024`, `200.579 ms` at `pos=2048`).
- **0.5B INT4 → 14B coding acceptance (`bench_acceptance_14b.cpp`):** Replayed exact M41E deferred-last-proposal speculative scheduling against all 5 M41 coding traces (`363` visible / `368` total tokens, `EXACT_TRACE_MATCH=PASS`). Measured `m4` (`k=3`): `89.333%` (`268/300`, `3.630 vis/cyc`, `106.546 ms` draft/cyc); `m6` (`k=5`): `88.235%` (`300/340`, `5.338 vis/cyc`, `161.879 ms` draft/cyc); `m8` (`k=7`): `77.945%` (`311/399`, `6.368 vis/cyc`, `219.734 ms` draft/cyc).

### 9.94 M61 two-layer parallel-2 probes and native KV prefix-aliasing

M61 (`benchmarks/m61/M61_REPORT.md`) compiled 2-layer `vocab_size=256` probes under `littlebit-pulsar2-v7` `--parallel 2` (peak OMEN RAM `22,138 MiB` used / `9,529 MiB` minimum available out of `31,668 MiB`), ran batch-6 CPU timings, and tested native C++ KV prefix-aliasing (`test_kv_alias.cpp`):

- **Unaliased 2-layer probes on Pi (`bench_m61_probe.cpp`):** `2K m4` (`cap=512, 1920`, `16m47s` build) took `173.50 MiB/layer` post-IO and `8.775 ms` exec at `cap=512`; `4K m4` (`cap=512, 2048, 3968`, `20m59s` build) took `202.00 MiB/layer` unaliased and `8.767 / 12.063 / 17.112 ms` exec; `2K m6` (`cap=512, 1920`, `16m24s` build) took `173.50 MiB/layer` unaliased and `9.350 / 13.927 ms` exec (`rel_l2 = 0.000`).
- **Batch-6 NEON tail & head (`bench_tail_batch6_neon_attn.cpp`):** `SELF_TEST max_abs_diff = 0`; 6-layer `Tail6_NEON_b6` at 4 threads took `165.502 ms` (`pos=64`), `244.650 ms` (`pos=512`), `231.265 ms` (`pos=1024`), and `258.865 ms` (`pos=2048`); dense batch-6 LM head took `104.823 ms`.
- **Native KV prefix-aliasing (`test_kv_alias.cpp`):** Binding verification groups (`g >= 2`) directly to `group 0`'s caller-owned `K_cache` and `V_cache` device buffers (`axclrtEngineDestroyIO` before buffer free) reduced `4K` per-layer CMM from `202.0` to **`176.500 MiB/layer`** (raising the 7,040 MiB cap from `33` to **`38 NPU layers + 10 CPU layers`** at `6,725 MiB` est.) and `2K m6` from `173.5` to `164.000 MiB/layer` (`41 + 7`), with **`0` bit diffs** and zero prefix mutation under non-zero masked suffix perturbations (`18 MiB` idle cleanup verified).

### 9.95 M62 full 48-layer 4K m6 deployment and measured throughput

M62 (`benchmarks/m62/M62_REPORT.md`) authorized Option A at **4K context (`4,095` tokens) with `m6` (`k=5`) verification**: `38` NPU layers (`0..37`) compiled on OMEN (`--kv_cache_len 4095 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 2048 --last_kv_cache_len 3968 --chip AX650 --parallel 2 --check_level 0`, `6h 32m 04s`, `rc=0`, peak OMEN RAM `22,000 MiB` used / `9,667 MiB` min available, `6,319,034,930` B total across 38 `.axmodel` files) plus layers `38..41` exported to INT4 via `export_tail_layers.cpp` (`0 / 16,384,000` byte diff check on `layer_42/q_proj.bin`), combining with `42..47`, `cpu_head_int4`, and the 4K 0.5B CPU draft.

Measured end-to-end results on Pi 5 + AX8850 (`native_14b_m6_4k.cpp`, logs `pi_self_test_cpu.log` and `pi_m62_4k_m6.log`):

- **CMM & cleanup:** `idle = 18 MiB`, `loaded = 6,095 MiB`, **`aliased post-IO = 6,718 MiB / 7,040 MiB`**, `caps=[4095, 0, 512, 2048, 3968]`; post-run AXCL teardown returned to **`18 MiB`** (`44°C`, `throttled=0x50000` historical only).
- **5-prompt coding suite (`p1`–`p5`, `227` prompt tokens, `363` generated tokens):**
  - **Decode throughput:** **`5.388 tok/s`** (`67.376 s` total, `69` cycles, **`5.261`** visible tokens/cycle, **`86.667%`** draft acceptance `299/345`), a **`2.77×` speedup** over M60's `1.946 tok/s` 1K sequential runtime at `4×` context length.
  - **Prefill throughput:** **`5.642 tok/s`** aggregate chunked-6 prefill (`40.235 s` incl. draft prefill; `6.29–7.18 tok/s` on `p2`–`p5`).
  - **Cycle breakdown (`976.459 ms` mean):** NPU `353.388 ms`, KV D2D commit `10.353 ms`, 10-layer CPU tail `346.089 ms`, early-stopping `b4+b2` CPU head `104.491 ms` (`5.623` avg rows), 0.5B CPU draft `162.136 ms`.
  - **Accuracy & repeatability:** `362 / 363` generated tokens matched the `42+6` 1K reference (`p1`–`p4` 100% exact; `p5` differed only at `pos 12` `"\n"` vs `"\n\n"` in a valid `OrderedDict` `LRUCache`), and `RESET_REPRO=PASS`.
- **Long-context 4K probes:** `512`-token prompt measured **`7.413 tok/s`** prefill (`69.065 s`) and **`4.739 tok/s`** decode (`20.256 s`, `80/80` accept); `1,500`-token prompt measured **`5.938 tok/s`** prefill (`252.604 s`) and **`4.350 tok/s`** decode (`22.068 s`, `80/80` accept).

### 9.96 M62 OpenAI-compatible HTTP API and tool-calling validation

A persistent OpenAI-compatible HTTP server (`benchmarks/m62/m62_worker.cpp`, `m62_server.py`, `tool_protocol.py`, `serve_14b_m6_4k.sh`, `README.md`) wraps `Full14BM6Engine` behind `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (non-streaming and per-cycle SSE streaming, plus `tools` / `tool_choice` / `role: "tool"` history via `tool_protocol.py`), and `POST /shutdown` (restoring `18 MiB` idle CMM). Live HTTP tests from OMEN against `192.168.1.60:8080` measured:

- **Coding chat test (`merge_sorted`, `49` prompt → `96` completion tokens):** `4.148 tok/s` cold first-request prefill (`11.813 s`), **`4.853 tok/s`** decode (`19.782 s`, `22` cycles, `4.364 tok/cyc`, `71.818%` accept).
- **Two-turn `get_weather("Paris")` tool round trip:**
  - **Turn 1 (`119` prompt → `24` completion tokens):** returned `finish_reason: "tool_calls"` with `name: "get_weather"`, `arguments: "{\"city\": \"Paris\"}"` at `5.388 tok/s` prefill (`22.087 s`) and **`6.343 tok/s`** decode (`3.783 s`, `4` cycles, `100.0%` accept `20/20`).
  - **Turn 2 (`183` prompt → `16` completion tokens with `role: "tool"` JSON weather payload):** returned `finish_reason: "stop"` (`"The weather in Paris is partly cloudy with a temperature of 14°C."`) at **`7.661 tok/s`** prefill (`23.887 s`) and **`4.505 tok/s`** decode (`3.552 s`, `65.0%` accept `13/20`).

## 10. Reproducibility

The following paths refer to the experimenter's existing `~/dev/littlebit.axcl` workspace, not files bundled with this report. Preserve the original scripts, checkpoints and logs before publication. The commands below reconstruct the build and benchmark workflow using those existing files.

### V2 numerical screening reproduction (v0.24)

Existing OMEN GPU container, `/workspace`, existing evaluation environment and checkpoint/activation files. Reported commands (scripts under `experiments/m50/`):

```bash
cd /workspace
evaluation/.venv/bin/python -u experiments/m50/m50i_prune.py --layers 4 6 27 42 --output experiments/m50/m50i.json
evaluation/.venv/bin/python -u experiments/m50/m50k_compensate.py --output experiments/m50/m50k.json
evaluation/.venv/bin/python -u experiments/m50/m50j_prune.py --layers $(seq 1 47) --output experiments/m50/m50j.json
```

Use the corrected M50J script and a fresh output path if the original result already exists. The 47-layer run intentionally excludes missing layer zero; a full-48 completion flag is not expected. M50I/J/K reuse `m50d_screen.py`. Evidence consists of operator transcripts, selected scripts and reported result paths; raw JSON files were not independently audited for this revision. The M50J allocation was reconstructed from the supplied terminal log. Hardware audit reproduction: `pulsar2 --help`, `pulsar2 build --help`, `pulsar2 llm_build --help`, and read-only inspection of `/opt/pulsar2/yamain/config/{build_config,common}.proto`. No M50M build command is established.

### Build environment (x86-64 workstation)

``` bash
docker run --rm -it --gpus all --shm-size=8g \
  -v "$HOME/dev/littlebit.axcl:/workspace" \
  -w /workspace pulsar2:4.2
```

GPU access is optional for CPU compilation and required for the reported CUDA training. The Docker image must already be loaded. For the standard UINT8 fused graph:

``` bash
pulsar2 build --input models/binary_fused_u8.onnx \
  --config configs/binary_fused_u8.json \
  --output_dir compiled/binary_fused_u8 \
  --output_name binary_fused_u8.axmodel \
  --quant.device cpu --compiler.npu_perf true
```

The baseline calibration config uses `model_type: ONNX`, `target_hardware: AX650`, `npu_mode: NPU1`, MinMax, 64 Numpy samples per input, and `compiler.check: 0`. Packed calibration samples are UINT8; activation samples are FP32. For the direct S8 graph:

``` bash
python3 export/binary_fused_s8lut.py
pulsar2 build --input models/binary_fused_s8lut.onnx \
  --config configs/binary_fused_s8lut.json \
  --output_dir compiled/binary_fused_s8lut \
  --output_name binary_fused_s8lut.axmodel \
  --compiler.npu_perf true
```

Direct compilation config:

``` json
{"model_type":"QuantAxModel","target_hardware":"AX650",
 "npu_mode":"NPU1","compiler":{"check":0}}
```

Inspect `compiler/debug/subgraph_npu_0/b1/op_profile.csv` in the output directory. Transfer the AXModel to the Pi's `models/` directory, then run:

``` bash
cd ~/dev/littlebit.axcl
PY="$HOME/dev/lcm-lora-sdv1-5/.venv/bin/python"
"$PY" -u benchmarks/test_binary_fused_s8lut.py \
  2>&1 | tee benchmarks/binary_fused_s8lut_npu.log
```

### Scaling reproduction (v0.2)

Run `python3 export/binary_s8lut_scale.py` in the compiler container to generate resized graphs. For the adjusted 1024 and blocked 2048 variants, the following reproduces the graph edits from those resized inputs:

``` python
import math
import onnx
for n in (1024, 2048):
    m = onnx.load(f"models/binary_s8lut_{n}.onnx")
    suffix = "scaled" if n == 1024 else "blocked"
    if n == 2048:
        v = next(v for v in m.graph.input if v.name == "packed")
        dims = v.type.tensor_type.shape.dim
        del dims[:]
        for size in (1, 16, 32768):
            dims.add().dim_value = size
    for node in m.graph.node:
        for a in node.attribute:
            if ((node.op_type == "AxQuantizedMatMul" and a.name == "output_scales")
                or (node.op_type == "AxDequantizeLinear" and a.name == "input_scales")):
                a.floats[0] *= math.sqrt(n / 512)
    del m.graph.value_info[:]
    onnx.save(m, f"models/binary_s8lut_{n}_{suffix}.onnx")
```

``` bash
for NAME in binary_s8lut_1024_scaled binary_s8lut_2048_blocked; do
  mkdir -p "compiled/$NAME"
  pulsar2 build --input "models/$NAME.onnx" \
    --config configs/binary_fused_s8lut.json \
    --output_dir "compiled/$NAME" --output_name "$NAME.axmodel" \
    --compiler.npu_perf true > "compiled/$NAME/build.log" 2>&1
done
```

Transfer the adjusted 1024 AXModel to the Pi and run `benchmarks/test_binary_s8lut_1024_scaled.py` using the same Python environment as above. For 2048 testing, the host must reshape the packed UINT8 input to `[1, 16, 32768]` while retaining the original row-major reference matrix ordering. The blocked 2048 benchmark was subsequently executed successfully.

Additional evidence paths: `export/binary_s8lut_scale.py`, `benchmarks/binary_s8lut_1024_npu.log`, `benchmarks/binary_s8lut_1024_scaled_npu.log`, `compiled/binary_s8lut_2048/build.log`, and `compiled/binary_s8lut_2048_blocked/build.log`.

### Resident and tiled reproduction (v0.3)

On the Pi, use the existing `~/dev/lcm-lora-sdv1-5/.venv/bin/python` interpreter from the workspace root. Run `benchmarks/test_binary_s8lut_2048_blocked.py`, `benchmarks/test_resident_weights.py`, `benchmarks/test_resident_profile.py`, `benchmarks/test_rect_resident.py`, `benchmarks/test_sustained_npu.py` and `benchmarks/test_tiled_resident.py`. The wrappers are `runtime/resident_weights.py`, `runtime/resident_profile.py` and `runtime/resident_tiled.py`. Monitor the sustained run separately using `watch -n 0.5 /usr/bin/axcl/axcl-smi`.

On OMEN in the Pulsar2 container, run `python3 export/binary_tiled.py`, then build with `pulsar2 build --input models/binary_tiled_2048.onnx --config configs/binary_fused_s8lut.json --output_dir compiled/binary_tiled_2048 --output_name binary_tiled_2048.axmodel --compiler.npu_perf true`. Transfer the resulting AXModel to the Pi workspace `models/` directory. Run `python3 export/prepare_gate14b_tiles.py` on OMEN to produce `models/gate14b_tiled_weights.npz`.

Additional logs: `benchmarks/binary_s8lut_2048_blocked_npu.log`, `benchmarks/resident_weights_npu.log`, `benchmarks/resident_profile_npu.log`, `benchmarks/rect_resident_npu.log`, `benchmarks/tiled_resident_npu.log`, and `compiled/binary_tiled_2048/build.log`. The sustained and tile-preparation results were supplied as terminal output. These paths are reported workspace paths, not bundled or independently audited artifacts.

### Evidence inventory

  ------------------------------------------------------------------------------------------
  Workspace path                                     Purpose
  -------------------------------------------------- ---------------------------------------
  `export/littlebit_linear.py`                       Synthetic dense/factorized comparison

  `benchmarks/test_littlebit2_14b.py`                Real projection initialization

  `benchmarks/itq_convergence_14b_results.json`      ITQ convergence

  `training/train_projection_14b.py`                 Projection QAT

  `training/evaluation/gate_proj_14b_history.json`   Training validation history

  `export/export_trained_14b.py`                     Packed checkpoint recovery and export

  `benchmarks/gate14b_npu_results.log`               Trained projection hardware test

  `runtime/littlebit_llm.py`                         Conventional S4 coding runtime

  `benchmarks/coding_test_01.log`                    Coding smoke test

  `export/binary_unpack_bulk.py`                     Decoder scaling

  `export/binary_fused_matmul.py`                    Dynamic fused graph

  `export/binary_fused_s8lut.py`                     Quantized intermediate modification

  `benchmarks/binary_fused_u8_npu.log`               UINT8 baseline

  `benchmarks/binary_fused_s8lut_npu.log`            Optimized hardware result
  ------------------------------------------------------------------------------------------

For publication, archive exact compiler configs, model and script hashes, random seeds, raw timings, software versions and device conditions. The report is based on experiment logs and source excerpts shared during development; the full workspace was not independently audited. The listed commands are a reproduction guide, not a self-contained executable release.

### M23 evidence index

| Workspace path | Evidence |
|---|---|
| `research/m22c_energy_aware/M22F_REPORT.md` | Faithful joint QAT, operation-aware gate objectives and dense down compensation |
| `research/m22c_energy_aware/M22G_REPORT.md` | Layer-04 sensitivity objectives and difficult-layer activation recovery |
| `research/m22c_energy_aware/M22H_REPORT.md` | Replayed layer-06/layer-42 datasets and matched difficult-layer results |
| `research/m22c_energy_aware/M22I_REPORT.md` | FP32 low-rank controls and representation-gap diagnostics |
| `research/m22c_energy_aware/M22J_REPORT.md` | Activation-fitted and diagonally balanced Joint-ITQ comparisons |
| `research/m22c_energy_aware/M22K_REPORT.md` | Alternating STE and scale-only controls |
| `research/m22c_energy_aware/M22L_REPORT.md` | Storage-constrained rank, nonuniform allocation and two-bit codebook screen |
| `research/m22c_energy_aware/M22M_REPORT.md` | Two-bit initialization root-cause and bounded CPU diagnostics |
| `research/m22c_energy_aware/M23_INITIAL_RESULTS.md` | Finalized five-sequence teacher-forced screen and paired HumanEval diagnostic |
| `research/m22c_energy_aware/M23_HYBRID_PARETO_RESULTS.md` | Authoritative 32-sequence recovered-corpus Pareto screen and storage audit |
| `M23_VENDOR_RUNTIME_AUDIT.md` | Read-only AX-LLM branch/revision audit and runtime decision |
| `M23_PHYSICAL_HYBRID_REPORT.md` | Layer-47 physical integration, numerical verification and matched baseline |
| `M23_PHYSICAL_SCALING_REPORT.md` | Corrected persistent-KV timing and six-instance allocation test |
| `CONVENTIONAL_14B_COMPILATION_PLAN.md` | Conventional build, CMM residency estimate and context decision |
| `research/m22c_energy_aware/M22_CHECKPOINT_CLEANUP_LEDGER.md` | Exact deletion set, hashes, retained evidence and post-cleanup verification |
| `runtime/qwen14b_hybrid_persistent_kv.py` | Accepted conventional physical baseline runtime |

The M23 evidence cutoff is **2 December 2026**. Reports retain their own
historical experiment cutoffs; later unfinalized artifacts and in-progress
experiments are excluded from this revision.

## 11. Limitations and future work

### Active conventional deployment work

1. Expand source diversity and report file-level uncertainty; the current held-out set uses only three files. Treat the examined test subset as development data; collect a fresh file-disjoint final test set.
2. Latent restoration and hybrid MLP quality improvements are suspended LittleBit research, not active conventional deployment work.
3. Reuse resident graph shapes where compatible; verify buffer sizes and avoid overwriting resident inputs. Replace private AXCL bindings with documented interfaces if feasible.
4. Establish alternative execution feasibility and complete-cycle latency budgets. Gather expansion and LittleBit mixed precision remain suspended. Do not extrapolate single-projection fidelity into coding accuracy.
5. Repeat hardware sessions, verify post-exit cleanup, measure peak memory, power and raw timing distributions; evaluate perplexity and executable coding tasks before deployment claims.
6. Complete literature, authorship and licensing review. LittleBit repository identifies CC BY-NC 4.0; commercial permission must not be assumed.
7. Paging-free 42-layer residency and repeated generation are now demonstrated. Validate full CPU layer and actual-hidden-state head fidelity, inspect raw telemetry, complete matched 256-token coding evaluations, profile the latency gap, and measure longer-context and sustained thermal/power behavior. Retain distinct raw benchmark outputs.
8. Power, energy per token and sustained thermal behavior are not yet
   measured for the conventional deployment candidates. Dynamic vendor
   loading is source-audited but not benchmarked on this deployment.
9. Conventional 14B full residency values near 7560 MiB are extrapolations
   from measured 42-layer CMM and exact layer file sizes. They exclude the
   accelerator output head and are not a measured full-residency result.
10. Conventional 7B compilation and fully resident deployment are complete.
    Independent coding quality, longer contexts and sustained energy remain
    unverified. M34B validates full-model m4 verification for one sequence, but
    complete speculative generation is now demonstrated on three prompts by
    M37–M40. M29 failed strict long-context hidden-state equality. M40 AB
    reaches 6.031 tokens/s historically. M44C reaches 7.774 tokens/s on three
    reference prompts and 8.024 on one interactive response; sustained 8
    tokens/s is not established. M45 build and reference validation are complete; no material matched throughput gain is established.
    Broader output equivalence, matched throughput, context-boundary fallback
    and independent target coding quality remain unverified.

### Active V2 limitations

Current v0.25: M51 physical probe results are isolated, full 8K speculative verification not compiled, hidden mismatch unresolved. M53 packed storage is hypothetical; M54A cache subtraction is not measured. M55 results pending. See 9.86–9.92.

The numerical screens use reused development activations and local MLP reconstruction metrics, not independent end-to-end coding scores. Ideal packed payload is not physical CMM. The 47-layer allocation assumes dense layer zero, and no compensated all-layer allocation has been measured. Sub-INT4 execution, resident soft compression, full 14B residency with draft, 8K/16K correctness, throughput and energy remain unverified. M50M is deferred, not a negative physical result.

### Suspended LittleBit V1 research opportunities

11. The standardized compact archives are software deployment artifacts, not
    proof of physical full-model NPU deployment. Layer zero remains legacy and
    is not included in the standardized 01–47 storage ratio.
12. Selective dense-INT4/LittleBit software hybrids have been built and
    evaluated, and the single-tail-layer physical experiment is complete.
    Full physical selective-hybrid deployment remains unverified; theoretical
    payload accounting must not be read as measured resident RAM or CMM.
13. The accepted 42-NPU/6-CPU physical baseline is conventional and does not
    validate full-model LittleBit integration. Single-layer physical
    integration is complete, but multi-layer selective deployment remains
    unverified and is not an active priority.
14. HumanEval remains a partial diagnostic with a high malformed-output rate
    and unresolved prompting/extraction methodology. The 26 matched tasks
    cannot establish a LittleBit advantage over BF16 or select a model.
15. M22 activation-tail, spectral and objective results are bounded evidence.
    The retained test split is development evidence for these diagnostics;
    full-model sensitivity, a larger file-disjoint corpus and independent
    coding validation remain outstanding.
16. Faithful M22F retraining requires continuous latent factors and complete
    training/activation state. Cleaned train/validation tensors and deleted
    checkpoints cannot be inferred from packed deployment files.
17. The 32-sequence Pareto results are teacher-forced measurements. The final
    five-task functional evaluation is pending and cannot establish a coding
    success rate or statistical equivalence.
18. The layer-47 physical hybrid proves one-layer mixed execution and
    numerical agreement, not multi-layer LittleBit deployment or a full-model
    quality result. Six-instance allocation feasibility is an isolated
    capacity test.

19. M48 establishes one successful live client-side tool interaction. Full schema validation, multiple calls, tool failure handling, streaming interoperability, prompt injection resistance and agent reliability remain unverified. Prompt processing dominates the observed agent latency.

## 12. Conclusion

Current v0.25 decision: preserve working 7B deployment, close tested M52/M53 primary approaches, defer KV experiments, and screen M55 structured operators under joint memory, compute and quality gates. No full 14B deployment or coding equivalence established.

LittleBit has demonstrated substantial MLP weight compression, packed-factor
execution and successful physical one-layer execution on AX8850. Those are
real engineering achievements. However, the completed M23 recovered-corpus
Pareto screen shows a significant model-level penalty for uniform aggressive
binary factorization: LittleBit V1 target NLL is 2.095555, while full dense
INT4 reaches 1.394926 and recovers 97.90% of the V1 deficit. Conventional
INT4 is a much stronger quality baseline than the original research plan
anticipated.

The current physical evidence does not show a deployment advantage from
LittleBit. Corrected persistent-KV timing is 1.838 tokens/s and 544.15
ms/token for the conventional runtime versus 1.600 tokens/s and 624.97
ms/token for the layer-47 hybrid, with CMM increasing from 6658 to 6680 MiB.
Six independent LittleBit instances fit in an isolated allocation test, but
that does not establish full-model integration, lower CMM, higher throughput
or lower energy. Serialized MLP savings are not whole-model savings and have
not translated into equivalent deployment-resource savings.

Further LittleBit V1 training and split-layer engineering remain suspended.
The fully resident conventional 7B model is a working baseline at 3.728
tokens/s in the warm profile, but its approximately 4.26 tokens/s runtime-only
ceiling falls short of the owner's minimum 8 tokens/s. M24–M26 show that native chaining, compiler upgrade alone and the faster
prequantized-format sequential probe are insufficient to meet the target.
M27–M28 establish four-token verification with bitwise agreement on tested
individual layers and variable-prefix masking through capacity 512. The
measured 139–140 MiB incremental single-layer CMM supports further study.
The active direction is speculative decoding, not further target-model
downsizing. M31 establishes a fully resident RTN INT4 target at 4.27 tokens/s;
M32 establishes a fast 0.5B draft; M33 demonstrates co-residency and promising
coding-trace agreement. M34B establishes full-model bitwise verification
for one sequence, and M34C identifies substantial redundant transfer cost.
M35–M36 reduce verification overhead without recompilation. M37 establishes
end-to-end greedy output equality but exposes costly draft replay. M38
eliminates full-prefix replay, M39 eliminates separate target correction
decode, and M40 independently validates early heads and contiguous KV commits.
The resulting M40 AB runtime reaches 6.031 tokens/s with exact token-ID
agreement against M31 on three coding prompts and 4862 MiB sampled resident
CMM. The matched M40 baseline is 5.572 tokens/s; the historical M31 and
original 7B rates are 4.270 and 3.728 tokens/s respectively. These results
establish a working speculative acceleration strategy, not broad coding
quality equivalence. M41E reaches 6.625 tokens/s; M44C reaches 7.774 tokens/s across three
reference prompts and 8.024 tokens/s on one interactive response. The
API now supports structured tool calls and one successful live client-executed weather interaction (M48). Sustained 8–10 tokens/s remains unverified. M45 is deployed but has not demonstrated a material matched speed gain; M47 investigates larger-model feasibility without a full build. Independent coding quality,
longer-context equivalence, matched sequential throughput and sustained
energy remain outstanding. Alternative hardware remains an option if a
credible execution strategy cannot meet the requirement. Time to a correct
coding solution, practical context, stable memory, thermal behavior and
measured energy remain the governing objectives.

The current V2 research direction is distinct from the suspended V1 programme and the preserved 7B deployment. M50D–M50K reject the tested uniform low-rank, low-bit RTN and broad structured-pruning strategies as sufficient solutions. Selective early-layer pruning and compensation remain useful candidates, but the 10% allocation still exceeds the provisional 8K transformer budget by 2313.873 MiB. M50L exposes no supported sub-INT4 LLM weight option in Pulsar2 4.2; M50M remains deferred. Hardware-compatible compression and complete-cycle latency feasibility are prerequisites for further major investment. No new V2 physical deployment or coding-quality claim is made.

## References and provenance

These are upstream project and documentation links used or identified during development, not an exhaustive or independently verified scholarly bibliography. Exact paper metadata and related-work citations should be added before formal submission.

1.  SamsungLabs, [LittleBit repository](https://github.com/SamsungLabs/LittleBit), inspected revision `ef9ec70`; LittleBit and LittleBit-2 implementation and README.
2.  M5Stack, [LLM-8850AI card documentation](https://docs.m5stack.com/en/compute/llm_8850_card/overview).
3.  AXERA-TECH, [Pulsar2 4.2 distribution](https://huggingface.co/AXERA-TECH/Pulsar2/tree/main/4.2) and [compiler documentation](https://pulsar2-docs.readthedocs.io/en/latest/).
4.  Qwen, [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct), [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) and [Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct).
5.  AXERA-TECH, [Qwen3-1.7B deployment](https://huggingface.co/AXERA-TECH/Qwen3-1.7B), reference runtime and model layout.
6.  PiSugar, [LLM8850 integration wiki](https://github.com/PiSugar/whisplay-ai-chatbot/wiki/LLM8850-Integration), contextual integration reference; wiki contents were not independently retrieved.

**Revision history:** v0.1 --- initial experimental record through the verified 512 × 512 S8-LUT hardware benchmark.

**v0.2** --- added 1024² scaling and output-scale correction, the 2048² AxCast failure and successful blocked compilation, compiler memory estimates, reproduction steps and revised performance projections. Original v0.1 measurements retained.

**v0.3** --- added blocked hardware validation, resident buffers, sustained execution, rectangular and explicit tiled comparisons, trained factor tile preparation, and updated limitations and reproduction steps.

**v0.4** — completed packed projection execution, calibration, unseen-input validation, physical CMM comparison, genuine activation extraction, dataset generation and fresh real QAT. Warm-start QAT and new hardware deployment were pending at that historical cutoff.

### v0.4 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `export/build_gate14b_factors.py` | Build full V/U tiled graphs |
| `export/calibrate_gate14b_factors.py` | Earlier synthetic checkpoint calibration |
| `runtime/gate14b_calibrated.py` | Resident packed projection |
| `benchmarks/gate14b_calibrated_npu.log` | Physical accuracy and latency |
| `benchmarks/gate14b_unseen_results.json` | 100 unseen Gaussian inputs |
| `benchmarks/measure_gate14b_memory.py` | Packed CMM and sustained benchmark |
| `benchmarks/measure_gate14b_int8_memory.py` | Static comparison |
| `training/extract_coding_activations.py` | Lightweight extractor |
| `training/validate_activation_extractor.py` | Bit-exact equivalence |
| `training/build_activation_dataset.py` | Dataset and manifests |
| `training/activations/real_coding_v1/summary.json` | Dataset statistics |
| `training/evaluate_real_baseline.py` | Nested checkpoint baseline |
| `training/train_projection_14b_real.py` | Fresh real QAT |
| `training/evaluation/gate_proj_14b_real_history.json` | Validation history |
| `training/logs/gate_proj_14b_real_qat.log` | Completed training log |
| `training/train_projection_14b_resume.py` | Warm-start experiment, completed in v0.5 |

**v0.5** — completed warm-start comparison, independent software test, real-QAT export, training-only calibration, physical validation of all 4,096 held-out activations, and integrated MLP design with latent checkpoint preservation.

### v0.5 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `training/evaluation/gate_proj_14b_resume_history.json` | Warm-start convergence |
| `training/evaluate_real_test.py` | Independent software evaluation |
| `training/evaluation/real_activation_test_results.json` | Six-checkpoint comparison |
| `models/real_qat_v1/gate_proj_14b_packed.npz` | Selected packed checkpoint |
| `export/calibrate_real_qat.py` | Training-only scale search |
| `models/real_qat_v1/calibration_results.json` | Selected scales |
| `export/prepare_real_qat_tiles.py` | Tile packing validation |
| `export/build_real_qat_calibration.py` | QuantAxModel graph calibration |
| `training/logs/real_qat_compile_V.log`, `training/logs/real_qat_compile_U.log` | Compiler logs |
| `export/prepare_real_qat_reference.py` | Full held-out reference export |
| `runtime/gate14b_real.py` | New resident runtime |
| `benchmarks/test_gate14b_real.py` | Physical evaluation |
| `benchmarks/gate14b_real_npu.log` | Physical raw log |
| `benchmarks/gate14b_real_npu_results.json` | Physical summary and SMI snapshots |
| `training/train_up_proj_14b_real.py` | Next experiment, script verified |

On OMEN, with the existing GPU container and workspace, run the reference export and compile the calibrated graphs with `configs/binary_fused_s8lut.json`, target AX650/NPU1. Transfer both AXModels, tiled weights and reference archive to the Pi under `models/real_qat_v1/`. On the Pi:

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
~/dev/lcm-lora-sdv1-5/.venv/bin/python -u benchmarks/test_gate14b_real.py \
  2>&1 | tee benchmarks/gate14b_real_npu.log
/usr/bin/axcl/axcl-smi
```

Historical v0.5 evidence cutoff: 30 November 2026 local time, after physical gate validation and verification of the up-projection training script. Container timestamps may show 1 December. The supplied physical benchmark transcript (`Pasted text(20261130-190452).txt`) records the final metrics and all three passing checks; compiler transcript (`Pasted text(20261130-182406).txt`) records compiled artifacts. Earlier results are retained from v0.4 and the development conversation. No independent execution, full workspace audit, external literature verification or up-projection training result is claimed for this revision.


**v0.6** — added completed up QAT and software evaluation, latent checkpoint format, simultaneous physical gate/up residency, SwiGLU error amplification, joint calibration simulation, updated decision gates and scaling limits. Historical measurements retained.

### v0.6 reproduction and evidence additions

| Workspace path | Purpose / status |
|---|---|
| `training/train_up_proj_14b_real.py` | Completed up QAT |
| `training/checkpoints/up_proj_14b_real_best.pt` | Validation-selected step 900 |
| `training/evaluate_up_proj_test.py` | 4096-row software test |
| `training/evaluation/up_proj_14b_test_results.json` | Test metrics |
| `export/calibrate_up_qat.py` | Individual up calibration |
| `models/up_qat_v1/calibration_results.json` | Up scales |
| `export/prepare_tiles_up_qat.py` | Packed tile export |
| `export/build_calibration_up_qat.py` | Up factor graph generation |
| `export/prepare_reference_up_qat.py` | Up reference archive |
| `runtime/up14b_real.py` | Up resident runtime |
| `benchmarks/test_swiglu_resident.py` | Completed paired hardware evaluation |
| `benchmarks/swiglu_resident.log` | Physical transcript |
| `benchmarks/swiglu_resident_results.json` | Physical summary |
| `benchmarks/diagnose_swiglu.py` | Diagnostic script generated |
| `export/calibrate_swiglu_joint.py` | Completed GPU joint calibration |
| `training/logs/swiglu_joint_calibration.log` | Joint search transcript |
| `models/swiglu_joint_v1/joint_calibration_results.json` | Eight scales and verification metrics |
| `export/build_swiglu_joint.py` | Proposed graph generation, execution pending |
| `run_swiglu_joint.sh` | Proposed four-graph compilation, execution pending |

Pi paired benchmark:

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
~/dev/lcm-lora-sdv1-5/.venv/bin/python -u benchmarks/test_swiglu_resident.py \
  2>&1 | tee benchmarks/swiglu_resident.log
```

OMEN GPU container, from `/workspace`:

```bash
set -o pipefail
python3 -u export/calibrate_swiglu_joint.py \
  2>&1 | tee training/logs/swiglu_joint_calibration.log
# Next steps, not yet verified:
python3 -u export/build_swiglu_joint.py
./run_swiglu_joint.sh 2>&1 | tee benchmarks/swiglu_joint_compile.log
```

Current v0.6 evidence cutoff: after the completed joint calibration GPU transcript and before reported joint graph compilation or physical validation. New results are based on supplied terminal output and development records, not independent execution by the report editor. The original workspace, source licenses and bibliography remain unaudited. No standalone 4096-row up hardware result is asserted without its transcript.

**v0.7** — physical joint calibration and standalone up validation, hardware-aware activation preparation, dense-down baseline and controlled down QAT design. Historical v0.6 pending statements in the revision history describe that earlier cutoff only.

### v0.7 reproduction and evidence additions

| Workspace path | Purpose / status |
|---|---|
| `compiled/swiglu_joint_v1/{gate,up}/{V,U}/` | Four compiled joint AXModels |
| `runtime/gate14b_joint.py`, `runtime/up14b_joint.py` | Joint resident runtime variants |
| `benchmarks/up14b_real_npu_results.json` | Standalone up physical metrics |
| `benchmarks/swiglu_diagnostics.json` | Matched original calibration diagnostic |
| `benchmarks/test_swiglu_joint.py` | Joint physical regression |
| `benchmarks/swiglu_joint_results.json` | Joint physical results and checks |
| `training/swiglu_simulator.py` | Extracted simulator |
| `training/prepare_down_activations.py` | Completed preparation |
| `training/activations/swiglu_joint_v1/{train,validation}.pt` | Aligned FP32 tensors |
| `training/activations/swiglu_joint_v1/preparation_results.json` | Dense-down baseline |
| `training/build_down_training.py` | Proposed generator supplied to operator |
| `training/train_down_proj_14b_{conventional,compensating}.py` | Training runs underway, results pending |
| `training/evaluation/down_proj_14b_comparison.json` | Expected comparison output, pending |

Pi reproduction (existing environment):

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
~/dev/lcm-lora-sdv1-5/.venv/bin/python -u benchmarks/test_swiglu_joint.py \
  2>&1 | tee benchmarks/swiglu_joint_npu.log
```

OMEN GPU container reproduction (existing mounted workspace):

```bash
cd /workspace
set -o pipefail
python3 -u training/prepare_down_activations.py \
  2>&1 | tee training/logs/down_activation_preparation.log
python3 training/build_down_training.py
python3 -u training/train_down_proj_14b_conventional.py \
  2>&1 | tee training/logs/down_proj_14b_conventional.log
python3 -u training/train_down_proj_14b_compensating.py \
  2>&1 | tee training/logs/down_proj_14b_compensating.log
```

Evidence cutoff: 30 November 2026 local time, after completed activation preparation and while down QAT is reported running. Sources: supplied terminal transcripts `Pasted text(20261130-192625).txt` (up hardware), `Pasted text(20261130-193525).txt` (compilation), `Pasted text(20261130-193829).txt` (deployment), `Pasted text(20261130-193941).txt` (physical regression), `Pasted text(20261130-194351).txt` (training and simulator source), and the subsequent activation preparation terminal output in the development conversation. No independent execution or workspace audit was performed by the report editor. Fresh held-out evaluation, literature and licensing audit remain outstanding.


**v0.8** — completed down QAT and dense control, weight-only quantization, physical INT8 and residual down experiments, complete hybrid MLP validation, revised memory budget, experimental S4 checkpoint and live compiler profiling. Earlier revision-history pending statements are historical.

### v0.8 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `training/train_down_proj_14b_dense_compensating.py` | Dense control |
| `training/checkpoints/down_proj_14b_dense_compensating_best.pt` | Selected dense weights |
| `training/evaluation/dense_down_quantization_results.json` | Weight-only simulation |
| `export/export_dense_down.py` | Static ONNX export |
| `compiled/dense_down_int8/quant/quant_axmodel.onnx` | Compiler quantized graph |
| `export/calibrate_dense_down_residual_v2.py` | Two-pass calibration |
| `runtime/dense_down_residual.py` | Physical residual runtime |
| `runtime/hybrid_mlp_v1.py` | Integrated MLP |
| `benchmarks/hybrid_mlp_v1_results.json` | Physical metrics |
| `benchmarks/hybrid_mlp_v1.log` | Physical transcript |
| `export/prepare_s4_layer0.py` | Experimental checkpoint creation |
| `checkpoints/Qwen2.5-Coder-14B-S4-Layer0/` | Completed checkpoint |
| `training/logs/qwen_coder_14b_s4_layer0.log` | Ongoing compilation |

Pi benchmark (existing environment):

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
~/dev/lcm-lora-sdv1-5/.venv/bin/python -u benchmarks/test_hybrid_mlp_v1.py \
  2>&1 | tee benchmarks/hybrid_mlp_v1.log
```

OMEN GPU container (existing workspace):

```bash
cd /workspace
export FLOAT_MATMUL_USE_CONV_EU=1
set -o pipefail
pulsar2 llm_build \
  --input_path checkpoints/Qwen2.5-Coder-14B-S4-Layer0 \
  --output_path compiled/qwen_coder_14b_s4_layer0 \
  --hidden_state_type bf16 --weight_type s4 \
  --kv_cache_len 127 --prefill_len 128 --chip AX650 \
  --parallel 1 --check_level 0 \
  2>&1 | tee training/logs/qwen_coder_14b_s4_layer0.log
```

OMEN host profiling (replace PID with current compiler PID):

```bash
docker top littlebit-pulsar2-gpu -eo pid,ppid,pcpu,pmem,etime,nlwp,args
sudo "$HOME/.local/bin/py-spy" dump --pid 2611688
sudo "$HOME/.local/bin/py-spy" top --pid 2611688
```

Evidence cutoff: 30 November 2026 local time, after the supplied py-spy 0.4.4 dump and 300-sample profile, while S4 compilation is ongoing. Results are reported from operator terminal output and development records; no independent execution or complete workspace audit by the report editor. Existing validation data have informed design choices; a fresh independent final evaluation is required. Bibliography, licenses and authorship remain to be reviewed.

### v0.9 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `export/binary_fused_fp32.py` | Direct FP32 packed MatMul |
| `benchmarks/test_binary_fused_fp32.py` | Matched accumulator validation |
| `export/build_swiglu_fp32.py` | Four factor graph conversions |
| `benchmarks/swiglu_fp32_results.log` | Physical SwiGLU regression |
| `benchmarks/swiglu_joint_npu.log` | Preserved U8 baseline log |
| `export/build_dense_down_fp32.py` | Direct FP32 FC graph |
| `benchmarks/dense_down_fp32_results.log` | Four-method physical validation |
| `runtime/dense_down_fp32.py` | Dynamic residual runtime |
| `runtime/hybrid_mlp_v2.py` | Integrated v2 |
| `benchmarks/hybrid_mlp_v2_results.json` | Final integrated metrics |
| `benchmarks/hybrid_mlp_v2_results.log` | Final physical transcript |
| `benchmarks/test_s4_chain.py` | Four-layer residency |

```bash
cd ~/dev/littlebit.axcl
set -o pipefail
PYTHONPATH="$PWD" ~/dev/lcm-lora-sdv1-5/.venv/bin/python -u \
  benchmarks/test_hybrid_mlp_v2.py 2>&1 | tee benchmarks/hybrid_mlp_v2_results.log
```

Updated evidence cutoff: 30 November 2026, after the completed v2 benchmark. Earlier cutoff statements describe historical revisions. New measurements are operator-reported terminal results, not independently reproduced by the editor. The original source is preserved except for targeted version, abstract, conclusion and added sections.


### v0.10 reproduction and evidence additions

OMEN compiler container, original checkpoint:

```bash
cd /workspace
unset FLOAT_MATMUL_USE_CONV_EU
set -o pipefail
pulsar2 llm_build --input_path checkpoints/Qwen2.5-Coder-14B-Instruct \
  --output_path compiled/qwen_coder_14b_s4_ctx1024 \
  --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 \
  --kv_cache_len 1023 --prefill_len 128 --chip AX650 --parallel 4 --check_level 0 \
  2>&1 | tee training/logs/qwen_coder_14b_s4_ctx1024.log
python export/export_14b_embeddings.py
```

Transfer compiled artifacts and tokenizer to `models/qwen_coder_14b_s4_ctx1024/` on Pi; tokenizer files belong in its `tokenizer/` subdirectory. On Pi:

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
~/dev/lcm-lora-sdv1-5/.venv/bin/python -u runtime/qwen14b_paged.py \
  --resident-layers 35 --max-new-tokens 24 --repeat 1 \
  2>&1 | tee benchmarks/qwen14b_paged.log
```

Evidence paths: `results/physical_14b/qwen14b_paged_run1.json` and `qwen14b_paged.log` copied to OMEN; `evaluation/results/baseline_14b.json`, `hybrid_layer0_14b.json`; GPU scripts `evaluation/test_14b_baseline.py`, `evaluation/test_14b_hybrid.py`, `evaluation/hybrid_layer0.py`. GPU evaluation uses the isolated evaluation virtual environment with Accelerate 1.4.0. No independent rerun or full source audit was performed by the editor.

Release policy: publish reviewed documentation and independently authored scripts first; preserve upstream attribution and review CC BY-NC 4.0 obligations, base model terms, dataset provenance and compiler artifact redistribution before distributing weights or AXModels. Keep raw logs private until checked for credentials and personal information. Hugging Face releases should distinguish complete conventional S4 deployment from the layer-zero LittleBit patch. Authorship remains for owner approval. Repository: https://github.com/stevef1uk/littlebit.axcl . Evidence cutoff: 1 December 2026, after the successful physical generation and result transfer.


### v0.11 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `export/export_cpu_head_int4.py` | Real output head export |
| `export/export_cpu_layers_int4.py` | Layers 42–47 export |
| `runtime/cpu_head_int4.cpp`, `runtime/cpu_head_int4.py` | Native head and ctypes wrapper |
| `runtime/cpu_matvec_int4.cpp` | General native matrix-vector kernel |
| `runtime/qwen14b_cpu_head.py` | Physical CPU-head smoke test |
| `benchmarks/bench_int4_head.cpp` | Synthetic head benchmark |
| `benchmarks/test_cpu_head_int4.py` | Real-weight head benchmark |
| `benchmarks/test_cpu_transformer_int4.py` | Synthetic seven-projection benchmark |
| `benchmarks/qwen14b_cpu_head.log` | Physical smoke-test transcript |
| `models/cpu_head_int4/`, `models/cpu_layers_int4/` | Local packed weights and checksums |
| `AGENTS.md`, `docs/HANDOVER.md`, `docs/NEXT_TASK.md` | Codex implementation handover |

OMEN compiler container, existing workspace (exports already completed; rerun only if needed):

```bash
cd /workspace
python export/export_cpu_head_int4.py
python export/export_cpu_layers_int4.py
```

Pi, existing environment (no package upgrades):

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=~/dev/lcm-lora-sdv1-5/.venv/bin/python
g++ -O3 -std=c++17 -mcpu=cortex-a76+dotprod -fopenmp -shared -fPIC \
  runtime/cpu_head_int4.cpp -o runtime/libcpu_head_int4.so
g++ -O3 -std=c++17 -mcpu=cortex-a76+dotprod -fopenmp -shared -fPIC \
  runtime/cpu_matvec_int4.cpp -o runtime/libcpu_matvec_int4.so
(cd models/cpu_head_int4 && sha256sum -c SHA256SUMS)
(cd models/cpu_layers_int4 && sha256sum -c SHA256SUMS)
"$PY" -u benchmarks/test_cpu_head_int4.py
"$PY" -u benchmarks/test_cpu_transformer_int4.py
```

Historical CPU-head smoke test used `runtime/qwen14b_cpu_head.py --resident-layers 48 --max-new-tokens 4 --repeat 1` with the conservative budget stopping at 40 layers. Before rerunning, fix or isolate its potentially colliding result path. Preserve the original baseline on OMEN. At the v0.11 cutoff no paging-free benchmark command was available; see the v0.12 evidence additions below.

Evidence cutoff: 1 December 2026, after verified six-layer transfer, source synchronization and Codex handover installation. New results derive from operator-reported terminal outputs and development records; no independent execution or complete source audit by the report editor. The original report is retained except for targeted version, abstract, decision gates, limitations and conclusion updates and the new sections. Licensing and authorship restrictions from v0.10 remain unchanged. No model weights or binaries are included with this report.

### v0.12 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `runtime/cpu_transformer_int4.py` | Complete CPU decoder implementation |
| `runtime/qwen14b_hybrid_cpu.py` | Paging-free heterogeneous runtime |
| `docs/RESULTS_HYBRID_CPU_20261201.md` | Detailed operator-reported results |
| `benchmarks/raw_qwen14b_hybrid_20261201_telemetry.log` | Reported raw telemetry log |
| `benchmarks/` | Timestamped result JSON files, reported copied to OMEN |

Evidence cutoff: operator-provided Copilot findings dated 1 December 2026, following the five-prompt pass. The report editor has not independently inspected the new source, raw telemetry or detailed results file, nor rerun hardware tests. Exact CLI arguments must be obtained from the runtime or detailed report rather than invented. Existing v0.11 historical evidence is retained. Licensing and authorship restrictions remain unchanged.


### v0.13 reproduction and evidence additions

| Workspace path | Purpose |
|---|---|
| `runtime/qwen14b_profile.py` | Conventional decode profiling |
| `runtime/qwen14b_hybrid_persistent_kv.py` | Separate persistent-cache runtime |
| `benchmarks/qwen14b_profile_20261201_123246.json` | Profile evidence |
| `benchmarks/kv_compare_conventional_20261201_124658.npz` | Conventional logits |
| `benchmarks/kv_compare_persistent_20261201_124952.npz` | Persistent logits |
| `training/build_layer_activation_dataset.py` | Manifest replay |
| `training/train_layer_projection.py` | Independent QAT |
| `training/train_layer_swiglu_joint.py` | Joint functional QAT |
| `training/evaluate_layer_residual_fp32.py` | Residual simulation |
| `training/evaluate_layer_complete_mlp.py` | Complete isolated MLP evaluation |
| `training/compressed_mlp.py` | Reusable compressed MLP |
| `training/prepare_progressive_two_layers.py` | Progressive dataset |
| `training/train_progressive_down.py` | Progressive down training |
| `training/evaluate_progressive_heldout.py` | Cumulative held-out comparison |
| `training/evaluation/progressive_two_layers_heldout_v1/results.json` | A–E comparison results |
| `training/evaluation/layer_01/down_proj_progressive_v1/summary.json` | Progressive training summary |
| `training/evaluation/layer_01/swiglu_joint_v1/complete_mlp_test_v1.json` | Isolated MLP results |
| `evaluation/test_14b_hybrid_two_layers.py` | Pending full-model coding evaluation |

OMEN existing container, sequential jobs only. Historical reproduction commands below are not instructions to overwrite existing outputs; scripts refuse existing result directories. Use a separate workspace for reruns and preserve original logs.

```bash
cd /workspace
set -o pipefail
python -u training/prepare_progressive_two_layers.py 2>&1 | tee -a training/logs/prepare_progressive_two_layers.log
python -u training/train_progressive_down.py 2>&1 | tee -a training/logs/layer_01_progressive_down.log
python -u training/evaluate_progressive_heldout.py 2>&1 | tee -a training/logs/progressive_heldout_v1.log
```

Evidence cutoff: 1 December 2026, after progressive held-out evaluation and creation of the two-layer coding evaluator. New findings are based on operator-reported terminal outputs and previously supplied Pi findings, not independent reruns or inspection of all referenced raw files. Extended Pi validation and full-model two-layer generation results were not supplied. Historical sections retain their original cutoff-specific observations. The v0.13 architecture decisions are proposed defaults for owner review. Existing licensing, redistribution and authorship restrictions remain unchanged.


## v0.14 update — M16 coding evaluation and retention

The two-layer evaluator completed all five prompts with 377 generated tokens in 816.019 seconds (0.462 tokens/s aggregate). Addition, binary search, palindrome and factorial passed manual review; LRU cache failed the O(1) requirement. The historical BF16 score was also 4/5. The current baseline JSON contains only addition; the earlier baseline log survives but has not yet been reconciled. Equal token counts do not establish equal responses. Different GPU offload budgets prevent a controlled speed comparison.

The selected layer-one representation uses joint step 2000, compensated down step 900, residual V two-pass simulation and INT4 G32 down weights. Physical layer-one deployment remains unverified. Independent training remains the default.

M16A is proposed: compact packed inference serialization, independent loading and numerical regression before scaling to four MLPs. Retain source, corpus manifests, calibration, evaluation results, logs and necessary best checkpoints; remove redundant final checkpoints and regenerable activation tensors after dependency verification. Cleanup has not been confirmed. The 54.936 MiB payload is theoretical until serialized and measured.

Evidence: `evaluation/results/hybrid_two_layers_14b.json`, `training/logs/coding_two_layers_v1.log`, `evaluation/results/baseline_14b.log`. Extended Pi validation is still pending. Historical sections above preserve their original experiment cutoffs; this update supersedes earlier pending M16 status.

## v0.15 update — full-model V1 consolidation and M22 quality evidence

This revision supersedes the v0.14 statement that the compact payload was only
theoretical. The standardized layers 01–47 now have measured serialized
archives, manifests, checksums and independent reload validation. The compact
software model integrates the legacy layer-zero implementation with compact
layers 01–47 and has produced partial coding/HumanEval generation. This does
not establish physical full-model AX8850 deployment.

New evidence sources:

| Workspace path | Purpose |
|---|---|
| `models/littlebit_compact_v1/layer_01/` … `layer_47/` | Standardized compact manifests, validation and packed weights |
| `training/compress_all_layers.py` | Automated V1 stage order and cleanup policy |
| `training/automation_v1/layer_04/` … `layer_47/` | Completion, checksum and cleanup records |
| `training/checkpoints/layer_04/` | Retained continuous factors and training state for M22F recovery |
| `evaluation/test_14b_fully_compressed.py` | Full software integration of legacy layer zero and compact layers 01–47 |
| `evaluation/results/humaneval_v1/` | Partial BF16/LittleBit V1 generation evidence |
| `research/m22a_layer_analysis/REPORT.md` | Layer-wise V1 quality, storage and pipeline audit |
| `research/m22a_layer_analysis/layer_metrics.csv` | Complete machine-readable layer table |
| `research/m22b_diagnostics/results/independent_audit_test.json` | Independent metric reproduction |
| `research/m22b_diagnostics/results/activation_error_test.json` | Token, channel and teacher-energy diagnostics |
| `research/m22b_diagnostics/results/cross_substitution_test.json` | Gate/up substitution and nonlinear interaction |
| `research/m22b_diagnostics/results/rank_suitability.json` | Bounded spectral/rank diagnostics |
| `research/m22c_energy_aware/REPORT.md` | Metric definitions, objective audit and experiment policy |
| `research/m22c_energy_aware/M22D_REPORT.md` | CPU metric audit and training-state preparation |
| `research/m22c_energy_aware/M22E_REPORT.md` | Layer-04 packed substitution and state recovery |
| `research/m22c_energy_aware/results/packed_substitution_layer_04_{validation,test}.json` | Four-way substitution table |

At the v0.15 cutoff M22F was an ongoing GPU experiment owned by the research
coordinator. That statement is historical; v0.16 incorporates the finalized
M22F-M22M reports below without changing the historical cutoff of this
section.

**v0.15** — dated 2 December 2026. Consolidated measured standardized compact
serialization for layers 01–47, legacy layer-zero/full software integration,
partial HumanEval status, M22A–M22E layer-quality and objective diagnostics,
the complete layer-04 gate/up substitution table, training-state retention
policy, first-order SwiGLU error interpretation, and the M22F compression
quality priorities. Historical AX8850 measurements and v0.14 evidence remain
unchanged.

## v0.16 update — M23 strategic transition

**v0.16** — dated 2 December 2026. Consolidated finalized M22F-M22M
operation-aware, difficult-layer, FP32-control, initialization,
alternating-STE, scale-only, rank, mixed-precision and two-bit diagnostics;
recorded recovered bit-exact activation replay and the completed checkpoint
cleanup ledger; changed the primary objective to model-level coding quality
and total resource efficiency; documented the initial five-sequence M23
teacher-forced screen, deterministic evaluator self-consistency and paired
HumanEval limitations; proposed, but did not validate, a layer-dependent
dense-INT4/LittleBit software hybrid; recorded the accepted conventional
physical baseline, the vendor AX-LLM audit and runtime decision, and the
single-tail-layer physical LittleBit experiment with its provisional memory
budget. Historical measurements, reproduction instructions, licensing,
authorship and redistribution cautions remain in force. No commit or push was
performed for this documentation update.

## v0.17 update — research conclusions and practical deployment strategy

**v0.17** — dated 2 December 2026. Consolidated the authoritative 32-sequence
M23 recovered-corpus Pareto screen, including full dense INT4 as the quality
reference; corrected the BF16 top-1 transcription; and kept the final
five-task functional evaluation explicitly pending. Added the corrected
persistent-KV layer-47 physical integration, the nonpersistent-runtime
inheritance correction, six-instance isolated allocation results and the
absence of a demonstrated integrated LittleBit advantage. Added conventional
14B compilation and residency constraints, declined reduced-context
compilation, and set priorities for bounded conventional 14B optimization,
conventional Qwen2.5-Coder-7B fallback evaluation and preservation/suspension
of LittleBit research. Historical methodology, measurements, evidence
cutoffs, licensing, authorship and redistribution cautions remain in force.

## v0.18 update — conventional 7B deployment and throughput decision

Evidence additions (operator-reported; raw files not independently audited):

| Workspace path | Purpose |
|---|---|
| `CONVENTIONAL_14B_CPU_OPTIMIZATION_REPORT.md` | Negative workspace optimization result |
| `CONVENTIONAL_7B_BASELINE_REPORT.md` | Fully resident physical baseline |
| `CONVENTIONAL_7B_DECODE_PROFILE.md` | Warm decode phase measurements |
| `benchmarks/qwen7b_decode_profile.json` | Profile evidence |
| `benchmarks/profile_qwen7b_decode.py` | Profile implementation |
| `runtime/qwen7b_persistent_kv.py` | Isolated 7B runtime |
| `export/export_7b_embeddings.py` | BF16 embedding export |
| `training/logs/qwen_coder_7b_s4_ctx2048.log` | Compiler transcript |

**v0.18** — dated 2 December 2026 local time. Records completed conventional
7B compilation, transfer integrity, residency and coding smoke tests, negative
14B CPU workspace results and the measured sequential-graph runtime ceiling.
Sets the minimum 7B / 8 tokens/s requirement and bounded speculative decoding
feasibility investigation. Historical research and licensing restrictions
remain in force. No new hardware experiments or independent raw-data audit
were performed for this revision. The final M23 functional evaluation remains
unresolved in the supplied evidence; no functional equivalence is claimed.

## v0.19 update — M24–M28 speculative verification

**v0.19** — dated 3 December 2026. Consolidates bounded negative native-runtime,
compiler-only, lossless-compression and n-gram results; documents the M26
RTN-generated GPTQ-format probe, M27 individual-layer m4 equivalence, M28
selective prefix groups and 30 passing variable-prefix/padding cases.
Distinguishes sampled CMM from compiler-reported requirements and measured
layer execution from projected complete-cycle throughput. M29 is planned.
Historical results, licensing and authorship restrictions remain in force.

| Workspace path | Evidence |
|---|---|
| `CONVENTIONAL_7B_NGRAM_SPECULATIVE_REPORT.md` | Draft replay |
| `test_weight_compression.py`, `weight_compression_results.json` | Synthetic INT4 lossless compression |
| `benchmarks/m24/chain_benchmark.cpp` | Native chain benchmark (Pi) |
| `benchmarks/m24/chain_benchmark.log`, `chain_benchmark_v7.log`, `chain_benchmark_m26.log` | M24–M26 timing (Pi, same directory) |
| `experiments/m26/make_probe.py`, `experiments/m26/build.log` | Probe construction and compilation (OMEN) |
| `experiments/m27/build.log`, `experiments/m28/build.log` | Verification compilation (OMEN) |
| `benchmarks/m27/verify_m4.cpp`, `verify_m4.log`, `verify_m4_layer1.log` | M27 source and results (Pi, same directory) |
| `benchmarks/m28/verify_prefix.cpp`, `verify_prefix.log` | M28B source and results (Pi, same directory) |

Additional upstream reference: [Axera-AX8850-GGUF-Support](https://github.com/woolcoxm/Axera-AX8850-GGUF-Support), inspected revision `3d6b719`, and its linked llama.cpp fork. These are engineering references, not independently reproduced small-model performance claims.

Evidence cutoff: M28B operator terminal output on 3 December 2026. The editor
has not rerun hardware experiments or independently audited all raw files.
No commit or push was performed. M29 results were not supplied.


## v0.20 update — M29–M34C full-model speculative verification

**v0.20** — dated 3 December 2026. Records the negative strict 8K test,
learned draft replay, full RTN target build and smoke test, draft deployment,
co-residency, corrected M34 benchmark, exact full-model verification and
measured timing breakdown. M35 is pending. Historical v0.19 cutoff statements
are retained as historical records. Evidence is operator-reported, with
selected source and terminal transcripts reviewed; raw M34B/C JSON files
have not been independently audited. No hardware experiments, commit or
push were performed by the document editor.

| Workspace path | Evidence |
|---|---|
| `experiments/m30/draft_acceptance.py`, `draft_acceptance.json` | OMEN draft replay (same directory) |
| `experiments/m31/make_full_checkpoint.py`, `build.log` | OMEN RTN conversion and build (same directory) |
| `M31_QUALITY_REPORT.md` | Blocked quality evaluation |
| `runtime/qwen7b_m31_persistent_kv.py` | Pi target runtime |
| `runtime/qwen05b_m32_persistent_kv.py` | Pi draft runtime |
| `benchmarks/m31/verify_prefix_layer0.log`, `first_generation.log` | Target validation (same directory) |
| `benchmarks/m32/draft_generation.log` | Draft validation |
| `benchmarks/m33/M33_REPORT.md`, `m33_results.json` | Co-residency and corrected projections (same directory) |
| `benchmarks/m34/m34_full_verification.py`, `M34_CODING_FAILURE_REPORT.md` | Invalid initial benchmark and failure record (same directory) |
| `benchmarks/m34/M34B_REPORT.md`, `m34b_full_results.json`, `m34b_full_cleanup.json` | Corrected verification (same directory) |
| `benchmarks/m34/M34C_REPORT.md`, `m34c_timing_results.json`, `m34c_timing_cleanup.json` | Timing and cleanup (same directory) |

Evidence cutoff: M34C operator timing report, 3 December 2026. M35 results
were not supplied at this cutoff.


## v0.21 update — M35–M40 complete speculative decoding

**v0.21** — dated 3 December 2026. Consolidates persistent verification
buffers, device hidden chaining, the initial negative end-to-end performance
result, draft rollback, pending-token-first scheduling and controlled early
head/contiguous KV commitment optimization. Records M40 AB at 6.031 tokens/s
and exact output IDs on three tested prompts. M41 is pending. Historical
cutoffs, methodology, authorship and licensing restrictions remain in force.

Evidence inventory (reported Pi workspace paths under `benchmarks/m34/`):

| Report | Associated evidence in the same directory |
|---|---|
| `M35_REPORT.md` | `m35_timing_results.json`, `m35_timing_cleanup.json` |
| `M36_REPORT.md` | M36 timing and cleanup artifacts |
| `M37_REPORT.md` | `m37_speculative.py`, `m37_results.json`, `m37_run.log` |
| `M38_REPORT.md` | `m38_speculative.py`, `m38_results.json`, `m38_run.log` |
| `M39_REPORT.md` | `m39_speculative.py`, `m39_results.json`, `m39_run.log` |
| `M40_REPORT.md` | `m40_speculative.py`, `m40_results.json`, `m40_run.log` |

Evidence cutoff: M40 operator-reported results and subsequent M41 planning.
The document editor has not independently rerun hardware tests or audited
all raw JSON/log files. Derived budgets are explicitly conditional. No
repository changes, compilation, commit or push were performed by the editor.

## v0.22 update — M41–M45 native inference and API

**v0.22** — 3 December 2026. Adds M41 optimization, suspended M42 head work, M44 native draft and integrated inference, API deployment and M45 conversion status. Historical cutoffs retained. Source snapshot supplied directly by operator: `benchmarks/m44c/native.cpp`, `run.py`, `server.py`, `reference.json`; new `README.md` documents actual interfaces. Python syntax and reference JSON checked; no new hardware run or native compilation performed by editor. Operator-reported timings are not independently audited. M45 build results pending. No commit or push performed by editor.


## v0.23 update — M45–M48 draft deployment, feasibility and tools

**v0.23** — 3 December 2026. Records completed M45 build and reference validation, long-request measurements, native timing protocol, proposed M46 context work, M47 header-only inventory status and M48A–D tool calling. Evidence includes operator terminal transcripts and deployed Python source; no independent hardware rerun, external weather query, full inventory audit or repository push by the editor. Historical cutoffs retained. No credentials included.


## v0.24 update — LittleBit V2 numerical and hardware feasibility

**v0.24** — 4 December 2026. Adds M50D–M50M evidence, corrected theoretical memory accounting, selective pruning and compensation results, read-only compiler audit and the deferred physical experiment. M50 experiment numbering is retained; no missing intermediate experiment is invented. Evidence cutoff is the operator's DESIGN history extract and compiler inspection on 4 December. Historical cutoffs and licensing/authorship restrictions are retained. The editor did not independently rerun GPU or NPU experiments, inspect all raw JSON, compile models, change the repository, commit or push.


## v0.25 update — M50N–M55 physical constraints and architectural exploration

4 December 2026. Preserves v0.24 historical evidence; adds Sections 9.86–9.92. Evidence: operator terminal reports, prior numerical audit summaries and supplied M54A report. No new hardware run or repository change by editor. M55 approved, results pending. Earlier active-roadmap and parallelism statements are historical where superseded.


## v0.26 update — M60–M62 full 48-layer 14B 4K speculative deployment and API

**v0.26** — 5 December 2026. Preserves v0.25 historical evidence; adds Sections 9.93–9.96 documenting the Option A 14B hybrid 4K `m6` build, Pi 5 CPU 0.5B INT4 draft, NEON/OpenMP batched tail/head kernels, native C++ KV prefix-aliasing, measured end-to-end 48-layer throughput (`5.388 tok/s` decode / `5.642 tok/s` prefill on `p1`–`p5`, `4.739 tok/s` at 512 tokens, `4.350 tok/s` at 1,500 tokens), and the OpenAI-compatible HTTP + tool-calling server. Conventional INT4/S4 arithmetic is used throughout; no native binary arithmetic or full sub-bit model is claimed.

### Measured deployment progress summary (7B and 14B on one Raspberry Pi 5 + AX8850)

| Milestone | Decode throughput | Scope & what was actually measured |
|---|---:|---|
| Conventional 7B S4 baseline | `3.728 tokens/s` | Warm 80-token decode profile, Pulsar2 4.2 |
| M31 full 7B RTN-INT4 | `4.270 tokens/s` | Single 17-token coding smoke test |
| M44C native 7B + NPU 0.5B (`m4`) | **`7.774 tokens/s`** | 177 generated tokens across 3 reference prompts; exact token IDs vs M31 (`2.09×` cross-run vs `3.728`) |
| M44C 7B interactive coding prompt | `8.024 tokens/s` | One 256-token generation; different workload |
| M45 7B draft variant, long API call | `6.073 tokens/s` | One 1,007-token response; slower beyond the 512-position speculative prefix |
| M48C–D 7B live Open-Meteo tool call | `9.525 / 8.006 tokens/s` | 24-token call + 38-token grounded weather reply |
| Historical 14B 1K Python hybrid (`42+6`) | `1.795–1.838 tokens/s` | Persistent KV sequential 1K baseline (`1.946 tok/s` in native C++ M60) |
| M62 native 14B 4K (`38+10` + CPU 0.5B `m6`) | **`5.388 tokens/s`** | 363 visible tokens across 5 coding prompts (`86.667%` accept, `5.642 tok/s` prefill, `2.77×` vs M60 sequential 1K) |
| M62 14B long-context 4K probes | `4.739 / 4.350 tokens/s` | `512`-token prompt (`7.413 tok/s` prefill) and `1,500`-token prompt (`5.938 tok/s` prefill) |
| M62 14B live 2-turn `get_weather` call | **`6.343 / 4.505 tokens/s`** | 24-token structured call (`5.388 tok/s` prefill, `100%` accept) + 16-token grounded answer (`7.661 tok/s` prefill) |

### M60–M62 artifact inventory

| Workspace path | Purpose / Evidence |
|---|---|
| `benchmarks/m60/M60_REPORT.md`, `M60B_REPORT.md` | Option A CPU/draft/tail/acceptance measurements & logs |
| `benchmarks/m60/*.cpp`, `m60b_targets.json`, `m60b_traces.txt` | Batch-4 scalar/NEON tail benchmarks, 0.5B CPU exporter/bench, 1K native hybrid |
| `benchmarks/m61/M61_REPORT.md`, `*.py`, `*.sh`, `*.cpp` | 2-layer `parallel 2` OMEN probes, batch-6 NEON tail, native KV prefix-aliasing |
| `benchmarks/m62/M62_REPORT.md`, `README.md` | Full 48-layer 4K `m6` measured report and HTTP/tool usage guide |
| `benchmarks/m62/native_14b_m6_4k.cpp`, `export_tail_layers.cpp` | Full 48-layer benchmark harness & layers `38..41` INT4 exporter |
| `benchmarks/m62/make_38layer_probe.py`, `run_m62_build.sh`, `sync_layers_to_pi.sh` | 38-layer Pulsar2 build (`rc=0`, `6h 32m 04s`) and incremental Pi sync scripts |
| `benchmarks/m62/m62_worker.cpp`, `m62_server.py`, `tool_protocol.py`, `serve_14b_m6_4k.sh` | Persistent worker, OpenAI HTTP/SSE/tool-calling server, and Pi launcher |

# LittleBit.AXCL

## Architecture & project overview

**Version 0.1 · 1 December 2026 · Experimental research**

> Bringing a 14-billion-parameter coding language model to a Raspberry Pi 5 with an Axera AX8850 accelerator, through memory-efficient execution and learned weight compression.

| Working Pi runtime | Compression research | Coding regression |
| :---: | :---: | :---: |
| **1.774 tokens/s** | **7.37×** smaller layer-one MLP weight payload | **4/5** with two compressed MLPs |
| Measured decode | Simulated packed representation | Same score as historical BF16 baseline |

## 1. The challenge

Qwen2.5-Coder-14B-Instruct has 48 transformer blocks. Its original BF16 weights alone require roughly 28 GB of storage. The Raspberry Pi and accelerator have separate, limited memory pools. Even conventional four-bit weights do not make the entire compiled model fit in accelerator memory.

LittleBit.AXCL addresses two different bottlenecks: moving data efficiently during inference, and reducing the amount of weight data that needs to be stored. Neither solution alone guarantees fast, accurate generation.

```mermaid
flowchart LR
    A[14B coding model] --> B[Memory capacity]
    A --> C[Data movement]
    B --> D[Learned weight compression]
    C --> E[Resident execution and KV cache]
    D -.-> F[Future integrated edge runtime]
    E -.-> F
    classDef target fill:#e0e7ff,stroke:#6366f1,color:#172554
    class F target
```

## 2. Hardware and development environment

```mermaid
flowchart LR
    subgraph OMEN[OMEN — training and compilation]
        G[RTX 4070 SUPER<br/>12 GB VRAM]
        T[PyTorch QAT<br/>Pulsar2 compilation]
        G --- T
    end
    subgraph PI[Raspberry Pi 5 — deployment]
        P[ARM CPU<br/>8 GB host RAM]
        S[PCIe Gen2 x1 switch]
        N[AX8850 NPU<br/>7040 MiB device CMM]
        D[NVMe storage]
        P --- S
        S --- N
        S --- D
    end
    T -->|Model artifacts| P
```

The M5Stack LLM-8850AI M.2 accelerator is reported as AX650N by AXCL. NVMe and accelerator share the PCIe link through an ASMedia switch. Host RAM and device CMM are not a single interchangeable memory pool. Training takes place on OMEN; the Pi executes compiled models and ARM kernels.

## 3. What works today: paging-free hybrid inference

The working conventional runtime divides the 48 transformer layers between the accelerator and the ARM CPU. It avoids repeatedly loading model layers during generation.

```mermaid
flowchart TD
    A[User coding prompt] --> B[Tokenizer and embedding — Pi]
    B --> C[AX8850: layers 0–41<br/>42 resident conventional S4 blocks]
    K[(Persistent device KV cache)] <-->|Device-local updates| C
    C --> D[ARM: layers 42–47<br/>6 INT4 transformer blocks]
    H[(CPU KV cache)] <--> D
    D --> E[CPU final norm and INT4 output head]
    E --> F[Greedy token selection]
    F --> G[Generated code]
    F -->|Next token| B
    classDef npu fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef cpu fill:#dcfce7,stroke:#15803d,color:#14532d
    class C,K npu
    class B,D,H,E,F cpu
```

**Measured:** 6701 MiB device CMM, 42 resident NPU layers, six CPU layers, no model paging during generation. The corrected persistent-cache implementation achieves 1.772–1.774 decode tokens/s. Twelve matched logit comparisons are exactly equal to the conventional cache-transfer control. Extended prompt, boundary and sustained-run validation remains pending in the evidence available for this overview.

### Why persistent KV matters

The key/value cache stores attention history. Previously, the host repeatedly uploaded the full cache for every NPU layer and generated token. The new runtime keeps it on the accelerator and updates the relevant slot locally.

```mermaid
flowchart LR
    subgraph BEFORE[Before — repeated transfers]
        A[Host full KV cache] -->|Every token| B[NPU layer]
        B -->|New KV entry| A
    end
    subgraph AFTER[After — persistent cache]
        C[Host hidden state<br/>index and mask] --> D[NPU layer]
        D -->|Hidden output| C
        D -->|New KV entry| E[(Device KV cache)]
        E --> D
    end
```

| Runtime evolution | Decode tokens/s |
|---|---:|
| 35 resident / 13 paged | 0.031 |
| 40 resident / 8 paged + CPU head | 0.0493 |
| 42 resident / 6 CPU, paging-free | 0.915 |
| Persistent device KV cache | **1.774** |

Approximately 57× faster than the original paged configuration and 1.94× faster than the paging-free control. These are historical measured configurations, not a single-variable benchmark across all four rows. The initial 1 token/s target has been achieved; 2 tokens/s is a stretch target.

## 4. What we are developing: LittleBit-compressed MLPs

The feed-forward MLP is the initial compression target because its three large projections account for roughly 69% of the original model weights. Attention remains conventional for now.

```mermaid
flowchart TD
    X[Transformer input] --> A[Conventional attention and residual]
    A --> N[Post-attention normalization]
    N --> G[Gate: packed binary V and U]
    N --> U[Up: packed binary V and U]
    G --> S[SiLU]
    S --> M[Elementwise product]
    U --> M
    M --> D[Compensated INT4 down projection]
    D --> R[Residual addition]
    A --> R
    R --> Y[Next transformer block]
    classDef compressed fill:#dbeafe,stroke:#2563eb,color:#172554
    class G,U,D compressed
```

Instead of storing a full dense gate or up matrix, LittleBit-2 uses two learned binary factors and scale vectors. Joint-ITQ initializes the factors; quantization-aware training (QAT) adapts them to real coding activations. Joint functional QAT optimizes the combined SwiGLU operation rather than merely matching each projection independently. A compensated down projection restores some lost accuracy.

### Layer-one weight budget

| Component | Original BF16 | Proposed packed payload |
|---|---:|---:|
| Gate | 135 MiB | 8.483 MiB |
| Up | 135 MiB | 8.483 MiB |
| Down | 135 MiB | 37.969 MiB |
| **Total** | **405 MiB** | **54.936 MiB** |

Gate/up use rank 3712, binary factors and FP32 scales (1.0054 bits per original weight). Down uses signed INT4 weights with FP16 scales in groups of 32. The complete layer-one MLP is approximately 2.17 effective bits per weight. The 7.37× reduction is weight-payload accounting, not a measured compiled model or device allocation.

### How packed weights execute on the NPU

```mermaid
flowchart LR
    A[(Resident packed signs)] --> B[Lookup-table expansion]
    B --> C[Supported INT8 MatMul]
    X[Quantized activations] --> C
    C --> D[FP32 scaled output]
    D --> E[Scale and combine]
```

Physical layer-zero experiments establish that binary factors can remain packed in device memory and be expanded inside the graph at execution. This is not native one-bit arithmetic. FP32 outputs and residual activation quantization improve numerical fidelity. Layer-one residual V arithmetic and grouped INT4 down remain software simulations; the physical layer-zero MLP uses a different dense down implementation.

## 5. Two independent workstreams, one eventual architecture

```mermaid
flowchart TD
    A[LittleBit.AXCL] --> B[Pi deployment track<br/>Copilot]
    A --> C[OMEN compression track<br/>Operator and ChatGPT]
    B --> D[Conventional S4 + CPU INT4<br/>Persistent KV cache]
    C --> E[Binary gate/up<br/>Compensated down]
    D -.-> F[Integration gate]
    E -.-> F
    F -.-> G[Conventional attention<br/>Packed MLP execution<br/>Persistent KV cache]
    G -.-> H[Measure quality, memory and latency]
    classDef future fill:#e0e7ff,stroke:#6366f1,color:#172554,stroke-dasharray: 5 5
    class F,G,H future
```

The future runtime requires an attention-only execution boundary, compatible packed kernels, validated down-projection arithmetic and measured end-to-end memory and latency. The eventual CPU/NPU layer allocation is not fixed. The current 1.774 tokens/s runtime does **not** use the new LittleBit MLP compression.

### Why pursue compression if the Pi already works?

| All 48 MLPs — weight budget only | GiB |
|---|---:|
| Original BF16 | 18.98 |
| Ideal INT4, excluding scales | 4.75 |
| Layer-one hybrid extrapolation | 2.58 |

The last row assumes every layer can use the same rank and down group size as layer one. It excludes attention, embeddings, head, KV cache, runtime buffers and metadata. It suggests a possible 86.4% MLP payload reduction versus BF16, not proof that the full model will fit in device memory.

Compression also has a cost: the physical layer-zero hybrid MLP takes 68.86 ms on average. Repeating that latency across 48 layers would take about 3.31 seconds per token for MLPs alone. Kernel efficiency is therefore a major integration challenge, not an automatic benefit of smaller weights.

## 6. Evidence at a glance

| Result | Evidence | Status |
|---|---|---|
| Complete conventional 14B generation on Pi | Physical execution | Demonstrated |
| Persistent KV decode at 1.774 tokens/s | Physical execution | Initial validation passed |
| Packed layer-zero hybrid MLP | Physical execution, 4096 validation rows | Demonstrated |
| Layer-one MLP at 54.936 MiB | Simulated arithmetic and payload accounting | Demonstrated in software |
| Layer-one isolated test MLP error 15.88% | Relative L2 against teacher | Aspirational 12% target not met |
| Two-layer cumulative block error 8.63% | Development test split | Measured in simulation |
| Progressive compensation benefit 0.10% relative | Held-out comparison | Not adopted by default |
| Two compressed MLPs in complete 14B model | OMEN greedy generation | 4/5 coding smoke-test score |
| All 48 LittleBit MLPs on Pi | Future integration | Not demonstrated |

The two-layer coding run completed addition, binary search, palindrome and factorial correctly. LRU cache failed the O(1) requirement, as in the historical BF16 baseline. All five generated token counts match the historical baseline, but exact decoded-response equivalence is pending recovery from the surviving baseline log; the baseline JSON currently contains only one record. Five prompts are not a comprehensive coding benchmark. The repeatedly examined development test corpus is not an untouched final test set.

## 7. Roadmap and engineering gates

```mermaid
flowchart LR
    A[M16<br/>2 MLPs] --> B[M16A<br/>Compact export]
    B --> C[M17<br/>4 MLPs]
    C --> D[M18<br/>8 MLPs]
    D --> E[M19<br/>16 MLPs]
    E --> F[M20<br/>32 MLPs]
    F --> G[M21<br/>48 MLPs]
    classDef done fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef next fill:#dbeafe,stroke:#2563eb,color:#172554
    class A done
    class B next
```

M16 software experiments are complete; historical evidence reconciliation remains outstanding. M16A is a proposed compact inference serialization step, not a completed export. Subsequent milestones require layer-specific calibration, cumulative quality checks and increasingly representative executable coding tests. Final integration needs a fresh independent corpus and physical hardware validation.

The research workflow is sequential: extract teacher activations, train binary factors, optimize the functional MLP, calibrate accelerator arithmetic, compensate down, validate, export and clean up ephemeral training files. Independent compression is the default; progressive correction is reserved for cases where cumulative degradation warrants it. Retain source, manifests, best weights, calibration, logs and evaluation results. Delete redundant or regenerable tensors only after dependency checks. No cleanup is assumed completed.

## 8. Where to read more

- **DESIGN v0.14:** comprehensive technical report, equations, experiment history, reproducibility and licensing. The report includes the M16 coding result and proposed retention policy.
- `docs/RESULTS_HYBRID_CPU_20261201.md`: conventional heterogeneous Pi runtime results.
- `evaluation/results/hybrid_two_layers_14b.json`: completed two-layer coding run.
- `evaluation/results/baseline_14b.log`: historical baseline log, awaiting full comparison.
- `training/evaluation/progressive_two_layers_heldout_v1/results.json`: cumulative and progressive comparison.

Repository: https://github.com/stevef1uk/littlebit.axcl

**Research and licensing note:** Experimental, not peer reviewed. Upstream LittleBit is CC BY-NC 4.0 at the inspected revision; Qwen2.5-Coder-14B-Instruct is Apache 2.0. Vendor redistribution permissions remain unresolved. This overview does not authorize distribution of trained weights or compiled vendor artifacts. See DESIGN for attribution and publication constraints.

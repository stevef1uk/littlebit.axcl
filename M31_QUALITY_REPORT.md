# M31 Quality Report

Date: 2026-12-03

## Result

The full Qwen2.5-Coder-7B RTN INT4 G128 checkpoint compiled successfully with
Pulsar2 7.0-patch1. `experiments/m31/build.log` reports both `build llm model
done` and `check llm model done`.

The output contains all 28 transformer AXModels and the vocabulary/output head:

| Artifact | Count | Size |
|---|---:|---:|
| `qwen2_p4_l{0..27}_together.axmodel` | 28 | 140,226,839 bytes for layers 0–9; 140,226,847 bytes for layers 10–27 |
| `qwen2_post.axmodel` | 1 | 594,048,871 bytes |
| **Total** | **29** | **4,520,400,507 bytes** |

Layer artifacts total 3,926,351,636 bytes. Free disk space after compilation was
37 GiB, above the 15 GiB minimum.

## Software quality evaluation

The existing HumanEval infrastructure is
`evaluation/run_humaneval_overnight.py`. Its fixed protocol selects 50 tasks
from the pinned dataset using seed 2029, raw HumanEval completion prompts,
greedy generation, and `max_new_tokens=256`. Existing files contain partial
14B BF16/LittleBit V1 generation only: 30 BF16 rows and 26 LittleBit rows.
They are not compatible 7B GPTQ baselines and were not reused as scores.

M31 software inference was blocked before generation. The checkpoint is legacy
GPTQ format, while the existing OMEN container has Transformers but no
`optimum`, `auto-gptq`, or `gptqmodel`; Transformers explicitly rejects loading
this GPTQ configuration without `optimum`. No packages were installed, no
checkpoint was modified, and no generated code was executed.

Therefore:

| Metric | Result |
|---|---|
| Official HumanEval pass@1 | Not measured |
| Formatting-normalized pass@1 | Not measured |
| Generated responses | None |
| Functional test results | None |
| M31 software runtime | Not measured |

No existing compatible 7B RTN INT4 baseline was found. The existing conventional
7B S4 AXModel deployment measured about 3.73 tok/s, but it is a different
checkpoint/quantization path and is not a quality comparison.

## Interpretation and recommendation

Compilation verifies graph generation and compiler checks only. It does not
establish that the software RTN checkpoint retains coding quality, and software
checkpoint results would not validate compiled AXModel output. RTN INT4 G128
may introduce coding errors, repetition, truncation, or syntax failures even
when compilation succeeds.

M31 should be treated as **quality-unverified and not ready for a coding-quality
claim**. A supported software GPTQ runtime or an existing target-device
inference path is required before running the fixed 50-task protocol and
isolated functional evaluator. The existing 7B throughput reference also falls
below the 8–10 tok/s objective.

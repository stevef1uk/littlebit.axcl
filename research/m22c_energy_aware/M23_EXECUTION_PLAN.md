# M23 — Minimum Viable LittleBit Model

## Status

Planning only. No M23 model, evaluation, deployment, or GPU experiment has
been launched. M22 factorization, residual, mixed-precision, and
initialization work is suspended after M22M. All M22 evidence, production V1
assets, original checkpoints, recovered corpus, and raw HumanEval generations
remain protected.

The objective is now model-level coding quality and a credible path to a
complete AX8850 deployment. Uniform binary factorization and 7.37x MLP
compression are no longer hard constraints.

## Current evidence and blockers

- Raw paired HumanEval files exist at
  `evaluation/results/humaneval_v1/bf16.jsonl` and
  `evaluation/results/humaneval_v1/littlebit_v1.jsonl`. They must be scored
  without rewriting them. The current record contains 30 BF16 outputs, 26
  LittleBit outputs, and 26 matched problems; no pass rate is claimed yet.
- `scripts/selective_restoration_eval.py` and
  `scripts/m22d_selective_restoration_adapter.py` provide a starting point for
  teacher-forced selective restoration.
- The adapter rebuilds the model for every configuration and constructs
  `StreamingCompactMLP` inside each forward call. This is correct-looking
  experimental code but too expensive for broad screening until load reuse is
  verified or fixed in an isolated M23 evaluator.
- `teacher_forcing_corpus_v3.json` is tokenizer-hashed and reproducible but
  contains only five coding sequences. It is suitable as a smoke/regression
  set, not as the representative model-quality corpus requested by M23.
- The compact V1 directory occupies approximately 2.6 GiB; root free space is
  approximately 89 GiB. M23 must retain at least 15 GiB plus projected
  artifacts.

## Phase 0 — Safety and immutable baselines

Before any model run:

1. Verify no HumanEval process is active and preserve its raw files, lock,
   logs, settings, and partial outputs.
2. Record git status without reverting unrelated work.
3. Hash the original BF16 checkpoint, all compact V1 manifests/weights, the
   teacher-forcing corpora, and raw paired generations.
4. Record GPU VRAM, host available memory, swap, disk free space, and Docker
   state. Do not stop services, change environments, upgrade dependencies, or
   modify validated runtimes.
5. Establish immutable baselines for the original BF16 model and fully
   compressed V1 model on the same fixed teacher-forced sequences.

**Gate 0:** stop if any protected asset changes, HumanEval is active, free
disk plus projected growth falls below the 15 GiB reserve, or model outputs
are not reproducible.

## Phase 1 — Model-level quality evaluator

### 1.1 Paired HumanEval scoring

Create a fresh scoring artifact that reads both existing JSONL files and never
rewrites them. Match by problem identifier, preserve unmatched records, and
report:

- exact-match/functionality result using the agreed isolated evaluator;
- matched count and missing-output count;
- per-problem teacher/student status;
- aggregate paired correctness, regressions, improvements, and unchanged
  outcomes;
- execution timeout, exception, and malformed-code counts.

This is a diagnostic comparison, not a final model-selection test. Do not use
HumanEval outcomes to choose restoration groups.

### 1.2 Representative teacher-forced corpus

Extend the five-sequence v3 smoke corpus into a separate coding corpus of
approximately 128–512 sequences, maximum length 256 or 512, using source
files/prompts disjoint from:

- the activation-training corpus;
- HumanEval tasks and their continuations;
- any validation/test rows used for local compression selection.

Record source hashes, tokenizer hashes, prompt/continuation boundaries,
sequence hashes, split membership, and licensing/provenance metadata. Keep
v3 as a regression smoke set.

### 1.3 Deterministic metrics

Implement a fresh, bounded evaluator that runs teacher forcing on identical
token IDs and reports, over continuation tokens and per sequence:

- teacher and student logits/probabilities;
- teacher-target and student-target NLL;
- student-minus-teacher NLL degradation;
- KL divergence in both directions, with a documented temperature and
  reduction;
- top-1 token agreement and top-k overlap;
- sequence-level degradation and worst-case sequence;
- logit/cache equivalence checks for uncached versus cached execution.

Do not store full-vocabulary logits for all candidates. Stream aggregate
statistics and retain only compact per-sequence summaries plus hashes.
Validate the evaluator first on teacher-vs-teacher and cached-vs-uncached
controls.

**Gate 1:** require deterministic teacher self-consistency, cached/uncached
agreement, finite metrics, and unchanged raw HumanEval artifacts before
selective restoration.

Estimated cost: 0.5–2 hours for corpus preparation and evaluator checks;
approximately 10–30 minutes per full-model configuration after model loading
is reused. GPU peak target is below 10 GiB; host RAM target is below 16 GiB.

## Phase 2 — Layer sensitivity and selective restoration

Use the fully compressed V1 model as the baseline and restore original MLPs
in staged groups. Attention, embeddings, norms, tokenizer, and output head
remain identical.

### 2.1 Screening matrix

Run configurations in this order:

| Group | Purpose |
|---|---|
| V1 none | compressed baseline |
| Layer 42 only | highest known local-error layer |
| Layers 38–44 | difficult-region group |
| Other high-error groups | select from accepted M22 metrics, staged |
| Layers 4–5 | low-error control |
| Layers 1–3 or 46–47 | boundary/control group |
| Original BF16 | upper reference |

Use one-layer and grouped restorations, not an exhaustive power set. Rank
layers by change in teacher-forced NLL/KL/top-1 agreement, not by local MLP L2
alone. Record both marginal and cumulative benefit, because group effects may
not add linearly.

### 2.2 Restoration representations

For each sensitive group compare:

1. original BF16 MLP restoration, diagnostic upper control;
2. conventional dense INT4-G32 gate/up/down representation where existing
   export and arithmetic support it;
3. existing LittleBit V1 representation for the remaining layers.

Dense INT4 exports must be created under new M23 paths, round-trip checked,
and measured as actual packed bytes plus scales, metadata, alignment, and
runtime resident memory. Do not infer physical memory from archive size.

**Gate 2:** advance only groups producing a reproducible teacher-forced
quality improvement over V1 with a measurable storage or deployment tradeoff.

Estimated cost: 1–3 hours for individual/group screening after evaluator
optimization; 8–16 GiB host RAM and up to 10–12 GiB VRAM depending on model
loading. Run configurations sequentially.

## Phase 3 — Hybrid Pareto candidates

Construct candidates by replacing the most damaging LittleBit MLPs with
conventional dense INT4-G32 MLPs while retaining LittleBit V1 elsewhere.
Initial restoration counts are approximately 6, 12, and 24 MLPs.

For every candidate record:

- exact compact/dense packed bytes and all scale/metadata overhead;
- original BF16, V1, dense INT4, and hybrid total model storage;
- estimated and measured resident memory, including expanded weights,
  intermediates, embeddings, KV cache, and CPU/NPU copies;
- teacher-forced NLL, KL, top-1 agreement, and per-sequence degradation;
- paired coding generation on a small non-HumanEval prompt set;
- load time, first-token latency, decode latency, and peak RSS/VRAM where
  existing runtimes support measurement.

Candidate selection is validation-only. Keep a Pareto table with quality,
storage, memory, speed, and deployment complexity. BF16 restoration is an
upper-bound diagnostic, not the expected deployment choice.

**Gate 3:** select only a hybrid that materially improves model-level coding
metrics and has a plausible complete AX8850/Raspberry Pi memory plan. A
smaller quality gain with substantially lower deployment complexity may beat a
larger gain requiring unsupported hardware changes.

Estimated cost: 2–8 hours for six/12/24-layer software candidates, depending
on model-load reuse; no compiler or physical NPU changes are required.

## Phase 4 — Minimum viable model validation

For the smallest promising hybrid:

1. rerun the deterministic teacher-forced corpus and paired coding prompts;
2. compare original BF16, fully compressed V1, and the hybrid on identical
   inputs;
3. run paired autoregressive coding generation as confirmation, not as the
   selector;
4. score functional correctness on the separate coding prompt set;
5. document which layers were restored and why their marginal benefit
   justified their storage.

HumanEval remains a held-out diagnostic and must not select the final
configuration.

**Gate 4:** require material recovery of coding quality over V1, no
unexplained numerical divergence, and a complete resource budget before
physical deployment planning.

## Phase 5 — AX8850/Raspberry Pi deployment feasibility

Compare the selected hybrid against measured capabilities:

- conventional S4 resident/paged 14B baseline and persistent-KV runtime;
- existing AX8850 packed LittleBit factor graphs;
- existing ARM CPU INT4 transformer layers and head;
- available CMM, host RAM, PCIe transfer path, and KV-cache capacity.

The deployment plan must account separately for:

- model files and archive bytes;
- runtime-expanded weights and compiler buffers;
- resident NPU CMM;
- CPU INT4/BF16 weights;
- embeddings and output head;
- KV cache and intermediate activations;
- host-device transfers and layer switching.

The shortest credible path is to reuse the existing persistent-KV runtime,
retain validated LittleBit graphs for unchanged layers, and place restored
dense INT4 layers on the already demonstrated NPU/CPU mechanisms where
dimensions and numerical validation permit. No new Pulsar2 compilation or
physical service change is part of the initial M23 screen.

Physical deployment is a later gate requiring explicit approval after the
software Pareto result.

## Retention and resource policy

- Preserve all M22 reports, scripts, accepted metrics, V1 artifacts, original
  checkpoint, corpus manifests, raw generations, and HumanEval logs.
- Use fresh M23 result directories and filenames; never overwrite prior
  evidence.
- Retain compact summaries, hashes, selected model manifests, and only the
  candidate weights/checkpoints needed for the next gate.
- Remove redundant temporary model copies only after hashes and reports are
  verified, following the established cleanup ledger.
- Keep at least 15 GiB free disk plus projected peak artifact growth.
- Do not modify the Python environment, validated runtimes, Raspberry Pi
  services, Docker services, or production V1 assets.

## Immediate execution order

1. Score existing paired HumanEval outputs without altering raw files.
2. Audit and isolate the M22D adapter; fix only load-reuse or metric issues
   in a new M23 evaluator.
3. Build and validate the larger disjoint teacher-forced coding corpus.
4. Establish BF16/V1 metrics and run layer-42 restoration.
5. Screen layers 38–44 and low-error controls.
6. Build 6/12/24-layer dense-INT4 hybrids and produce the Pareto table.
7. Return the smallest promising hybrid for review before any physical
   deployment work.

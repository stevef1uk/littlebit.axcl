# M23 Initial Results

## Scope and integrity

This is the accelerated initial M23 screen. No production V1 asset, physical
runtime, Raspberry Pi service, or raw HumanEval JSONL file was modified. The
five-row `teacher_forcing_corpus_v3.json` smoke corpus was used as requested;
it is not large enough for final model selection.

The evaluator used identical padded token IDs, attention masks, and
continuation-token boundaries for every model. Target-token metrics include
continuation tokens only. Teacher logits were retained separately as
`results/m23_teacher_logits.float16.pt`.

Measured host free disk remained approximately 89 GiB. The screen used the
existing GPU with one CPU thread and completed without a CUDA or host-memory
failure after restored BF16 MLPs were loaded CPU-first and moved one layer at
a time. This offload is isolated to the M23 research adapter.

## Paired HumanEval diagnostic

Scored artifact:
`results/m23_humaneval_paired_score.json`

The preserved files contained 26 matched tasks. Results:

| Outcome | BF16 | LittleBit V1 |
|---|---:|---:|
| Pass | 5 | 6 |
| Malformed Python | 21 | 19 |
| Runtime failure | 0 | 1 |
| Timeout | 0 | 0 |

Paired comparison: **5 regressions**, **6 improvements**, and **15 unchanged
statuses**. The status changes were:

| Task | BF16 | LittleBit V1 |
|---|---|---|
| HumanEval/13 | pass | malformed |
| HumanEval/17 | pass | fail |
| HumanEval/42 | pass | malformed |
| HumanEval/7 | pass | malformed |
| HumanEval/62 | pass | malformed |
| HumanEval/138 | malformed | pass |
| HumanEval/43 | malformed | pass |
| HumanEval/45 | malformed | pass |
| HumanEval/65 | malformed | pass |
| HumanEval/73 | malformed | pass |
| HumanEval/93 | malformed | pass |

This is diagnostic only. The high malformed-output rate and the partial
26-task sample make it unsuitable for candidate selection.

## Evaluator integrity

The BF16 teacher was run twice on the same five sequences:

- maximum absolute logit difference: `0.0`
- mean absolute logit difference: `0.0`
- teacher target-token NLL: `0.3637437`
- teacher self KL: `0.0`
- teacher self top-1 agreement: `1.0`
- elapsed time for loading and two forwards: `23.21 s`

The initial M22D adapter was adjusted only for this screen:

1. cached compact NumPy arrays are reused instead of reopening NPZ files;
2. restored BF16 MLP tensors load CPU-first and are moved per active layer,
   avoiding a 12 GiB GPU out-of-memory condition for the seven-layer group;
3. the M23 metrics compare candidates directly against BF16 teacher logits.

## Teacher-forced restoration screen

All values are averaged over continuation tokens. KL is
`KL(teacher || candidate)`. NLL recovery is relative to the fully compressed
V1 NLL degradation of `0.2397494`.

| Configuration | Restored layers | Student NLL | NLL degradation | NLL degradation recovered | Teacher→student KL | Top-1 agreement | Elapsed | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 | all | 0.3637437 | 0.0000000 | 100.00% | 0.0000000 | 1.0000 | 23.21 s* | not isolated |
| LittleBit V1 | none | 0.6034931 | 0.2397494 | 0.00% | 3.4907138 | 0.4680 | 16.20 s | 7,815 MiB |
| V1 + BF16 layer 42 | 42 | 0.5810022 | 0.2172585 | 9.38% | 3.4777226 | 0.4660 | 12.68 s | 8,170 MiB |
| V1 + BF16 layers 38–44 | 38–44 | 0.5271738 | 0.1634301 | 31.83% | 2.8987288 | 0.4920 | 12.56 s | 11,544 MiB |
| V1 + BF16 layers 4–5 | 4–5 | 0.5971127 | 0.2333690 | 2.66% | 3.5529339 | 0.4720 | 12.08 s | 9,357 MiB |

\*Teacher elapsed includes checkpoint loading and two deterministic forwards.

The seven-layer difficult-region restoration is the strongest initial result:
it recovers 31.83% of the V1 target-token NLL degradation, reduces KL by
16.96%, and improves top-1 agreement by 2.40 percentage points. Layer 42
alone recovers only 9.38%, despite its very high local reconstruction error.
The low-error layers 4–5 provide only 2.66% recovery, supporting the
model-level sensitivity approach over local L2 ranking alone.

### Per-sequence results

| Sequence | V1 NLL Δ | Layer 42 NLL Δ | Layers 38–44 NLL Δ | Layers 4–5 NLL Δ |
|---:|---:|---:|---:|---:|
| 0 | -0.0715 | -0.0555 | -0.0277 | -0.0700 |
| 1 | 0.1042 | 0.1046 | 0.0134 | 0.1037 |
| 2 | 0.6465 | 0.6324 | 0.5697 | 0.6410 |
| 3 | 0.0737 | 0.0008 | 0.0507 | 0.0335 |
| 4 | 0.4890 | 0.4312 | 0.3506 | 0.4958 |

Negative degradation means the candidate scored slightly better than BF16 on
that sequence's teacher-forced target tokens; it is not evidence that the
compressed model is globally better.

## Decision and next action

The initial screen establishes that the evaluator is numerically usable and
that restoring layers 38–44 has a meaningful model-level effect. The next
action is therefore to construct a **dense INT4-G32 software hybrid for
layers 38–44**, retaining LittleBit V1 for the other layers, and compare it
against:

1. fully compressed V1;
2. BF16 restoration of layers 38–44;
3. the same hybrid with a smaller restoration subset if storage requires it.

That comparison must report exact packed bytes, resident memory, target-token
NLL/KL/top-1 metrics, and runtime. The five-row smoke corpus should be kept as
a regression test, while the larger disjoint coding corpus can be expanded
after the dense-INT4 path is validated.

## Known blockers

- The current initial corpus has only five sequences.
- Existing HumanEval generations are partial and have a high malformed-output
  rate; they remain diagnostic only.
- Seven restored BF16 MLPs require CPU offload on a 12 GiB GPU. A dense INT4
  hybrid should reduce this pressure, but its resident-memory behavior is
  not yet measured.
- No conventional dense INT4 hybrid has been built or evaluated yet.

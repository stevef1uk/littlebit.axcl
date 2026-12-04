# M23 Hybrid Results

## Scope

This report covers the first software-only hybrid construction. Production
LittleBit V1 assets, raw HumanEval files, physical runtimes, Raspberry Pi
services, and M22 training artifacts were not modified.

The dense INT4 implementation uses the same symmetric signed INT4-G32
convention as the existing project exporter: codes `[-7, 7]`, FP16 group
scales, low nibble first, and 32 weights per scale group. Original teacher
gate, up, and down weights were exported for layers 38–44 into
`results/m23_dense_int4/`.

## Dense INT4 export integrity and storage

All 21 projection exports passed:

- packed/unpacked code equality;
- independent decoded-weight equality;
- decoded matmul equality against the reference decoded matrix;
- finite values and shape checks.

Each restored layer contains:

- gate projection: packed INT4 plus scales;
- up projection: packed INT4 plus scales;
- down projection: packed INT4 plus scales.

| Representation | Seven-layer bytes |
|---|---:|
| LittleBit V1 compact archives replaced | 403,253,214 |
| Dense INT4-G32 packed/metadata archives | 836,086,286 |
| Increment | **432,833,072** |

The dense INT4 directory occupies approximately 798 MiB on disk. This is
approximately 119,440,898 bytes per MLP archive, versus 57,607,602 bytes for
the corresponding V1 compact archive.

## Seven-layer smoke-corpus comparison

The five-sequence v3 corpus was evaluated with identical continuation-token
boundaries. NLL recovery is relative to fully compressed V1 degradation
`0.2397494`.

| Configuration | NLL | NLL degradation | Recovery | KL | Top-1 | RSS | VRAM allocated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 | 0.3637437 | 0.0000000 | 100.00% | 0.0000000 | 1.0000 | — | — |
| LittleBit V1 | 0.6034931 | 0.2397494 | 0.00% | 3.4907138 | 0.4680 | 7,815 MiB | — |
| BF16 layers 38–44 | 0.5271738 | 0.1634301 | 31.83% | 2.8987288 | 0.4920 | 11,544 MiB | — |
| Dense INT4 layers 38–44 | 0.5222846 | 0.1585408 | 33.87% | 2.9514091 | 0.4920 | 8,277 MiB | 9,473 MiB |

The dense INT4 candidate retained **91.1% of the BF16 restoration's KL
improvement** and matched its measured top-1 agreement. Its target-token NLL
was slightly better than the BF16-restored result on this smoke corpus; this
is not evidence that INT4 is generally superior to BF16.

The detailed candidate artifact is
`results/m23_screen_dense_int4_38_44.json`.

## Coarse BF16 sensitivity sweep

Each group contains six consecutive MLPs and was compared with fully
compressed V1 on the same five sequences. Recovery is relative to the V1
NLL degradation `0.2397494`.

| Rank | Group | NLL degradation | NLL recovery | KL | Top-1 |
|---:|---|---:|---:|---:|---:|
| 1 | 42–47 | 0.0279082 | 88.36% | 2.0046697 | 0.6000 |
| 2 | 36–41 | 0.1727303 | 27.95% | 3.3355777 | 0.5020 |
| 3 | 18–23 | 0.1837859 | 23.34% | 3.2923100 | 0.4840 |
| 4 | 12–17 | 0.1998911 | 16.62% | 3.3238909 | 0.4840 |
| 5 | 24–29 | 0.2229623 | 7.00% | 3.7859311 | 0.4800 |
| 6 | 0–5 | 0.2355474 | 1.75% | 3.1955247 | 0.5000 |
| 7 | 6–11 | 0.2380736 | 0.70% | 3.2295711 | 0.4920 |
| 8 | 30–35 | 0.2508950 | -4.65% | 3.0720510 | 0.4740 |

The strongest-group cumulative control, BF16 layers 36–47, produced NLL
degradation `-0.0095778`, KL `2.1780255`, and top-1 agreement `0.6120`.
Negative NLL degradation on this five-sequence smoke set is a small-sample
result, not proof that the restored model is better than the teacher.

The individual group artifacts are `results/m23_screen_group_*.json`, and
the cumulative artifact is `results/m23_screen_group_36_47.json`.

## Expanded 32-sequence validation

The retained activation manifests referenced source files under
`/usr/local/lib/python3.12` that are not present in this workspace, so those
manifest rows could not be regenerated without inventing missing source
content. To avoid delaying the model-level result, a provisional 32-sequence
corpus was built from non-HumanEval repository Python source files under
`runtime/`, `evaluation/`, and `research/`. It is disjoint from the retained
HumanEval task set and uses fresh source hashes, but it should be replaced by
the original external coding corpus if that source is recovered.

Because 32 full-vocabulary logits exceed the 12 GiB GPU budget, the
validation was run as fresh four-sequence subprocesses. No full logits were
retained; each chunk was teacher-compared before cleanup.

| Configuration | NLL | NLL degradation | Recovery | KL | Top-1 |
|---|---:|---:|---:|---:|---:|
| LittleBit V1 | 2.6164966 | 1.1393164 | 0.00% | 1.2106335 | 0.6310 |
| BF16 layers 38–44 | 2.2394096 | 0.7622294 | 33.10% | 0.7824814 | 0.7039 |
| Dense INT4 layers 38–44 | 2.2416082 | 0.7644279 | 32.90% | 0.7854271 | 0.7055 |

On this provisional corpus, dense INT4 retained approximately **99.4% of
the BF16 restoration NLL benefit** and approximately **99.0% of its KL
benefit**. Top-1 agreement was marginally higher than BF16. The result
supports the seven-layer dense INT4 hybrid as a credible storage-quality
candidate, subject to validation on recovered external coding sources.

Artifact: `results/m23_expanded_hybrid_screen.json`.

## HumanEval extraction audit

Raw files were not changed. The raw and normalized results below use the
same deterministic isolated executor for both models. Normalization only
truncates at the first Markdown fence; it does not edit Python tokens,
repair syntax, consult solutions, or select different extraction rules per
model.

| Model | Raw pass | Raw malformed | Raw fail | Normalized pass | Normalized malformed | Normalized fail |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 5 | 21 | 0 | 21 | 3 | 2 |
| LittleBit V1 | 6 | 19 | 1 | 10 | 14 | 2 |

Transition counts:

- BF16: 16 malformed outputs became valid after formatting-only truncation;
  3 remained malformed and 2 became runtime failures.
- LittleBit V1: 4 malformed outputs became valid; 14 remained malformed and
  1 became a runtime failure. The one raw runtime failure remained a failure.

Therefore the original BF16 malformed count was predominantly caused by
trailing Markdown/explanatory output, while LittleBit V1 has a substantially
larger genuine invalid-code remainder. These partial generations remain
diagnostic and are not used for hybrid selection.

Artifacts:

- `results/m23_humaneval_paired_score.json`
- `results/m23_humaneval_extraction_audit.json`

## Recommendation and blockers

The **seven-layer dense INT4-G32 restoration of layers 38–44** is the
smallest constructed hybrid with a reproducible model-level improvement and
near-complete retention of the BF16 benefit on the provisional 32-sequence
validation. It adds approximately 433 MB over the replaced V1 archives and
keeps the measured smoke-screen RSS below the BF16-restored configuration.

The next targeted candidate should be a dense INT4 restoration of layers
42–47, because that group was the strongest independent sensitivity result.
It should be compared against the seven-layer 38–44 hybrid before any
12-layer or physical deployment work.

The main blocker is corpus provenance: the original validation/test source
files referenced by the retained activation manifests are absent. No missing
source content was reconstructed or silently substituted.

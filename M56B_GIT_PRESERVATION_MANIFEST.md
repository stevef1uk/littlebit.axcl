# M56B LittleBit Git Preservation Manifest

This is a review manifest, not a staging list. It identifies untracked
LittleBit material that should be reviewed for version control while excluding
large generated binaries and local environments. Nothing in this manifest was
staged or modified.

## Preserve as source and reproducible tooling

Review and preserve the source files under these untracked trees:

- `benchmarks/` — benchmark harnesses, probes, native test code, and small
  reference/result files.
- `experiments/` — experiment drivers, shared helpers, prompts, and small
  experiment metadata/results.
- `export/` — export/build scripts and manifests.
- `research/` — research scripts, plans, reports, hypotheses, inventories,
  resource logs, and small numerical results.
- `runtime/` — runtime implementations, C/C++ helpers, and test utilities.
- `training/` — training/evaluation scripts, configuration, validation tools,
  and small result metadata.
- `evaluation/` — evaluation scripts and small configuration/results, excluding
  local environments, datasets, model outputs, and generated checkpoints.

Source extensions to preserve when they are human-authored:

```text
*.py  *.pyi  *.cpp  *.hpp  *.h  *.sh  *.toml  *.yaml  *.yml  *.cfg
```

## Preserve numerical results and manifests

Review and preserve small, named, reproducible numerical evidence and
configuration files, especially:

- JSON/CSV result files under `benchmarks/`, `experiments/`, `research/`,
  `training/`, and `evaluation/`.
- `research/**/asset_inventory.json`, layer metrics, experiment design files,
  and result summaries.
- Benchmark reference JSON and machine-readable model/config manifests.
- Root `weight_compression_results.json` and `test_weight_compression.py`.

Do not preserve JSON/CSV merely because it exists: exclude raw traces,
temporary timestamped dumps, cache metadata, dataset shards, and files inside
virtual environments or generated result/checkpoint directories unless the
result is a deliberately cited experiment record.

## Preserve documentation

The untracked documentation candidates include:

- Root `AGENTS.md`.
- Root `CONVENTIONAL_*`, `M23_*`, and `M31_QUALITY_REPORT.md` documents.
- `docs/RESULTS_COMPACT_MLP_LAYER1_PREP.md`.
- Markdown under `benchmarks/m34/`, `experiments/`, and `research/`.
- `littlebit-readme-update/README.md` and its `docs/` files.
- Research plans, handovers, reports, summaries, hypotheses, and README files
  adjacent to the source they document.

`M56B_REPORT.md` is the inventory report for this review.

## Explicitly exclude from Git

Keep these on local storage only:

```text
checkpoints/
models/
compiled/
training/checkpoints/
training/activations/
evaluation/.venv-*/
evaluation/datasets/
**/checkpoint/
**/checkpoints/
**/activations/
**/results/                 # except explicitly selected small evidence
*.safetensors
*.pt
*.pth
*.bin
*.axmodel
*.onnx
*.npy
*.npz
*.ckpt
*.gguf
*.tar
*.tar.gz
*.zip
*.whl
*.so
*.o
*.incomplete
__pycache__/
*.pyc
```

The exclusion list is intentionally conservative around `**/results/`:
small, human-selected numerical evidence can be promoted into Git, while
large generated tensors, checkpoints, raw traces, and temporary outputs
remain excluded.

## Current preservation baseline

Before creating this manifest, the tracked worktree states were:

```text
 D docs/HANDOVER.md
 D docs/NEXT_TASK.md
 M docs/RESULTS_SUMMARY.md
```

These states must remain unchanged. The manifest does not authorize staging,
committing, pushing, deleting, moving, or modifying any existing path.

## Review commands

These commands enumerate candidates without changing the worktree:

```bash
git ls-files --others --exclude-standard
git ls-files --others --exclude-standard -- \
  'benchmarks/**' 'experiments/**' 'export/**' 'research/**' \
  'runtime/**' 'training/**' 'evaluation/**' 'docs/**'
git check-ignore -v --no-index path/to/candidate
```

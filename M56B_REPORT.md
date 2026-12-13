# M56B Storage and Git Preservation Report

Inventory date: 2026-12-04. This report was created as a new file; no
existing files, tracked states, Docker images, Docker volumes, or home
repository data were modified.

## Preservation boundary and current Git state

The existing tracked-file state before this report was created was:

```text
 D docs/HANDOVER.md
 D docs/NEXT_TASK.md
 M docs/RESULTS_SUMMARY.md
```

Those deletions and modification are preserved. No reset, checkout, staging,
commit, push, deletion, move, or dependency change was performed.

The worktree contained 5,356 untracked paths before this report. The largest
untracked groups were `evaluation/` (3,208), `training/` (1,542),
`research/` (339), `benchmarks/` (121), and `experiments/` (99). The
separate `M56B_GIT_PRESERVATION_MANIFEST.md` records what should be retained
for source, research, results, manifests, and documentation review.

## `~/.git` purpose

`/home/stevef/.git` is a 12 GiB non-bare Git repository for the user's
Gastown/beads coordination workspace, not a LittleBit source repository. Its
configuration has `hooksPath = /home/stevef/.beads/hooks` and
`[beads] role = maintainer`; its 377 tracked paths are mostly `.beads`
metadata/issues/hooks and `gt/` rig, mayor, and project configuration. Recent
commits are `bd init: initialize beads issue tracking` and `chore: register rig
...` commits, and it has only a `main` branch.

The repository is unrelated to LittleBit preservation. It was inspected only
to establish its purpose and was not modified. It is not a deletion target in
this task; any future cleanup requires a separate explicit decision because it
contains coordination history.

## Largest directories outside LittleBit

Measured with `du -x --max-depth=1`:

| Area | Largest directories |
|---|---|
| `~/.local` (28 GiB) | `share` 26 GiB, `bin` 1.5 GiB |
| `~/.local/share` | `opencode` 22 GiB, `Trash` 1.2 GiB, `uv` 1.1 GiB, `pnpm` 726 MiB, `aws-cli` 277 MiB, `containers` 208 MiB |
| `~/.config` (13 GiB) | `Cursor` 7.3 GiB, `Code` 4.1 GiB, `google-chrome` 406 MiB, `Antigravity` 325 MiB |
| `~/.cache` (5.9 GiB) | `ms-playwright` 2.0 GiB, `uv` 1.6 GiB, `copilot` 1.4 GiB, `google-chrome` 763 MiB |
| `~/dev` (279 GiB) | `agents` 20 GiB, `llama.cpp` 18 GiB, `my_udemy_stuff` 12 GiB, `public_emotion_project` 9.4 GiB, `my_avitar` 7.2 GiB, `FreeToken` 6.7 GiB, `macko_spmv` 6.5 GiB, `artificial_mind` 6.1 GiB, `Qwen3-1.7B` 4.6 GiB, `work` 3.3 GiB |

`~/dev/littlebit.axcl` was excluded from the outside-LittleBit comparison.

## Reproducible caches versus application data

### Safely reproducible, subject to normal application/tool shutdown

These are caches or installable tool payloads whose contents can generally be
regenerated:

- `~/.cache/ms-playwright` (2.0 GiB): Playwright browser revisions.
- `~/.cache/uv` (1.6 GiB): uv package/archive and temporary download cache.
- `~/.cache/copilot` (1.4 GiB): Copilot package cache.
- `~/.cache/google-chrome` (763 MiB), `~/.cache/chromium` (61 MiB), and
  `~/.cache/ms-playwright-go` (128 MiB): browser caches/runtime payloads.
- `~/.cache/node-gyp` (65 MiB), `~/.cache/pip` (6.6 MiB),
  `~/.cache/huggingface` (3.8 MiB), `~/.cache/typescript` (7.5 MiB), and
  `~/.cache/go-build` (16 KiB): package/build caches.
- `~/.local/share/pnpm/store` (663 MiB): package store; do not confuse it with
  project data under the rest of `~/.local/share/pnpm`.

These were identified only; no cache was deleted.

### Application data or potentially valuable user state

Do not treat these as disposable caches without an application-specific
backup/retention decision:

- `~/.local/share/opencode` (22 GiB), including logs, snapshots, storage, and
  tool output.
- `~/.config/Cursor/User/globalStorage` (6.9 GiB),
  `workspaceStorage` (137 MiB), and history (200 MiB).
- `~/.config/Code/User`, `workspaceStorage`, `globalStorage`, and
  `agentSessionData`.
- `~/.local/share/Trash` (1.2 GiB): recoverable user files, not a cache.
- `~/.local/share/uv/python` and `~/.local/share/uv/tools`: installed runtimes
  and tools, not merely download cache.
- `~/.local/share/containers/storage`: local container storage.

## Docker image review

No Docker image was deleted. Running images/containers are protected:

- `pulsar2:7.0-patch1-lite` — 3.53 GiB, used by running
  `littlebit-pulsar2-v7`.
- `pulsar2:4.2` — 8.40 GiB, used by running
  `littlebit-pulsar2-gpu`.
- `moby/buildkit:buildx-stable-1` — 249 MiB, used by the running buildx
  builder.

The following named images had no container using the image reference at
inventory time. They are individually reviewed, but none was removed:

| Image | Size | Assessment |
|---|---:|---|
| `pulsar2:6.0-lite` | 3.08 GiB | **Protect**: Pulsar2 image, per requirement |
| `playwright-go-test:latest` | 2.32 GiB | Reproducible test image; retain unless its test workflow is retired |
| `pingapp-playwright:latest` | 2.39 GiB | Reproducible test image; retain pending project-owner confirmation |
| `test-playwright:latest` | 2.34 GiB | Reproducible test image; last container exited with status 1; retain for diagnosis |
| `finally-foundation-check:latest` | 314 MiB | Reproducible project test image; retain pending workflow confirmation |
| `test-app:latest` | 315 MiB | Reproducible project test image; last container exited 0; retain pending workflow confirmation |
| `finally-test:latest` | 143 MiB | Reproducible project test image; retain pending workflow confirmation |
| `taskboard:local` | 33.2 MiB | Local application image; retain pending application confirmation |
| `nats:latest` | 19.1 MiB | Small infrastructure image; retain pending dependent-stack confirmation |
| `alpine:latest` | 8.43 MiB | Base utility image; reproducible, low reclamation value |

There were also dangling `<none>` image layers from prior builds. They were
not removed because their relationship to reproducible build history was not
established.

## Docker volumes

All Docker volumes are protected by this inventory. In particular, the
persistent database volumes include `demo_postgres-data` (3.547 GiB),
`deploy_pgdata` (48.13 MiB), `agent-gateway*_postgres-data`,
`agw-main-*_postgres-data`, and `agw-user-test_postgres-data`; Redis, gateway,
authz, token-service, web, Gmail, Go module/build, and anonymous volumes are
also retained. The largest non-database volumes measured were
`agentgw-aws-tests_go-build` (1.087 GiB), `buildx_buildkit_agent-gateway-builder0_state`
(211.6 MiB), and `agentgw-aws-tests_go-modules` (121.5 MiB).

No volume pruning or container operation was performed.

## Large generated artifacts to exclude from Git

The worktree contains model and generated training artifacts that should
remain on storage but not enter Git:

- `checkpoints/`, `models/`, and `compiled/`: model weights and compiled
  runtime binaries.
- `training/checkpoints/` and `training/activations/`: PyTorch checkpoints and
  activation tensors.
- `research/**/results/` and evaluation result/checkpoint trees: generated
  experiment state where the files are large or reproducible.
- Hugging Face `.cache`/`.incomplete` downloads under model directories.
- Extensions including `.safetensors`, `.pt`, `.pth`, `.bin`, `.axmodel`,
  `.onnx`, `.npy`, `.npz`, `.ckpt`, `.gguf`, `.tar`, `.tar.gz`, `.zip`,
  `.whl`, `.so`, and compiled object files.

The measured large-artifact scan found approximately 343 files and 180.9 GiB
in model/training/checkpoint families, plus additional large generated binary
files. Representative files include multi-gigabyte Qwen safetensors,
PyTorch checkpoints, `.bfloat16.bin` embeddings, and `.axmodel` outputs.
These are generated or externally sourced binary artifacts, not source to
preserve in Git.

## Existing `.gitignore` review and proposed improvements

The root `.gitignore` already excludes the main model, compiled, checkpoint,
activation, Python-environment, credential, and binary suffix families. The
LittleBit upstream `.gitignore` separately excludes upstream build/output,
checkpoint, cache, and environment paths.

Proposed changes, **not applied**:

1. Add explicit repository-local generated trees such as
   `/evaluation/.venv-*/`, `/evaluation/datasets/`,
   `/training/evaluation/`, `/research/**/results/`, and
   `/experiments/**/checkpoints/` where generated output is not already covered.
2. Add common generated result/cache suffixes and directories used here:
   `*.sqlite`, `*.sqlite3`, `*.db`, `*.lock`, `.cache/`, `wandb/`,
   `tensorboard/`, and `*.incomplete`.
3. Add explicit `**/checkpoint/`, `**/checkpoints/`, `**/activations/`, and
   `**/results/` rules only after checking for small hand-authored
   documentation or manifests that must remain visible.
4. Keep source scripts, small JSON numerical results, manifests, and Markdown
   explicitly trackable; do not use a blanket rule that hides all JSON or
   Python.
5. Consider a repository policy for generated benchmark JSON: preserve small,
   named, reproducible result files while excluding large raw traces and
   temporary timestamped dumps.

No ignore rule was changed.

## Outcome

The only new files from this task are this report and the separate preservation
manifest. All existing modified/deleted tracked-file states remain intact.

## Proposed reclaim totals

These are proposals only; no deletion or Docker cleanup was performed.

- **Low-risk reproducible caches:** 5,945,829,207 bytes (about 5.54 GiB),
  comprising the measured cache directories listed in the machine-readable
  manifest.
- **Moderate-risk candidates:** 2,246,764,367 bytes (about 2.09 GiB),
  comprising the pnpm store, local container storage, Trash, and unique layers
  of unused non-Pulsar2 named images. These require application/workflow
  confirmation before removal.
- **Total proposed reclaimable space:** 8,192,593,574 bytes (about 7.63 GiB).

The 22.42 GiB `~/.local/share/opencode` application-data tree is not included
in the proposed reclaim total. Pulsar2 images, running images, dangling image
layers, and all Docker volumes are also excluded from the proposal.

The exact machine-readable proposal is
`experiments/m56/m56b_proposed_deletions.json`. The independent review package
is `experiments/m56/m56b_audit.tar.gz`.

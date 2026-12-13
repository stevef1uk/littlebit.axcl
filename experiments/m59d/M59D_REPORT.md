# M59D — Deployment integration and checkpoint closure

## Result

M59C deployment consistency is confirmed. The validated M59C runtime files on
OMEN and the Raspberry Pi are byte-identical. The conventional constructor
retains `allocate_host_kv=True` by default, while `PersistentHybrid` explicitly
uses `allocate_host_kv=False`.

## Provenance and source state

- OMEN repository: `stevef1uk/littlebit.axcl`
- Branch: `main`
- HEAD: `98755d6f7d4384a9d42a549002b4f08f6ec089ad`
- HEAD is ahead of `origin/main` by one commit.
- The M59C runtime changes are uncommitted working-tree changes; unrelated
  pre-existing deletions and untracked files were preserved.
- `runtime/qwen14b_hybrid_cpu.py` SHA-256:
  `aae5f1643a92d132dba53b1fac7a96a2caa3b245b925d75475d145f0976d52af`
- `runtime/qwen14b_hybrid_persistent_kv.py` SHA-256:
  `026f4dabb2479894b197b7ae215984888663269f2b482260619cf9b0a95f9e7a`
- The same two hashes were measured on the Pi.
- Exact M59C diff:
  `experiments/m59c/m59c_runtime.diff`, SHA-256
  `f54bbecd4f253e4d999134b616afe4da7d1ae9d08c03d03fcd0a6433900c39ac`.

## Evidence and checkpoint

All M59A, M59B and M59C evidence remains present and unchanged under
`experiments/m59a_baseline/`, `experiments/m59b/` and `experiments/m59c/`
(29 files; approximately 25.6 MB total). The append-only M59A–M59C milestone
section was added to `docs/RESULTS_SUMMARY.md` at line 114. No prior checkpoint
content was rewritten.

The recorded M59C validation remains the reference: host K/V descriptors were
absent from `PersistentHybrid`; CPU-tail caches were unchanged; CMM was
18 MiB baseline, 6,658 MiB peak and 18 MiB after cleanup; logits were
bit-identical against conventional execution; greedy IDs and repeated reset
outputs matched; and maximum-context decode reached position 1023.

## M44C preservation

The Pi remains an exported deployment tree without Git metadata. Protected
M44C source hashes on the Pi are unchanged:

- `benchmarks/m44c/native.cpp`:
  `101b7ba8822ba3413a0ceff6935786e51311a679c39376b44d61b5008ba1908e`
- `runtime/littlebit_llm.py`:
  `333f0e598003962229d782b4fceb6f71e00f5b88d2a9a7489c1f255468f5c022`
- `runtime/qwen7b_persistent_kv.py`:
  `f65461a6c98fa18c3fd058b6b539f41b3f68ee3d6ba649c7d8947903fd2d98d9`

Protected Pi assets remain present and owned by `stevef`:
`models/m31_qwen7b_m4_ctx2048` (4,520,408,029 bytes) and
`models/qwen_coder_05b_s4_ctx1024` (359,421,760 bytes). The corresponding
model directories are not present in the OMEN checkout, so OMEN cannot provide
an independent local asset hash; this is a provenance limitation, not evidence
of change.

## Scope and limitations

This closure used source inspection, hashes, filesystem inventory and the
existing M59A–M59C evidence only. No runtime experiment, compilation, model
download, cleanup, source optimization or M44C modification was performed.

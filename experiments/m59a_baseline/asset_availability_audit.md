# M59A 14B asset availability audit

## Result

The runtime path is correct, but the 14B binary package was not deployed to
that path on the Raspberry Pi. The binaries are present on OMEN under
`compiled/qwen_coder_14b_s4_ctx1024/`, while the runtime resolves only
`models/qwen_coder_14b_s4_ctx1024/`.

## Expected path and runtime resolution

`runtime/qwen14b_hybrid_cpu.py:22` defines:

```text
ROOT / models/qwen_coder_14b_s4_ctx1024
```

The same `MODEL` path is used for the embedding at
`runtime/qwen14b_hybrid_cpu.py:146-149` and the 48 NPU layer files at
`runtime/qwen14b_hybrid_cpu.py:165-168`.

There is no environment-variable or alternate model-path override in this
runtime. `runtime/qwen14b_hybrid_persistent_kv.py` imports the same `MODEL`
constant and uses it at lines 167-172.

## Inventory

### OMEN

`models/qwen_coder_14b_s4_ctx1024/` is absent.

The complete compiled binary set exists at
`compiled/qwen_coder_14b_s4_ctx1024/`:

| Asset | Count | Bytes |
|---|---:|---:|
| `model.embed_tokens.weight.bfloat16.bin` | 1 | 1,557,135,360 |
| `qwen2_p128_l{0..47}_together.axmodel` | 48 | 7,569,669,888 |
| `qwen2_post.axmodel` | 1 | 854,134,784 |
| **Total** | **50** | **9,980,940,032** |

These files are ignored by Git (`.gitignore:3`) and are not tracked.

### Raspberry Pi

`models/qwen_coder_14b_s4_ctx1024/` contains only the eight tokenizer files:

- `config.json`
- `generation_config.json`
- `LICENSE`
- `merges.txt`
- `model.safetensors.index.json`
- `tokenizer_config.json`
- `tokenizer.json`
- `vocab.json`

Missing from the Pi:

- `model.embed_tokens.weight.bfloat16.bin`
- `qwen2_p128_l0_together.axmodel` through
  `qwen2_p128_l47_together.axmodel`
- `qwen2_post.axmodel`

The existing CPU-tail assets are present on both systems:
`models/cpu_layers_int4/` and `models/cpu_head_int4/`.

## Documentation and manifests

`docs/DESIGN.md:3483-3490` records the build output path as
`compiled/qwen_coder_14b_s4_ctx1024` and explicitly instructs transferring the
compiled artifacts and tokenizer to
`models/qwen_coder_14b_s4_ctx1024/` on the Pi. The tokenizer is therefore
deployed, but the compiled binary transfer is incomplete.

`export/export_14b_embeddings.py:8-38` confirms that the missing embedding is
generated into the compiled directory and is expected to be
1,557,135,360 bytes.

No tracked manifest contains the 14B binary inventory; the files are
deployment artifacts excluded by Git.

## Minimum restoration action

Copy the 50 files from the existing OMEN compiled directory into the existing
Pi model directory, preserving the tokenizer subdirectory and filenames.
Then verify the 50 expected binary files and their sizes or hashes before
rerunning M59A Stage 1.

No runtime or configuration change is required. No download, regeneration,
symlink, move or deletion was performed by this audit.

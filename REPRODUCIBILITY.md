# Reproducing the M44C deployment

This is a reconstruction of the successful commands, not a completed clean-machine replication. Read GETTING_STARTED.md first. All build commands below run on the workstation unless marked Pi. Preserve original models and never overwrite a failed or existing build without inspection.

## Provenance and downloads

The 7B source revision is c03e6d358207e414f1eca0bb1891e29f1db0e242 (Qwen/Qwen2.5-Coder-7B-Instruct). The original 0.5B source revision and complete upstream hash list have not been recovered in this package. Recover these from the original download cache or records; do not assume the current main branch is identical. With the Hugging Face CLI installed and DRAFT_REVISION set to the verified 40-character commit, run `scripts/download_models.sh`. Verify upstream shard hashes separately. Transfer hashes only prove transfer integrity.

## Convert target weights

```bash
docker run --rm -it --gpus all --shm-size=8g -v "$PWD:/workspace" -w /workspace pulsar2:4.2
```

Inside the container:

```bash
python3 scripts/prepare_checkpoint.py checkpoints/Qwen2.5-Coder-7B-Instruct checkpoints/m31_qwen7b_rtn_int4
```

RTN symmetric group128, FP16 scales, maxabs/7, signed nibble range -8..7, legacy GPTQ zero point minus one. This is not calibrated GPTQ. Nonquantized tensors converted to FP16. Packed round-trip checks do not establish quality. Original BF16 embeddings are exported separately below.

## Compile

Exit the container. `scripts/compile_models.sh target` and `scripts/compile_models.sh draft` print commands without running them. Add `--execute` to launch each build explicitly. Target reproduces M31 including historical parallel=2 (approximately 176 minutes); draft uses original S4 4.2 route, parallel=4, with build time and exact historical environment not independently recovered. Do not substitute M45. Target selective prefix groups 4/128/512 are essential; the native runtime expects group4 capacity512. Compiler checks are not a model-quality benchmark.

## Assemble deployment directories

On the workstation (fresh paths only):

```bash
mkdir -p models/m31_qwen7b_m4_ctx2048 models/qwen_coder_05b_s4_ctx1024
for d in m31_qwen7b_m4_ctx2048 qwen_coder_05b_s4_ctx1024; do
  cp -n compiled/"$d"/*.axmodel models/"$d"/
done
for pair in 'Qwen2.5-Coder-7B-Instruct m31_qwen7b_m4_ctx2048' 'Qwen2.5-Coder-0.5B-Instruct qwen_coder_05b_s4_ctx1024'; do
  read -r src dst <<< "$pair"
  for f in tokenizer.json tokenizer_config.json generation_config.json vocab.json merges.txt config.json LICENSE; do
    if [ -f checkpoints/"$src"/"$f" ]; then cp -n checkpoints/"$src"/"$f" models/"$dst"/; fi
  done
done
```

In the PyTorch container used above:

```bash
python3 scripts/export_embeddings.py checkpoints/Qwen2.5-Coder-7B-Instruct models/m31_qwen7b_m4_ctx2048/model.embed_tokens.weight.bfloat16.bin
python3 scripts/export_embeddings.py checkpoints/Qwen2.5-Coder-0.5B-Instruct models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin
```

Exit Docker, inspect file ownership (container outputs may be root-owned; fix only newly created paths if needed), deploy using GETTING_STARTED.md. Do not overwrite existing models.

## Evidence and acceptance

On Pi run scripts/benchmark.sh with no other worker. Save stdout/stderr, AXCL version, CMM before/after, temperatures, throttling flags (`vcgencmd get_throttled` if available), compiler logs and SHA256 manifests. Reference prompts and IDs are in benchmarks/m44c/reference.json. Report aggregate tokens divided by aggregate decode seconds, not the mean of individual rates. Report prefill separately and label estimates. M44B isolated draft 30.06 t/s, M44C 7.774 t/s aggregate, API example 7.552 t/s decode for 512 tokens; these are different workloads. Do not claim full-context 8 t/s or broad coding equivalence from these tests. For new compiler builds compare exact reference tokens first, then matched acceptance and end-to-end timing. The 14B residency problem and M45 acceptance remain open. See DESIGN.md for historical LittleBit experiments and negative results; this package reproduces the deployment route, not every historical training experiment.

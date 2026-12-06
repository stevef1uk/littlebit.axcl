# Reproducibility — 7B (`M31/M44C/M45/M48`) and 14B 4K (`M60–M62`)

**Updated 6 December 2026.** This document records the exact build recipes, exporters, and Pi verification commands used for **both** deployed architectures (`7B M44C` and `14B M62`). It is an operator reproduction record, **not** an automated clean-room installer. Preserve already compiled `.axmodel` artifacts rather than rebuilding unnecessarily.

---

## 1. Source checkpoint provenance

- **7B target source:** `Qwen/Qwen2.5-Coder-7B-Instruct`, revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` (converted to groupwise RTN INT4, G128, legacy GPTQ layout in M31).
- **14B target source:** `Qwen/Qwen2.5-Coder-14B-Instruct` (NPU layers `0..37` compiled directly to Pulsar2 `s4` at `vocab_size=256`; CPU tail layers `38..47` and dense LM head quantized to block-32 asymmetric-signed INT4).
- **0.5B draft source:** `Qwen/Qwen2.5-Coder-0.5B-Instruct` (compiled on NPU for 7B M44C/M45; exported to `models/cpu_draft_05b_int4/` block-32 INT4 on Pi 5 CPU for 14B M62). Exact upstream `main` hash of the 0.5B cache used originally was not pinned.

---

## 2. Reproducing 7B (`M31 / M44C / M45`, 2K context)

### OMEN preparation & compilation (preserve existing artifacts if present)

- `scripts/prepare_checkpoint.py checkpoints/Qwen2.5-Coder-7B-Instruct checkpoints/m31_qwen7b_rtn_int4`
- `scripts/compile_models.sh target` (`Pulsar2 7.0-patch1-lite`, `bf16` hidden, `s4` weights, `s8` post head, `kv_cache_len=2047`, `prefill_len=4`, `last_kv_cache_len` `4/128/512`, `parallel=2`, `~2 h 56 min`).
- Original 0.5B draft: `Pulsar2 4.2`, `kv_cache_len=1023`, `prefill_len=128`, `parallel=4`. Optional M45 RTN draft: `Pulsar2 7.0-patch1`, `parallel 4` (`8m 25s`).
- Export BF16 embeddings (`1,089,994,752` B for 7B; `272,269,312` B for 0.5B) and deploy with `scripts/deploy_rpi.sh` (verifies transfer checksums).

### Pi build, regression & API

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/check_environment.sh pi
scripts/build_runtime.sh
scripts/benchmark.sh
# Optional M45 check:
/usr/bin/python3 benchmarks/m44c/run.py --draft-model m45_qwen05b_s4_ctx1024 --validate-only
```

All three `benchmarks/m44c/reference.json` sequences (`17 + 80 + 80 = 177` tokens) must match exact M31 token IDs (`7.774 tok/s` historical aggregate; `4,892 MiB` loaded CMM, `18 MiB` cleanup). Start API via `scripts/start_server.sh` (with `M44C_API_KEY` on LAN).

---

## 3. Reproducing 14B 4K `m6` (`M60–M62`, 4,095-token context)

### OMEN 38-layer NPU build & INT4 CPU exports (preserve compiled artifacts if present)

1. **Slice 38-layer probe checkpoint (`vocab_size=256`, layers `0..37`, saves unused post-head build time):**
   ```bash
   python3 benchmarks/m62/make_38layer_probe.py   # -> checkpoints/m62_qwen14b_38l_probe/
   ```
2. **Compile `4K m6` NPU layers on OMEN (`31.7 GiB` host RAM; MUST use `--parallel 2`, peak `22,000 MiB` used; `--parallel 4` OOMs):**
   ```bash
   bash benchmarks/m62/run_m62_build.sh
   # Container: littlebit-pulsar2-v7, unset FLOAT_MATMUL_USE_CONV_EU
   # Flags: --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 \
   #   --kv_cache_len 4095 --prefill_len 6 --last_kv_cache_len 512 \
   #   --last_kv_cache_len 2048 --last_kv_cache_len 3968 --chip AX650 --parallel 2 --check_level 0
   ```
   Recorded duration: **`6h 32m 04s`**, `rc=0`, output `compiled/m62_14b_38l_m6_ctx4096/qwen2_p6_l0..l37_together.axmodel` (`6,319,034,930` B total; discard dummy `qwen2_post.axmodel`).
3. **Export CPU INT4 weights (verified `0 / 16,384,000` byte diffs against `layer_42/q_proj.bin`):**
   - Tail layers `38..41`: `benchmarks/m62/export_tail_layers.cpp` → `models/cpu_layers_int4_38_41/` (`688,406,528` B; paired with existing `models/cpu_layers_int4/` layers `42..47` and `models/cpu_head_int4/`).
   - 0.5B CPU draft: `benchmarks/m60/export_draft_05b_int4.cpp` → `models/cpu_draft_05b_int4/` (`309,011,968` B).
4. **Sync to Pi (`stevef@192.168.1.60`):**
   - `benchmarks/m62/sync_layers_to_pi.sh` transfers `qwen2_p6_l*_together.axmodel` cleanly (no `--delete`) and verifies identical local vs remote byte count (`6,319,034,930` B).

### Pi build, verification & API

```bash
cd ~/dev/littlebit.axcl
g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp -I/usr/include/axcl \
  benchmarks/m62/native_14b_m6_4k.cpp -L/usr/lib/axcl -laxcl_rt -o benchmarks/m62/native_14b_m6_4k

./benchmarks/m62/native_14b_m6_4k --self-test-cpu   # expects SELF_TEST_CPU_PASS (0 MiB CMM)
./benchmarks/m62/native_14b_m6_4k --benchmark       # 5-prompt suite + reset + 512/1500 long-ctx
/usr/bin/axcl/axcl-smi                              # verify 18 MiB idle CMM cleanup
```

Recorded M62 gates (`benchmarks/m62/pi_m62_4k_m6.log`): `cmm_aliased=6718 MiB / 7040 MiB`, `362/363` generated tokens matching `42+6` reference (`p1..p4` exact; `p5` single whitespace diff in `LRUCache`), `RESET_REPRO=PASS`, `5.388 tok/s` decode / `5.642 tok/s` prefill on `p1..p5`, `4.739 tok/s` (`512` ctx), `4.350 tok/s` (`1,500` ctx). Start HTTP + tool-calling API with `benchmarks/m62/serve_14b_m6_4k.sh`.

---

## 4. Reporting rules and unresolved gaps

- Always separate **measured** vs **estimated** numbers, and keep CMM before/after (`18 MiB` idle), thermal/throttle checks (`vcgencmd get_throttled`), prompt vs decode `tok/s`, and acceptance counts.
- Remaining gaps: clean-room automated installer, broad held-out coding benchmarks (Full HumanEval / LiveCodeBench vs BF16), and `8K` (`8,191`-token) context residency/throughput. Never start multi-hour builds or overwrite validated `.axmodel` artifacts without explicit approval.

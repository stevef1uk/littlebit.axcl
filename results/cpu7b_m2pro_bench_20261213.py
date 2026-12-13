#!/usr/bin/env python3
"""Controlled 7B INT4 (512 / 4K / 8K) benchmark on Apple M2 Pro Mac mini (CPU NEON,
--world 1) comparing directly against the 4-Pi TP-4 baseline."""

import subprocess
import time
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import EOS_TOKEN, PROMPTS, TOKENIZER_PATH
from cpu7b_pipeline_overlap_bench_20261213 import load_saved_references
from cpu_tp4_longctx_bench_20261213 import build_long_coding_prompt

MAC_SSH = ["ssh", "-o", "BatchMode=yes", "stevef@192.168.1.45"]
MAC_BIN = "/Users/stevef/dev/littlebit.axcl/tp-engine-longctx-mac"
MAC_MODEL = "/Users/stevef/dev/littlebit.axcl/models/cpu_qwen7b_full_cpu_20261211_1422"


def run_mac(
    name: str,
    prompt_ids: list[int],
    max_pos: int,
    kv_dtype: str,
    threads: int,
    tok: Tokenizer,
    max_tokens: int = 32,
    prefill_chunk: int = 16,
    ref_tokens: list[int] | None = None,
    timeout_s: int = 600,
):
    print(
        f"\n==================== M2PRO {name} (th={threads} max_pos={max_pos} "
        f"kv={kv_dtype} plen={len(prompt_ids)}) ====================",
        flush=True,
    )
    req_path = f"/tmp/m2pro_req_{name}.txt"
    row = f"0 0 {max_tokens} {EOS_TOKEN} " + " ".join(map(str, prompt_ids)) + "\n"
    subprocess.run(MAC_SSH + [f"cat > {req_path}"], input=row, text=True, check=True, timeout=15)

    cmd = (
        f"OMP_NUM_THREADS={threads} {MAC_BIN} --rank 0 --world 1 --peers 127.0.0.1 "
        f"--base-port 20400 --shard-dir {MAC_MODEL} --model-config qwen2_5_coder_7b "
        f"--max-pos {max_pos} --max-slots 1 --prefill-chunk {prefill_chunk} "
        f"--kv-dtype {kv_dtype} --threads {threads} --requests {req_path}"
    )
    t0 = time.monotonic()
    res = subprocess.run(MAC_SSH + [cmd], text=True, capture_output=True, timeout=timeout_s)
    wall_s = time.monotonic() - t0
    if res.returncode != 0:
        raise RuntimeError(f"M2 Pro run failed (rc={res.returncode}): {res.stderr}")
    out = res.stdout.strip()
    print(out, flush=True)

    got = []
    for ln in out.splitlines():
        if ln.startswith("LONGCTX_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            got = [int(t) for t in d["tokens"].split(",") if t]
    print(f"DECODED ({wall_s:.1f}s wall): {tok.decode(got)!r}", flush=True)
    if ref_tokens is not None:
        matched = sum(1 for a, b in zip(got, ref_tokens) if a == b)
        status = f"EXACT_{len(ref_tokens)}/{len(ref_tokens)}" if got == ref_tokens else f"DIFF({matched}/{len(ref_tokens)})"
        print(f"PARITY {name}: {status}", flush=True)


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    refs = load_saved_references()
    p0_ids = tok.encode(PROMPTS["p0"]).ids
    long_ids = tok.encode(PROMPTS["long"]).ids
    prompt_4k = build_long_coding_prompt(tok, 3840)
    prompt_8k = build_long_coding_prompt(tok, 7680)

    run_mac("p0_f32_th6", p0_ids, 4096, "f32", 6, tok, ref_tokens=refs["p0"])
    run_mac("p0_f16_th6", p0_ids, 4096, "f16", 6, tok, ref_tokens=refs["p0"])
    run_mac("p0_f16_th8", p0_ids, 4096, "f16", 8, tok, ref_tokens=refs["p0"])
    run_mac("long_f32_th6", long_ids, 4096, "f32", 6, tok, ref_tokens=refs["long"])
    run_mac("4k_f16_th6", prompt_4k, 4096, "f16", 6, tok, timeout_s=600)
    run_mac("8k_f16_th6", prompt_8k, 8192, "f16", 6, tok, timeout_s=900)
    print("\nALL M2 PRO 7B BENCHMARKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

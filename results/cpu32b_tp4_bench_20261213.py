#!/usr/bin/env python3
"""First 32B TP-4 bring-up benchmark & exact token-ID parity verification on 4x Pi 5
using distributed/tp/tp_engine_longctx_20261213.cpp (FP16 KV, NEON GQA, slots=1)."""

import json
import subprocess
import time
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import (
    EOS_TOKEN,
    PROMPTS,
    SSH,
    TOKENIZER_PATH,
    cpu_pct,
    read_cpu_and_health,
)

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-longctx",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-engine-longctx",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-longctx",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-longctx",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213"),
]

REF_JSON = "/home/stevef/dev/littlebit.axcl/results/cpu32b_omen_reference_20261213.json"


def run_32b(name: str, key: str, prompt_ids: list[int], ref_tokens: list[int],
            max_pos: int, kv_dtype: str, base_port: int, tok: Tokenizer):
    print(
        f"\n==================== 32B TP-4: {name} (key={key} max_pos={max_pos} "
        f"kv={kv_dtype} plen={len(prompt_ids)}) ====================",
        flush=True,
    )
    names = [n[0] for n in NODES]
    peers = ",".join(n[2] for n in NODES)
    pre = {n: read_cpu_and_health(n) for n in names}

    req_path = f"/tmp/tp4_32b_req_{name}.txt"
    row = f"0 0 32 {EOS_TOKEN} " + " ".join(map(str, prompt_ids)) + "\n"
    subprocess.run(SSH + [NODES[0][1], f"cat > {req_path}"], input=row, text=True, check=True, timeout=15)

    t0 = time.monotonic()
    procs = []
    for r, (host, target, _ip, bpath, sdir) in enumerate(NODES):
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config qwen2_5_coder_32b "
            f"--max-pos {max_pos} --max-slots 1 --prefill-chunk 16 "
            f"--kv-dtype {kv_dtype} --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    r0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            r0_out = out.strip()
            print(r0_out, flush=True)
        else:
            for ln in out.splitlines():
                if ln.startswith("RANK_MEM "):
                    print(ln, flush=True)

    wall_s = time.monotonic() - t0
    post = {n: read_cpu_and_health(n) for n in names}
    for n in names:
        st = post[n]
        dswap = st["swap_kib"] - pre[n]["swap_kib"]
        print(
            f"POST_HEALTH {n} cpu_pct={cpu_pct(pre[n], st):.1f}% temp_c={st['temp_c']} "
            f"throttle={st['throttle']} avail_mib={st['avail_kib']//1024} "
            f"swap_kib={st['swap_kib']} (delta={dswap:+d})",
            flush=True,
        )

    got = []
    for ln in r0_out.splitlines():
        if ln.startswith("LONGCTX_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            got = [int(t) for t in d["tokens"].split(",") if t]
    print(f"DECODED ({wall_s:.1f}s wall): {tok.decode(got)!r}", flush=True)
    matched = sum(1 for a, b in zip(got, ref_tokens) if a == b)
    status = f"EXACT_{len(ref_tokens)}/{len(ref_tokens)}" if got == ref_tokens else f"DIFF({matched}/{len(ref_tokens)})"
    print(f"PARITY {name} ({key}): {status}", flush=True)
    if got != ref_tokens:
        print(f"  exp={ref_tokens[:16]}\n  got={got[:16]}", flush=True)


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    with open(REF_JSON) as f:
        refs = json.load(f)["prompts"]

    run_32b("32b_p0_512_f16", "p0", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 512, "f16", 20500, tok)
    run_32b("32b_short_512_f16", "short", refs["short"]["prompt_ids"], refs["short"]["token_ids"], 512, "f16", 20540, tok)
    run_32b("32b_long_512_f16", "long", refs["long"]["prompt_ids"], refs["long"]["token_ids"], 512, "f16", 20580, tok)
    run_32b("32b_p0_4096_f16", "p0", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 4096, "f16", 20620, tok)
    print("\nALL 32B TP-4 BRING-UP BENCHMARKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

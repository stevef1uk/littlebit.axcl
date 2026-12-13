#!/usr/bin/env python3
"""Controlled 4K and 8K context-window benchmark for 7B TP-4 and 14B TP-4
using distributed/tp/tp_engine_longctx_20261213.cpp (NEON+OpenMP GQA + FP16 KV)."""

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
from cpu7b_pipeline_overlap_bench_20261213 import load_saved_references

BIN_PATHS = {
    "rpi5d":  "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-longctx",
    "rpi58":  "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-engine-longctx",
    "rpi4-4": "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-longctx",
    "rpi5b":  "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-longctx",
}

NODES_BASE = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2"),
]

SHARD_DIRS = {
    "qwen2_5_coder_7b": [
        "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213",
    ],
    "qwen2_5_coder_14b": [
        "/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213",
    ],
}


def build_long_coding_prompt(tok: Tokenizer, target_tokens: int) -> list[int]:
    """Build a realistic multi-module Python codebase prompt of ~target_tokens
    with a planted needle near the start and a recall question at the end."""
    header = (
        "# Core Cluster Configuration & Utilities\n"
        "CLUSTER_ACCESS_CODE = \"ORION-4829-DELTA\"\n"
        "MAX_RING_HOPS = 4\n\n"
        "def compute_ring_checksum(seed: int) -> int:\n"
        "    \"\"\"Return deterministic ring checksum for cluster handshake.\"\"\"\n"
        "    return (seed * 31 + 7) % 997\n\n"
    )
    footer = (
        "\n# Question: Based on the Core Cluster Configuration defined at the very top of this file,\n"
        "# what is the exact value of CLUSTER_ACCESS_CODE and what does compute_ring_checksum(10) return?\n"
        "# Answer concisely:\n"
        "CLUSTER_ACCESS_CODE ="
    )

    h_ids = tok.encode(header).ids
    f_ids = tok.encode(footer).ids
    budget = target_tokens - len(h_ids) - len(f_ids)

    filler_ids = []
    mod_idx = 0
    while len(filler_ids) < budget:
        block = (
            f"class WorkerModule{mod_idx}:\n"
            f"    def __init__(self, node_id: int, capacity: int = {64 + (mod_idx % 8) * 16}):\n"
            f"        self.node_id = node_id\n"
            f"        self.capacity = capacity\n"
            f"        self.metrics = {{'processed': 0, 'dropped': 0, 'latency_ms': 0.0}}\n"
            f"    def step(self, batch: list[int]) -> int:\n"
            f"        total = sum((x ^ {mod_idx + 17}) & 0xFF for x in batch)\n"
            f"        self.metrics['processed'] += len(batch)\n"
            f"        return total % max(1, self.capacity)\n\n"
        )
        filler_ids.extend(tok.encode(block).ids)
        mod_idx += 1

    return h_ids + filler_ids[:budget] + f_ids


def run_scenario(
    name: str,
    model_cfg: str,
    prompt_ids: list[int],
    max_pos: int,
    kv_dtype: str,
    max_slots: int,
    base_port: int,
    tok: Tokenizer,
    max_tokens: int = 32,
    prefill_chunk: int = 16,
    ref_tokens: list[int] | None = None,
    timeout_s: int = 1800,
):
    print(
        f"\n==================== {name} ({model_cfg} max_pos={max_pos} kv={kv_dtype} "
        f"slots={max_slots} plen={len(prompt_ids)}) ====================",
        flush=True,
    )
    names = [n[0] for n in NODES_BASE]
    peers = ",".join(n[2] for n in NODES_BASE)
    shards = SHARD_DIRS[model_cfg]
    pre = {n: read_cpu_and_health(n) for n in names}

    req_path = f"/tmp/longctx_req_{name}.txt"
    row = f"0 0 {max_tokens} {EOS_TOKEN} " + " ".join(map(str, prompt_ids)) + "\n"
    subprocess.run(
        SSH + [NODES_BASE[0][1], f"cat > {req_path}"],
        input=row,
        text=True,
        check=True,
        timeout=20,
    )

    t0 = time.monotonic()
    procs = []
    for r, (host, target, _ip) in enumerate(NODES_BASE):
        cmd = (
            f"OMP_NUM_THREADS=4 {BIN_PATHS[host]} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {shards[r]} --model-config {model_cfg} "
            f"--max-pos {max_pos} --max-slots {max_slots} --prefill-chunk {prefill_chunk} "
            f"--kv-dtype {kv_dtype} --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((
            host,
            subprocess.Popen(
                SSH + [target, cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ),
        ))

    rank0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=timeout_s)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            rank0_out = out.strip()
            print(rank0_out, flush=True)
        else:
            for ln in out.splitlines():
                if ln.startswith("RANK_MEM "):
                    print(ln, flush=True)

    wall_s = time.monotonic() - t0
    post = {n: read_cpu_and_health(n) for n in names}
    for n in names:
        st = post[n]
        print(
            f"POST_HEALTH {n} cpu_pct={cpu_pct(pre[n], st):.1f}% temp_c={st['temp_c']} "
            f"throttle={st['throttle']} avail_mib={st['avail_kib']//1024} swap_kib={st['swap_kib']}",
            flush=True,
        )

    got_tokens = []
    for ln in rank0_out.splitlines():
        if ln.startswith("LONGCTX_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            got_tokens = [int(t) for t in d["tokens"].split(",") if t]
    decoded = tok.decode(got_tokens)
    print(f"DECODED ({wall_s:.1f}s wall): {decoded!r}", flush=True)
    if ref_tokens is not None:
        matched = sum(1 for a, b in zip(got_tokens, ref_tokens) if a == b)
        status = f"EXACT_{len(ref_tokens)}/{len(ref_tokens)}" if got_tokens == ref_tokens else f"DIFF({matched}/{len(ref_tokens)})"
        print(f"PARITY {name}: {status}", flush=True)
        if got_tokens != ref_tokens:
            print(f"  exp={ref_tokens[:16]}\n  got={got_tokens[:16]}", flush=True)


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    refs_7b = load_saved_references()
    with open("/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json") as f:
        refs_14b = json.load(f)["prompts"]

    p0_ids = tok.encode(PROMPTS["p0"]).ids
    prompt_4k = build_long_coding_prompt(tok, 3840)
    prompt_8k = build_long_coding_prompt(tok, 7680)
    print(f"Prepared prompts: p0={len(p0_ids)} tok, 4K={len(prompt_4k)} tok, 8K={len(prompt_8k)} tok", flush=True)

    # 1. Parity checks (f32 vs f16 KV at max_pos=4096) on 7B and 14B
    run_scenario("7b_p0_f32_4k", "qwen2_5_coder_7b", p0_ids, 4096, "f32", 1, 19900, tok, ref_tokens=refs_7b["p0"])
    run_scenario("7b_p0_f16_4k", "qwen2_5_coder_7b", p0_ids, 4096, "f16", 1, 19920, tok, ref_tokens=refs_7b["p0"])
    run_scenario("14b_p0_f32_4k", "qwen2_5_coder_14b", p0_ids, 4096, "f32", 1, 19940, tok, ref_tokens=refs_14b["p0"]["token_ids"])
    run_scenario("14b_p0_f16_4k", "qwen2_5_coder_14b", p0_ids, 4096, "f16", 1, 19960, tok, ref_tokens=refs_14b["p0"]["token_ids"])

    # 2. Multi-slot memory feasibility check on 14B (slots=4 at 4K and 8K)
    run_scenario("14b_mem_4k_s4", "qwen2_5_coder_14b", p0_ids, 4096, "f16", 4, 19980, tok, max_tokens=8)
    run_scenario("14b_mem_8k_s4", "qwen2_5_coder_14b", p0_ids, 8192, "f16", 4, 20000, tok, max_tokens=8)

    # 3. Real 4K and 8K end-to-end prefill + decode + needle recall on 7B TP-4
    run_scenario("7b_4k_f16", "qwen2_5_coder_7b", prompt_4k, 4096, "f16", 1, 20020, tok, max_tokens=32, timeout_s=1200)
    run_scenario("7b_8k_f16", "qwen2_5_coder_7b", prompt_8k, 8192, "f16", 1, 20040, tok, max_tokens=32, timeout_s=1800)

    # 4. Real 4K and 8K end-to-end prefill + decode + needle recall on 14B TP-4
    run_scenario("14b_4k_f16", "qwen2_5_coder_14b", prompt_4k, 4096, "f16", 1, 20060, tok, max_tokens=32, timeout_s=1800)
    run_scenario("14b_8k_f16", "qwen2_5_coder_14b", prompt_8k, 8192, "f16", 1, 20080, tok, max_tokens=32, timeout_s=2400)

    print("\nALL 4K AND 8K LONG-CONTEXT BENCHMARKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

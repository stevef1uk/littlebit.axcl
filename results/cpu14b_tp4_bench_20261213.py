#!/usr/bin/env python3
"""Full-model 4-way Tensor Parallelism (TP=4) end-to-end 14B benchmark &
exact token-ID parity verification against the OMEN single-node 14B reference.

Scenarios (all 48 layers + vocab-parallel LM head across 4 Pi 5s over 2.5 GbE):
  1) 1req_short   (21-tok prompt, 32 gen toks, slots=1)
  2) 1req_p0      (34-tok coding prompt, 32 gen toks, slots=1)
  3) 1req_long    (177-tok coding prompt, 32 gen toks, slots=1)
  4) 2req_cb_b2   (2 simultaneous prompts, continuous batching slots=2)
  5) 4req_cb_b4   (4 simultaneous prompts, continuous batching slots=4)
"""

import json
from pathlib import Path
import subprocess

from cpu7b_multiseq_bench_20261213 import (
    EOS_TOKEN,
    SSH,
    cpu_pct,
    parse_scheduler_output,
    read_cpu_and_health,
)

REF_JSON = Path("/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json")

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-engine",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213"),
]


def run_tp4(name, request_rows, ref_keys, refs, base_port, max_slots, chunk=16):
    print(f"\n==================== 14B TP-4 SCENARIO: {name} ====================", flush=True)
    names = [n[0] for n in NODES]
    peers = ",".join(n[2] for n in NODES)
    pre = {n: read_cpu_and_health(n) for n in names}

    # Upload request file to rank 0 (rpi5d).
    req_path = f"/tmp/tp4_14b_req_{name}.txt"
    subprocess.run(
        SSH + [NODES[0][1], f"cat > {req_path}"],
        input="\n".join(request_rows) + "\n", text=True, check=True, timeout=15,
    )

    procs = []
    for r, (host, target, ip, bpath, sdir) in enumerate(NODES):
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config qwen2_5_coder_14b "
            f"--max-pos 512 --max-slots {max_slots} --prefill-chunk {chunk} "
            f"--max-batch-tokens {max(chunk, max_slots)} --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    rank0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=240)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            rank0_out = out.strip()
            print(rank0_out, flush=True)
        else:
            for ln in out.splitlines():
                if ln.startswith("RANK_MEM "):
                    print(ln, flush=True)

    post = {n: read_cpu_and_health(n) for n in names}
    for n in names:
        st = post[n]
        print(
            f"POST_HEALTH {n} cpu_pct={cpu_pct(pre[n], st):.1f}% temp_c={st['temp_c']} "
            f"throttle={st['throttle']} avail_mib={st['avail_kib']//1024} swap_kib={st['swap_kib']}",
            flush=True,
        )

    # Parse REQ lines and verify token-ID parity against OMEN single-node 14B reference.
    reqs = {}
    for ln in rank0_out.splitlines():
        if ln.startswith("REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            reqs[int(d["id"])] = [int(t) for t in d["tokens"].split(",") if t]
    for rid, key in enumerate(ref_keys):
        got = reqs[rid]
        exp = refs[key]["token_ids"]
        matched = sum(1 for a, b in zip(got, exp) if a == b)
        status = "EXACT_32/32" if got == exp else f"DIFF({matched}/{len(exp)})"
        print(f"PARITY {name}[{rid}] ({key}): {status}", flush=True)
        if got != exp:
            print(f"  exp={exp[:12]}\n  got={got[:12]}", flush=True)


def main():
    refs = json.loads(REF_JSON.read_text())["prompts"]

    def row(rid, key):
        return f"{rid} 0 32 {EOS_TOKEN} " + " ".join(map(str, refs[key]["prompt_ids"]))

    run_tp4("1req_short", [row(0, "short")], ["short"], refs, 19700, max_slots=1)
    run_tp4("1req_p0", [row(0, "p0")], ["p0"], refs, 19740, max_slots=1)
    run_tp4("1req_long", [row(0, "long")], ["long"], refs, 19780, max_slots=1)
    run_tp4("2req_cb_b2", [row(0, "p0"), row(1, "p1")], ["p0", "p1"], refs, 19820, max_slots=2)
    run_tp4("4req_cb_b4", [row(0, "p0"), row(1, "p1"), row(2, "p2"), row(3, "p3")], ["p0", "p1", "p2", "p3"], refs, 19860, max_slots=4)
    print("\nALL 14B TP-4 END-TO-END BENCHMARKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

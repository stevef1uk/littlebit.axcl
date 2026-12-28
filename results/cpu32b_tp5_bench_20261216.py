#!/usr/bin/env python3
"""Controlled 32B uneven TP-5 benchmark & token-ID parity check against saved
OMEN 32B reference in results/cpu32b_omen_reference_20261213.json.

Scenarios (512 context, chunk=16, greedy, 32 gen tokens/req):
  - 1req_p0     (slots=1)
  - 1req_short  (slots=1)
  - 1req_long   (slots=1)
  - 2req_cb_b2  (slots=2, p0 + p1)
  - 4req_cb_b4  (slots=4, p0..p3)
"""

import json
import subprocess

from cpu7b_multiseq_bench_20261213 import EOS_TOKEN, cpu_pct
from cpu7b_tp5_bench_20261216 import SSH_DIRECT, SSH_JUMP, read_health

REF32_PATH = "/home/stevef/dev/littlebit.axcl/results/cpu32b_omen_reference_20261213.json"
REF14_PATH = "/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json"

NODES = [
    ("rpi5d", SSH_JUMP, "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r0_20261216"),
    ("rpi58", SSH_JUMP, "pi@192.168.10.3", "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-engine-tp5",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r1_20261216"),
    ("rpi4-4", SSH_JUMP, "pi@192.168.10.4", "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r2_20261216"),
    ("rpi5b", SSH_JUMP, "pi@192.168.10.2", "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r3_20261216"),
    ("rpi8c", SSH_DIRECT, "stevef@192.168.1.60", "192.168.10.7",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r4_20261216"),
]


def run_tp5(name, request_rows, ref_keys, ref32_prompts, base_port, max_slots, chunk=16):
    print(f"\n==================== 32B TP-5 SCENARIO: {name} ====================", flush=True)
    peers = ",".join(n[3] for n in NODES)
    pre = {n[0]: read_health(n[1], n[2]) for n in NODES}

    req_path = f"/tmp/tp5_32b_req_{name}.txt"
    subprocess.run(
        NODES[0][1] + [NODES[0][2], f"cat > {req_path}"],
        input="\n".join(request_rows) + "\n", text=True, check=True, timeout=15,
    )

    procs = []
    for r, (host, ssh_cmd, target, ip, bpath, sdir) in enumerate(NODES):
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 5 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config qwen2_5_coder_32b "
            f"--max-pos 512 --max-slots {max_slots} --prefill-chunk {chunk} "
            f"--max-batch-tokens {max(chunk, max_slots)} --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((
            host,
            subprocess.Popen(ssh_cmd + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True),
        ))

    rank0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=420)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            rank0_out = out.strip()
            print(rank0_out, flush=True)
        else:
            for ln in out.splitlines():
                if ln.startswith("RANK_MEM "):
                    print(ln, flush=True)

    post = {n[0]: read_health(n[1], n[2]) for n in NODES}
    for n in NODES:
        h = n[0]
        st = post[h]
        print(
            f"POST_HEALTH {h} cpu_pct={cpu_pct(pre[h], st):.1f}% temp_c={st['temp_c']} "
            f"throttle={st['throttle']} avail_mib={st['avail_kib']//1024} swap_kib={st['swap_kib']}",
            flush=True,
        )

    reqs = {}
    for ln in rank0_out.splitlines():
        if ln.startswith("REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            reqs[int(d["id"])] = [int(t) for t in d["tokens"].split(",") if t]
    for rid, key in enumerate(ref_keys):
        if key not in ref32_prompts:
            continue
        got = reqs[rid]
        exp = ref32_prompts[key]["token_ids"]
        matched = sum(1 for a, b in zip(got, exp) if a == b)
        status = "EXACT_32/32" if got == exp else f"DIFF({matched}/{len(exp)})"
        print(f"PARITY {name}[{rid}] ({key}): {status}", flush=True)
        if got != exp:
            print(f"  exp={exp[:12]}\n  got={got[:12]}", flush=True)


def main():
    ref32 = json.load(open(REF32_PATH))["prompts"]
    ref14 = json.load(open(REF14_PATH))["prompts"]

    def row(rid, key):
        pids = ref32[key]["prompt_ids"] if key in ref32 else ref14[key]["prompt_ids"]
        return f"{rid} 0 32 {EOS_TOKEN} " + " ".join(map(str, pids))

    run_tp5("1req_p0", [row(0, "p0")], ["p0"], ref32, 20300, max_slots=1)
    run_tp5("1req_short", [row(0, "short")], ["short"], ref32, 20340, max_slots=1)
    run_tp5("1req_long", [row(0, "long")], ["long"], ref32, 20380, max_slots=1)
    run_tp5("2req_cb_b2", [row(0, "p0"), row(1, "p1")], ["p0", "p1"], ref32, 20420, max_slots=2)
    run_tp5("4req_cb_b4", [row(0, "p0"), row(1, "p1"), row(2, "p2"), row(3, "p3")], ["p0", "p1", "p2", "p3"], ref32, 20460, max_slots=4)
    print("\nALL 32B TP-5 BENCHMARKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

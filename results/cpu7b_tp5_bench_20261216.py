#!/usr/bin/env python3
"""Controlled 7B uneven TP-5 benchmark & exact token-ID parity check
against saved 7B slots=1 references in cpu7b_multiseq_bench_srpf_20261213.txt.

Matches the 4 scenarios of results/cpu7b_tp4_regression_20261213.py:
  - 1req_p0     (slots=1, chunk=16)
  - 1req_long   (slots=1, chunk=16)
  - 2req_cb_b2  (slots=2, chunk=16)
  - 4req_cb_b4  (slots=4, chunk=16)
"""

import subprocess
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import (
    EOS_TOKEN,
    PROMPTS,
    TOKENIZER_PATH,
    cpu_pct,
)
from cpu7b_pipeline_overlap_bench_20261213 import load_saved_references

JUMP_HOST = "stevef@192.168.1.60"
SSH_DIRECT = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
SSH_JUMP = ["ssh", "-J", JUMP_HOST, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]

# (host, ssh_cmd, target, cluster_ip, bin_path, shard_dir)
NODES = [
    ("rpi5d", SSH_JUMP, "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r0_20261216"),
    ("rpi58", SSH_JUMP, "pi@192.168.10.3", "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-engine-tp5",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r1_20261216"),
    ("rpi4-4", SSH_JUMP, "pi@192.168.10.4", "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r2_20261216"),
    ("rpi5b", SSH_JUMP, "pi@192.168.10.2", "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r3_20261216"),
    ("rpi8c", SSH_DIRECT, "stevef@192.168.1.60", "192.168.10.7",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-engine-tp5",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp5_20261216/rank_4"),
]


def read_health(ssh_cmd, target):
    cmd = (
        "head -n 1 /proc/stat; "
        "vcgencmd measure_temp 2>/dev/null || echo temp=0.0\\'C; "
        "vcgencmd get_throttled 2>/dev/null || echo throttled=0x0; "
        "awk '/MemAvailable:/{a=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} "
        "END{print a, st-sf}' /proc/meminfo"
    )
    out = subprocess.check_output(ssh_cmd + [target, cmd], text=True, timeout=15).strip().splitlines()
    parts = [int(x) for x in out[0].split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    total = sum(parts)
    temp_c = float(out[1].split("=")[1].split("'")[0])
    throttle = out[2].split("=")[1].strip()
    avail_kib, swap_kib = [int(x) for x in out[3].split()]
    return {
        "cpu_idle": idle,
        "cpu_total": total,
        "temp_c": temp_c,
        "throttle": throttle,
        "avail_kib": avail_kib,
        "swap_kib": swap_kib,
    }


def run_tp5(name, request_rows, ref_keys, refs, base_port, max_slots, chunk=16):
    print(f"\n==================== 7B TP-5 SCENARIO: {name} ====================", flush=True)
    peers = ",".join(n[3] for n in NODES)
    pre = {n[0]: read_health(n[1], n[2]) for n in NODES}

    req_path = f"/tmp/tp5_7b_req_{name}.txt"
    subprocess.run(
        NODES[0][1] + [NODES[0][2], f"cat > {req_path}"],
        input="\n".join(request_rows) + "\n", text=True, check=True, timeout=15,
    )

    procs = []
    for r, (host, ssh_cmd, target, ip, bpath, sdir) in enumerate(NODES):
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 5 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config qwen2_5_coder_7b "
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
        out, err = p.communicate(timeout=180)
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
        got = reqs[rid]
        exp = refs[key]
        matched = sum(1 for a, b in zip(got, exp) if a == b)
        status = "EXACT_32/32" if got == exp else f"DIFF({matched}/{len(exp)})"
        print(f"PARITY {name}[{rid}] ({key}): {status}", flush=True)
        if got != exp:
            print(f"  exp={exp[:12]}\n  got={got[:12]}", flush=True)


def main():
    refs = load_saved_references()
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    enc = {k: tok.encode(v).ids for k, v in PROMPTS.items()}

    def row(rid, key):
        return f"{rid} 0 32 {EOS_TOKEN} " + " ".join(map(str, enc[key]))

    run_tp5("1req_p0", [row(0, "p0")], ["p0"], refs, 19900, max_slots=1)
    run_tp5("1req_long", [row(0, "long")], ["long"], refs, 19940, max_slots=1)
    run_tp5("2req_cb_b2", [row(0, "p0"), row(1, "p1")], ["p0", "p1"], refs, 19980, max_slots=2)
    run_tp5("4req_cb_b4", [row(0, "p0"), row(1, "p1"), row(2, "p2"), row(3, "p3")], ["p0", "p1", "p2", "p3"], refs, 20020, max_slots=4)
    print("\nALL 7B TP-5 BENCHMARKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

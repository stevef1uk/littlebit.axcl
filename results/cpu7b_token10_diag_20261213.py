#!/usr/bin/env python3
"""Diagnostic for 7B TP-4 long-prompt token-10 divergence:
Records global top-5 logits and top-1/top-2 margin at steps 9, 10, 11 under
butterfly vs sequential rank reduction, repeatability across runs, and
post-divergence token/text comparison against saved 7B reference."""

import subprocess
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import EOS_TOKEN, PROMPTS, SSH, TOKENIZER_PATH
from cpu7b_pipeline_overlap_bench_20261213 import load_saved_references

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/diag-7b-token10",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/diag-7b-token10",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/diag-7b-token10",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/diag-7b-token10",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213"),
]


def run_diag(label: str, reduce_order: str, base_port: int, prompt_ids: list[int], tok: Tokenizer):
    print(f"\n=== {label} (reduce={reduce_order}) ===", flush=True)
    peers = ",".join(n[2] for n in NODES)
    req_path = f"/tmp/diag7b_{label}.txt"
    row = f"0 0 32 {EOS_TOKEN} " + " ".join(map(str, prompt_ids)) + "\n"
    subprocess.run(SSH + [NODES[0][1], f"cat > {req_path}"], input=row, text=True, check=True, timeout=15)

    procs = []
    for r, (host, target, _ip, bpath, sdir) in enumerate(NODES):
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config qwen2_5_coder_7b "
            f"--max-pos 512 --max-slots 1 --prefill-chunk 16 --kv-dtype f32 "
            f"--reduce-order {reduce_order} --inspect-step 10 --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    r0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=180)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            r0_out = out.strip()

    got = []
    for ln in r0_out.splitlines():
        if ln.startswith("TOP5 "):
            parts = ln.split()
            annotated = []
            for p in parts:
                if p.startswith(("t1=", "t2=", "t3=", "t4=", "t5=")):
                    k, v = p.split("=", 1)
                    tid_s, val_s = v.split(":", 1)
                    tid = int(tid_s)
                    annotated.append(f"{k}={tid}({tok.decode([tid])!r}):{val_s}")
                else:
                    annotated.append(p)
            print(" ".join(annotated), flush=True)
        elif ln.startswith("LONGCTX_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            got = [int(t) for t in d["tokens"].split(",") if t]
    print(f"TOKENS: {got}", flush=True)
    print(f"DECODED: {tok.decode(got)!r}", flush=True)
    return got


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    refs = load_saved_references()
    ref_long = refs["long"]
    prompt_ids = tok.encode(PROMPTS["long"]).ids
    print(f"7B long prompt_len={len(prompt_ids)}", flush=True)
    print(f"SAVED_REF_TOKENS:  {ref_long}", flush=True)
    print(f"SAVED_REF_DECODED: {tok.decode(ref_long)!r}", flush=True)

    b1 = run_diag("butterfly_run1", "butterfly", 20200, prompt_ids, tok)
    b2 = run_diag("butterfly_run2", "butterfly", 20240, prompt_ids, tok)
    s1 = run_diag("sequential_run1", "sequential", 20280, prompt_ids, tok)

    print("\n=== SUMMARY ===", flush=True)
    print(f"butterfly_run1 == butterfly_run2 (repeatability): {b1 == b2}", flush=True)
    print(f"butterfly_run1 == saved_ref: {b1 == ref_long} (prefix match={next((i for i,(a,b) in enumerate(zip(b1, ref_long)) if a!=b), len(ref_long))}/32)", flush=True)
    print(f"sequential_run1 == saved_ref: {s1 == ref_long} (prefix match={next((i for i,(a,b) in enumerate(zip(s1, ref_long)) if a!=b), len(ref_long))}/32)", flush=True)
    print(f"butterfly_run1 == sequential_run1: {b1 == s1} (prefix match={next((i for i,(a,b) in enumerate(zip(b1, s1)) if a!=b), len(b1))}/32)", flush=True)


if __name__ == "__main__":
    main()

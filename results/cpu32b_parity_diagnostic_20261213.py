#!/usr/bin/env python3
"""Phase 2: Numerical parity diagnostic for all three non-exact 32B TP-4 cases:
  1. p0 (max_pos=512, first_diff=15)
  2. p0 (max_pos=4096, first_diff=15)
  3. long (max_pos=512, first_diff=23)

Records top-5 logits and top-1/top-2 margin at the first divergence step,
repeated-run determinism, butterfly vs sequential FP32 collective reduction,
f16 vs f32 KV-cache isolation, and decode tok/s cost of sequential reduction.
Does not modify any production defaults."""

import json
import subprocess
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import EOS_TOKEN, SSH, TOKENIZER_PATH

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/diag-7b-token10",
     "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/diag-7b-token10",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/diag-7b-token10",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/diag-7b-token10",
     "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213"),
]

REF_JSON = "/home/stevef/dev/littlebit.axcl/results/cpu32b_omen_reference_20261213.json"


def run_case(label: str, prompt_ids: list[int], ref_tokens: list[int],
             max_pos: int, kv_dtype: str, reduce_order: str, inspect_step: int,
             base_port: int, tok: Tokenizer):
    print(
        f"\n=== {label} (max_pos={max_pos} kv={kv_dtype} reduce={reduce_order} inspect={inspect_step}) ===",
        flush=True,
    )
    peers = ",".join(n[2] for n in NODES)
    req_path = f"/tmp/diag32b_{label}.txt"
    row = f"0 0 32 {EOS_TOKEN} " + " ".join(map(str, prompt_ids)) + "\n"
    subprocess.run(SSH + [NODES[0][1], f"cat > {req_path}"], input=row, text=True, check=True, timeout=15)

    procs = []
    for r, (host, target, _ip, bpath, sdir) in enumerate(NODES):
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config qwen2_5_coder_32b "
            f"--max-pos {max_pos} --max-slots 1 --prefill-chunk 16 --kv-dtype {kv_dtype} "
            f"--reduce-order {reduce_order} --inspect-step {inspect_step} --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    r0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            r0_out = out.strip()

    got = []
    decode_tps = 0.0
    tpot_med = 0.0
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
            decode_tps = float(d["decode_tok_s"])
            tpot_med = float(d["tpot_med_ms"])
    matched = sum(1 for a, b in zip(got, ref_tokens) if a == b)
    first_diff = next((i for i, (a, b) in enumerate(zip(got, ref_tokens)) if a != b), -1)
    status = "EXACT_32/32" if got == ref_tokens else f"DIFF({matched}/32, first_diff={first_diff})"
    print(f"SPEED: decode_tok_s={decode_tps:.3f} tpot_med_ms={tpot_med:.1f}", flush=True)
    print(f"PARITY: {status}", flush=True)
    print(f"DECODED: {tok.decode(got)!r}", flush=True)
    return {"tokens": got, "decode_tps": decode_tps, "tpot_med": tpot_med, "status": status}


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    with open(REF_JSON) as f:
        refs = json.load(f)["prompts"]

    print("=== CASE 1: p0 (max_pos=512, first_diff=15) ===", flush=True)
    print(f"REF_p0 DECODED: {refs['p0']['decoded_text']!r}", flush=True)
    p0_b1 = run_case("p0_512_bf1", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 512, "f16", "butterfly", 15, 20700, tok)
    p0_b2 = run_case("p0_512_bf2", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 512, "f16", "butterfly", 15, 20720, tok)
    p0_s16 = run_case("p0_512_seq_f16", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 512, "f16", "sequential", 15, 20740, tok)
    p0_s32 = run_case("p0_512_seq_f32", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 512, "f32", "sequential", 15, 20760, tok)
    print(f"DETERMINISM p0_512 (bf1 == bf2): {p0_b1['tokens'] == p0_b2['tokens']}", flush=True)

    print("\n=== CASE 2: p0 (max_pos=4096, first_diff=15) ===", flush=True)
    p0_4k_b = run_case("p0_4k_bf", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 4096, "f16", "butterfly", 15, 20780, tok)
    p0_4k_s = run_case("p0_4k_seq_f16", refs["p0"]["prompt_ids"], refs["p0"]["token_ids"], 4096, "f16", "sequential", 15, 20800, tok)
    print(f"CONSISTENCY p0_4k_bf == p0_512_bf1: {p0_4k_b['tokens'] == p0_b1['tokens']}", flush=True)

    print("\n=== CASE 3: long (max_pos=512, first_diff=23) ===", flush=True)
    print(f"REF_long DECODED: {refs['long']['decoded_text']!r}", flush=True)
    l_b1 = run_case("long_512_bf1", refs["long"]["prompt_ids"], refs["long"]["token_ids"], 512, "f16", "butterfly", 23, 20820, tok)
    l_b2 = run_case("long_512_bf2", refs["long"]["prompt_ids"], refs["long"]["token_ids"], 512, "f16", "butterfly", 23, 20840, tok)
    l_s16 = run_case("long_512_seq_f16", refs["long"]["prompt_ids"], refs["long"]["token_ids"], 512, "f16", "sequential", 23, 20860, tok)
    l_s32 = run_case("long_512_seq_f32", refs["long"]["prompt_ids"], refs["long"]["token_ids"], 512, "f32", "sequential", 23, 20880, tok)
    print(f"DETERMINISM long_512 (bf1 == bf2): {l_b1['tokens'] == l_b2['tokens']}", flush=True)

    print("\n=== PERFORMANCE COST SUMMARY (butterfly vs sequential FP32 reduction) ===", flush=True)
    print(f"p0_512:   butterfly={p0_b1['decode_tps']:.3f} tok/s ({p0_b1['tpot_med']:.1f} ms) vs sequential_f16={p0_s16['decode_tps']:.3f} tok/s ({p0_s16['tpot_med']:.1f} ms)", flush=True)
    print(f"p0_4096:  butterfly={p0_4k_b['decode_tps']:.3f} tok/s ({p0_4k_b['tpot_med']:.1f} ms) vs sequential_f16={p0_4k_s['decode_tps']:.3f} tok/s ({p0_4k_s['tpot_med']:.1f} ms)", flush=True)
    print(f"long_512: butterfly={l_b1['decode_tps']:.3f} tok/s ({l_b1['tpot_med']:.1f} ms) vs sequential_f16={l_s16['decode_tps']:.3f} tok/s ({l_s16['tpot_med']:.1f} ms)", flush=True)
    print("\nALL 32B PARITY DIAGNOSTICS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

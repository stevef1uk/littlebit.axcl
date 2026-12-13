#!/usr/bin/env python3
"""Run and score matched HumanEval-50 (seed=2029, max_tokens=384) against the
4-Pi TP-4 OpenAI-compatible HTTP server (14B or 7B) with 4-way concurrency.
Reuses exact dataset/prompt/extractor/scorer from benchmarks/m62/run_humaneval50_api.py."""

import argparse
import http.client
import json
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks" / "m62"))
from run_humaneval50_api import (  # noqa: E402
    MAX_TOKENS,
    SYSTEM_PROMPT,
    evaluate_solution,
    extract_solution,
    load_selected_problems,
    verify_canonical_solutions,
)

from cpu7b_multiseq_bench_20261213 import HOSTS, SSH, TOKENIZER_PATH, read_cpu_and_health  # noqa: E402

DATASET_PATH = Path("/home/stevef/dev/littlebit.axcl/evaluation/datasets/HumanEval.jsonl.gz")
SERVER_PY = "/home/stevef/dev/littlebit.axcl/server/tp14b_http_server_20261213.py"
ALL_HOSTS = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]

MODEL_SPECS = {
    "14b": {
        "model_config": "qwen2_5_coder_14b",
        "model_id": "qwen2.5-coder-14b-int4-tp4",
        "rank_specs": [
            "stevef@192.168.10.6|192.168.10.6|/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213",
            "pi@192.168.10.3|192.168.10.3|/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213",
            "pi@192.168.10.4|192.168.10.4|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213",
            "pi@192.168.10.2|192.168.10.2|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213",
        ],
    },
    "7b": {
        "model_config": "qwen2_5_coder_7b",
        "model_id": "qwen2.5-coder-7b-int4-tp4",
        "rank_specs": [
            "stevef@192.168.10.6|192.168.10.6|/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0",
            "pi@192.168.10.3|192.168.10.3|/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213",
            "pi@192.168.10.4|192.168.10.4|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213",
            "pi@192.168.10.2|192.168.10.2|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213",
        ],
    },
    "32b": {
        "model_config": "qwen2_5_coder_32b",
        "model_id": "qwen2.5-coder-32b-int4-tp4",
        "rank_specs": [
            "stevef@192.168.10.6|192.168.10.6|/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213",
            "pi@192.168.10.3|192.168.10.3|/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213",
            "pi@192.168.10.4|192.168.10.4|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213",
            "pi@192.168.10.2|192.168.10.2|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213",
        ],
    },
}


def http_json(port: int, method: str, path: str, payload=None, timeout: int = 600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload) if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw.strip() else None


def start_server(model_key: str, port: int, base_port: int, max_pos: int, max_slots: int):
    spec = MODEL_SPECS[model_key]
    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", spec["model_config"],
        "--model-id", spec["model_id"],
        "--host", "127.0.0.1", "--port", str(port),
        "--base-port", str(base_port),
        "--max-pos", str(max_pos),
        "--max-slots", str(max_slots),
        "--prefill-chunk", "16",
        "--max-batch-tokens", "16",
        "--max-queue", "16",
        "--threads", "4",
    ]
    for rs in spec["rank_specs"]:
        cmd.extend(["--rank-spec", rs])
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if srv.poll() is not None:
            _, err = srv.communicate(timeout=5)
            raise RuntimeError(f"server exited early ({srv.returncode}): {err}")
        try:
            code, body = http_json(port, "GET", "/health", timeout=5)
            if code == 200 and body and body.get("status") == "ok":
                print(f"SERVER_READY model={spec['model_id']} max_pos={max_pos} slots={max_slots}", flush=True)
                return srv
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server did not become healthy within 120s")


def stop_server(srv):
    srv.send_signal(signal.SIGTERM)
    _, serr = srv.communicate(timeout=40)
    if srv.returncode != 0:
        print(f"SERVER_STDERR:\n{serr}", file=sys.stderr, flush=True)
    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        print(
            f"POST_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} "
            f"avail_mib={st['avail_kib']//1024} swap_kib={st['swap_kib']} procs={out}",
            flush=True,
        )
        assert out == "CLEAN", f"Leftover tp-daemon on {h}: {out}"


def solve_one(port: int, model_id: str, idx: int, problem: dict):
    t0 = time.monotonic()
    payload = {
        "model": model_id,
        "stream": False,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem["prompt"]},
        ],
    }
    code, body = http_json(port, "POST", "/v1/chat/completions", payload=payload, timeout=600)
    wall_s = time.monotonic() - t0
    if code != 200 or not body:
        raise RuntimeError(f"HTTP {code} on {problem['task_id']}: {body}")
    raw_text = body["choices"][0]["message"]["content"]
    finish_reason = body["choices"][0].get("finish_reason", "")
    usage = body.get("usage", {})
    obs = body.get("x_littlebit", {})
    extracted = extract_solution(problem, raw_text)
    status, err_msg = evaluate_solution(extracted, problem["test"], problem["entry_point"])
    return {
        "idx": idx,
        "task_id": problem["task_id"],
        "entry_point": problem["entry_point"],
        "status": status,
        "error": err_msg,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "ttft_ms": obs.get("ttft_ms", 0.0),
        "complete_ms": obs.get("complete_ms", wall_s * 1000.0),
        "wall_s": round(wall_s, 2),
        "raw_text": raw_text,
        "extracted_code": extracted,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["14b", "7b", "32b"], required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-pos", type=int, default=1024)
    ap.add_argument("--port", type=int, default=18893)
    ap.add_argument("--base-port", type=int, default=20300)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    digest, selected = load_selected_problems(DATASET_PATH)
    problems = selected[: args.limit]
    print(f"DATASET_SHA256={digest} MODEL={args.model} N={len(problems)} CONC={args.concurrency} MAX_POS={args.max_pos}", flush=True)
    verify_canonical_solutions(problems)

    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        print(f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} avail_mib={st['avail_kib']//1024}", flush=True)

    model_id = MODEL_SPECS[args.model]["model_id"]
    srv = start_server(args.model, args.port, args.base_port, args.max_pos, args.concurrency)
    results = []
    t_all = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {
                ex.submit(solve_one, args.port, model_id, i, p): (i, p["task_id"])
                for i, p in enumerate(problems)
            }
            done_n = 0
            pass_n = 0
            for fut in as_completed(futs):
                rec = fut.result()
                results.append(rec)
                done_n += 1
                if rec["status"] == "pass":
                    pass_n += 1
                print(
                    f"[{done_n:02d}/{len(problems):02d}] {rec['task_id']:14s} "
                    f"status={rec['status']:15s} ptok={rec['prompt_tokens']:3d} "
                    f"ctok={rec['completion_tokens']:3d} ttft={rec['ttft_ms']/1000.0:5.1f}s "
                    f"wall={rec['wall_s']:5.1f}s finish={rec['finish_reason']} "
                    f"running_pass={pass_n}/{done_n} ({100.0*pass_n/done_n:.1f}%)"
                    + (f" err={rec['error']}" if rec["error"] else ""),
                    flush=True,
                )
    finally:
        stop_server(srv)

    total_wall = time.monotonic() - t_all
    results.sort(key=lambda r: r["idx"])
    out_p = Path(args.out_jsonl)
    with out_p.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    passed = sum(1 for r in results if r["status"] == "pass")
    total_ctok = sum(r["completion_tokens"] for r in results)
    trunc = sum(1 for r in results if r["finish_reason"] == "length")
    by_status = {}
    for r in results:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    med_ttft = statistics.median(r["ttft_ms"] for r in results) / 1000.0
    print("\n=== HUMANEVAL SUMMARY ===", flush=True)
    print(
        f"MODEL={model_id} PASS@1={passed}/{len(results)} ({100.0*passed/len(results):.1f}%) "
        f"TRUNCATED={trunc} STATUS_COUNTS={by_status}",
        flush=True,
    )
    print(
        f"TOTAL_WALL={total_wall:.1f}s TOTAL_GEN_TOKENS={total_ctok} "
        f"AGG_GEN_TOK_S={total_ctok/total_wall:.3f} MEDIAN_TTFT={med_ttft:.2f}s "
        f"OUT_JSONL={out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()

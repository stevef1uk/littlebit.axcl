#!/usr/bin/env python3
"""Run and score HumanEval-50 (seed=2029) against the live Pi 14B 4K HTTP API."""

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

EXPECTED_SHA256 = (
    "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
)
SEED = 2029
N_PROBLEMS = 50
MAX_TOKENS = 384

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the given Python function "
    "accurately. Return ONLY a single ```python ... ``` code block containing "
    "the complete function definition (including any needed imports). "
    "Do not include explanations or test code."
)


def load_selected_problems(dataset_path: Path):
    data = dataset_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == EXPECTED_SHA256, f"Dataset SHA256 mismatch: {digest}"
    problems = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    assert len(problems) == 164, f"Expected 164 HumanEval tasks, got {len(problems)}"
    problems.sort(key=lambda p: p["task_id"])
    selected = random.Random(SEED).sample(problems, N_PROBLEMS)
    return digest, selected


def extract_solution(problem: dict, raw_text: str) -> str:
    """Extract runnable Python code from fenced block or completion body."""
    entry = problem["entry_point"]
    prompt = problem["prompt"]

    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", raw_text)
    if m:
        code = m.group(1).strip("\r\n")
    else:
        # Handle truncated fence without closing backticks
        m_open = re.search(r"```(?:python|py)?\s*\n([\s\S]*)$", raw_text)
        code = m_open.group(1).strip("\r\n") if m_open else raw_text.strip("\r\n")

    if re.search(rf"(?m)^def\s+{re.escape(entry)}\s*\(", code):
        # Preserve any leading import/helper lines from prompt missing in model block
        prefix_match = re.search(rf"(?m)^def\s+{re.escape(entry)}\s*\(", prompt)
        prefix = prompt[: prefix_match.start()] if prefix_match else ""
        missing_imports = []
        for line in prefix.splitlines():
            s = line.strip()
            if (s.startswith("import ") or s.startswith("from ")) and s not in code:
                missing_imports.append(line)
        if missing_imports:
            return "\n".join(missing_imports) + "\n\n" + code
        return code

    # Model returned function body only; attach prompt header
    return prompt + code


def evaluate_solution(code: str, test_src: str, entry_point: str, timeout_s: float = 5.0):
    """Execute HumanEval unit tests in an isolated temp subprocess."""
    script = f"{code}\n\n{test_src}\n\ncheck({entry_point})\n"
    try:
        compile(script, "<solution>", "exec")
    except SyntaxError as exc:
        return "syntax_error", f"{exc.__class__.__name__}: {exc.msg} (line {exc.lineno})"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            proc = subprocess.run(
                ["/usr/bin/python3", "-I", "-c", script],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return "timeout", f"Exceeded {timeout_s:.1f}s timeout"

    if proc.returncode == 0:
        return "pass", ""

    err = (proc.stderr or proc.stdout or "").strip().splitlines()
    last_line = err[-1] if err else f"returncode={proc.returncode}"
    if "AssertionError" in "\n".join(err):
        return "assertion_error", last_line[:240]
    return "runtime_error", last_line[:240]


def verify_canonical_solutions(selected):
    passed = 0
    for p in selected:
        code = p["prompt"] + p["canonical_solution"]
        status, msg = evaluate_solution(code, p["test"], p["entry_point"])
        if status != "pass":
            raise RuntimeError(
                f"Canonical self-test failed on {p['task_id']}: {status} ({msg})"
            )
        passed += 1
    print(f"CANONICAL_SELF_TEST={passed}/{len(selected)} PASS", flush=True)


def post_completion(url: str, model: str, prompt_src: str):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Complete the following Python function:\n\n```python\n{prompt_src}```",
            },
        ],
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_completed(jsonl_path: Path):
    rows = {}
    if not jsonl_path.exists():
        return rows
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["task_id"]] = row
    return rows


def normalize_perf(resp: dict) -> dict:
    """Normalize M62 (`performance`) and M44C (`timings` + `usage`) stats."""
    if "performance" in resp:
        return resp["performance"]
    t = resp.get("timings") or {}
    u = resp.get("usage") or {}
    acc = int(t.get("accepted") or 0)
    prop = int(t.get("proposed") or 0)
    return {
        "prompt_tokens": int(u.get("prompt_tokens", 0)),
        "completion_tokens": int(u.get("completion_tokens", 0)),
        "prompt_eval_ms": float(t.get("prefill_seconds") or 0.0) * 1000.0,
        "prompt_tok_s": float(t.get("prefill_tokens_per_second") or 0.0),
        "decode_ms": float(t.get("decode_seconds") or 0.0) * 1000.0,
        "decode_tok_s": float(t.get("decode_tokens_per_second") or 0.0),
        "draft_accepted": acc,
        "draft_proposed": prop,
        "draft_accept_pct": (100.0 * acc / prop) if prop > 0 else 0.0,
        "cycles": 0,
        "wall_ms": float(t.get("total_seconds") or 0.0) * 1000.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.1.60:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen2.5-coder-14b-m6-4k")
    ap.add_argument("--dataset", default="evaluation/datasets/HumanEval.jsonl.gz")
    ap.add_argument("--out", default="benchmarks/m62/humaneval50_14b_m6_4k.jsonl")
    args = ap.parse_args()

    digest, selected = load_selected_problems(Path(args.dataset))
    print(f"HUMANEVAL50 dataset_sha256={digest} n={len(selected)} seed={SEED}", flush=True)
    verify_canonical_solutions(selected)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_completed(out_path)
    if done:
        print(f"Resuming with {len(done)}/{N_PROBLEMS} already saved in {out_path}", flush=True)

    t_suite0 = time.monotonic()
    for idx, prob in enumerate(selected, 1):
        tid = prob["task_id"]
        if tid in done:
            row = done[tid]
            print(
                f"[{idx:02d}/{N_PROBLEMS}] {tid} (cached) status={row['status']} "
                f"dec={row['performance']['decode_tok_s']:.3f} tok/s",
                flush=True,
            )
            continue

        resp = post_completion(args.url, args.model, prob["prompt"])
        choice = resp["choices"][0]
        raw_text = choice["message"]["content"] or ""
        finish_reason = choice["finish_reason"]
        perf = normalize_perf(resp)

        code = extract_solution(prob, raw_text)
        status, error_msg = evaluate_solution(code, prob["test"], prob["entry_point"])

        row = {
            "index": idx,
            "task_id": tid,
            "entry_point": prob["entry_point"],
            "status": status,
            "error": error_msg,
            "finish_reason": finish_reason,
            "raw_response": raw_text,
            "extracted_code": code,
            "performance": perf,
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        done[tid] = row

        print(
            f"[{idx:02d}/{N_PROBLEMS}] {tid:<14} status={status:<15} finish={finish_reason:<6} "
            f"p={perf['prompt_tokens']:3d}@{perf['prompt_tok_s']:5.2f}t/s "
            f"c={perf['completion_tokens']:3d}@{perf['decode_tok_s']:5.2f}t/s "
            f"acc={perf['draft_accept_pct']:5.1f}% wall={perf['wall_ms']/1000.0:5.1f}s",
            flush=True,
        )

    wall_total_s = time.monotonic() - t_suite0
    rows = [done[p["task_id"]] for p in selected]

    passed = sum(1 for r in rows if r["status"] == "pass")
    truncated = sum(1 for r in rows if r["finish_reason"] == "length")
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    tot_p_tok = sum(r["performance"]["prompt_tokens"] for r in rows)
    tot_p_ms = sum(r["performance"]["prompt_eval_ms"] for r in rows)
    tot_c_tok = sum(r["performance"]["completion_tokens"] for r in rows)
    tot_d_ms = sum(r["performance"]["decode_ms"] for r in rows)
    tot_acc = sum(r["performance"]["draft_accepted"] for r in rows)
    tot_prop = sum(r["performance"]["draft_proposed"] for r in rows)
    tot_cyc = sum(r["performance"]["cycles"] for r in rows)
    dec_rates = [r["performance"]["decode_tok_s"] for r in rows]
    pp_rates = [r["performance"]["prompt_tok_s"] for r in rows]

    print("\n=== HUMANEVAL-50 SUMMARY ===", flush=True)
    print(f"PASS_AT_1={passed}/{N_PROBLEMS} ({100.0 * passed / N_PROBLEMS:.1f}%)", flush=True)
    print(f"STATUS_COUNTS={json.dumps(counts, sort_keys=True)} truncated={truncated}", flush=True)
    print(
        f"AGG_PREFILL prompt_tokens={tot_p_tok} prefill_s={tot_p_ms/1000.0:.3f} "
        f"agg_prompt_tok_s={tot_p_tok * 1000.0 / tot_p_ms:.3f} "
        f"median_task_pp={statistics.median(pp_rates):.3f}",
        flush=True,
    )
    print(
        f"AGG_DECODE completion_tokens={tot_c_tok} decode_s={tot_d_ms/1000.0:.3f} "
        f"agg_decode_tok_s={tot_c_tok * 1000.0 / tot_d_ms:.3f} "
        f"median_task_dec={statistics.median(dec_rates):.3f} "
        f"min_dec={min(dec_rates):.3f} max_dec={max(dec_rates):.3f}",
        flush=True,
    )
    tok_per_cyc = (tot_c_tok / tot_cyc) if tot_cyc > 0 else 0.0
    accept_pct = (100.0 * tot_acc / tot_prop) if tot_prop > 0 else 0.0
    print(
        f"SPEC_STATS cycles={tot_cyc} tok_per_cyc={tok_per_cyc:.3f} "
        f"accepted={tot_acc}/{tot_prop} ({accept_pct:.3f}%)",
        flush=True,
    )
    print(f"SUITE_RUN_WALL_S={wall_total_s:.1f}", flush=True)


if __name__ == "__main__":
    main()

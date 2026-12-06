#!/usr/bin/env python3
import argparse
import pathlib
import subprocess
import sys
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/m63_7b_28l_m6_ctx8192"
BIN = ROOT / "benchmarks/m63/native_7b_m6_8k"


def build_needle_prompt(tok, target_tokens: int, needle: str) -> str:
    header = (
        "# Deployment configuration\n"
        "SERVICE_REGION = 'eu-west-1'\n"
        f"DEPLOY_KEY = '{needle}'\n"
        "RETRY_BUDGET = 4\n\n"
        "# Utility helpers\n"
    )
    tail = (
        "\nWhat is the exact value of DEPLOY_KEY defined in the configuration section above? "
        "Reply with only the value."
    )
    chunks = [header]
    idx = 0
    while True:
        chunks.append(
            f"def helper_{idx}(items: list[int]) -> int:\n"
            f"    \"\"\"Aggregate bucket {idx} metrics with bounded window.\"\"\"\n"
            f"    total = {idx * 7 + 3}\n"
            f"    for val in items:\n"
            f"        if val % {(idx % 5) + 2} == 0:\n"
            f"            total += val\n"
            f"    return total\n\n"
        )
        idx += 1
        user_msg = "".join(chunks) + tail
        rendered = tok.apply_chat_template(
            [
                {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) >= target_tokens:
            return rendered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=4500)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--needle", default="COBALT-FALCON-9472")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_DIR / "tokenizer", local_files_only=True)
    rendered = build_needle_prompt(tok, args.target_tokens, args.needle)
    ids = tok.encode(rendered, add_special_tokens=False)
    print(f"NEEDLE_PROMPT tokens={len(ids)} needle={args.needle}", flush=True)

    payload = f"{args.max_tokens} " + " ".join(str(x) for x in ids) + "\n"
    proc = subprocess.run(
        [str(BIN), "--stdin", "--npu-dir", str(MODEL_DIR)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    out_ids = []
    for line in proc.stdout.splitlines():
        if line.startswith("M63_INIT") or line.startswith("GEN_STATS"):
            print(line, flush=True)
        elif line.startswith("OUT_IDS"):
            out_ids = [int(x) for x in line.split()[1:]]
    decoded = tok.decode(out_ids, skip_special_tokens=True)
    passed = args.needle in decoded
    print(f"DECODED_REPLY={decoded!r}", flush=True)
    print(f"NEEDLE_PASS={'YES' if passed else 'NO'}", flush=True)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

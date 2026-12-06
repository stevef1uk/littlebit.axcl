#!/usr/bin/python3
import argparse
import pathlib
import subprocess
import sys
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/m63_7b_28l_m6_ctx8192"
BIN = ROOT / "benchmarks/m63/native_7b_m6_8k"
SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def format_chatml(user_msg: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_needle_prompt(tok: Tokenizer, target_tokens: int, needle: str) -> str:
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
        rendered = format_chatml("".join(chunks) + tail)
        ids = tok.encode(rendered, add_special_tokens=True).ids
        if len(ids) >= target_tokens:
            return rendered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=4500)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--needle", default="COBALT-FALCON-9472")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer/tokenizer.json"))
    rendered = build_needle_prompt(tok, args.target_tokens, args.needle)
    ids = tok.encode(rendered, add_special_tokens=True).ids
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

#!/usr/bin/env bash
# Stream a chat completion from the running 4-Pi TP-4 HTTP server.
#
# Usage:
#   ~/dev/littlebit.axcl/scripts/stream_demo.sh [7b|14b|32b] [prompt] [max_tokens] [port]
#
# Examples:
#   ~/dev/littlebit.axcl/scripts/stream_demo.sh 7b
#   ~/dev/littlebit.axcl/scripts/stream_demo.sh 14b "Explain recursion in 2 sentences." 64
#   ~/dev/littlebit.axcl/scripts/stream_demo.sh 32b "Write a Python binary search." 96

set -euo pipefail

MODEL_KEY="${1:-14b}"
PROMPT="${2:-Write a two-sentence haiku-style summary of four Raspberry Pis working together.}"
MAX_TOKENS="${3:-64}"
PORT="${4:-18891}"

case "${MODEL_KEY,,}" in
  7b)  MODEL_ID="qwen2.5-coder-7b-int4-tp4" ;;
  14b) MODEL_ID="qwen2.5-coder-14b-int4-tp4" ;;
  32b) MODEL_ID="qwen2.5-coder-32b-int4-tp4" ;;
  *)
    echo "Usage: $0 <7b|14b|32b> [prompt] [max_tokens] [port]" >&2
    exit 1
    ;;
esac

PAYLOAD="$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"stream":True,"max_tokens":int(sys.argv[3]),"messages":[{"role":"user","content":sys.argv[2]}]}))' "$MODEL_ID" "$PROMPT" "$MAX_TOKENS")"

curl -sN "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD" \
  | python3 -u -c 'import sys, json
obs = None
for l in sys.stdin:
    if not l.startswith("data: "):
        continue
    s = l[6:].strip()
    if s == "[DONE]":
        break
    obj = json.loads(s)
    if "error" in obj:
        print(f"\n[error] {obj}", file=sys.stderr)
        sys.exit(1)
    ch = (obj.get("choices") or [{}])[0]
    delta = ch.get("delta", {}).get("content", "")
    if delta:
        print(delta, end="", flush=True)
    if "x_littlebit" in obj:
        obs = obj["x_littlebit"]
print()
if obs:
    ttft = obs.get("ttft_ms", 0.0) / 1000.0
    tpot = obs.get("tpot_ms", 0.0)
    comp = obs.get("complete_ms", 0.0) / 1000.0
    tps = (1000.0 / tpot) if tpot > 0 else 0.0
    hit = obs.get("prefix_hit", "n/a")
    ct = obs.get("cached_tokens", 0)
    pt = obs.get("prompt_tokens", 0)
    print(f"\n[stats] hit={hit} cached={ct}/{pt} ttft={ttft:.2f}s tpot={tpot:.1f}ms ({tps:.2f} tok/s) total={comp:.2f}s", file=sys.stderr)
'

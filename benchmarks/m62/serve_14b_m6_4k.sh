#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="/usr/bin/python3"
  fi
fi
NPU_DIR="${NPU_DIR:-models/m62_14b_38l_m6_ctx4096}"
WORKER="benchmarks/m62/m62_worker"

for d in \
  "$NPU_DIR" \
  "models/cpu_layers_int4_38_41" \
  "models/cpu_layers_int4" \
  "models/cpu_head_int4" \
  "models/cpu_draft_05b_int4" \
  "models/qwen_coder_14b_s4_ctx1024/tokenizer"; do
  if [[ ! -d "$d" ]]; then
    echo "ERROR: missing required model directory: $ROOT/$d" >&2
    exit 1
  fi
done

if [[ ! -x "$WORKER" || "benchmarks/m62/m62_worker.cpp" -nt "$WORKER" ]]; then
  echo "Compiling $WORKER..." >&2
  g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp -I/usr/include/axcl \
    benchmarks/m62/m62_worker.cpp -L/usr/lib/axcl -laxcl_rt -o "$WORKER"
fi

echo "Starting Qwen2.5-Coder-14B-Instruct 4K m6 server on http://${HOST}:${PORT} ..." >&2
exec "$PYTHON" -u benchmarks/m62/m62_server.py \
  --host "$HOST" \
  --port "$PORT" \
  --worker "./$WORKER" \
  --npu-dir "$NPU_DIR"

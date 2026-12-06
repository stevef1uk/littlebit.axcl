#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="/usr/bin/python3"
  fi
fi
NPU_DIR="${NPU_DIR:-models/m63_7b_28l_m6_ctx8192}"
WORKER="benchmarks/m63/m63_worker"

for d in \
  "$NPU_DIR" \
  "$NPU_DIR/tokenizer" \
  "models/cpu_draft_05b_int4" \
  "models/qwen_coder_05b_s4_ctx1024"; do
  if [[ ! -d "$d" ]]; then
    echo "ERROR: missing required model directory: $ROOT/$d" >&2
    exit 1
  fi
done

if [[ ! -x "$WORKER" || "benchmarks/m63/m63_worker.cpp" -nt "$WORKER" ]]; then
  echo "Compiling $WORKER..." >&2
  g++ -O3 -std=c++17 -fopenmp -march=armv8.2-a+fp16+dotprod -I/usr/include/axcl \
    benchmarks/m63/m63_worker.cpp -L/usr/lib/axcl -laxcl_rt -o "$WORKER"
fi

echo "Starting Qwen2.5-Coder-7B-Instruct 8K m6 server on http://${HOST}:${PORT} ..." >&2
exec "$PYTHON" -u benchmarks/m63/m63_server.py \
  --host "$HOST" \
  --port "$PORT" \
  --worker "./$WORKER" \
  --npu-dir "$NPU_DIR"

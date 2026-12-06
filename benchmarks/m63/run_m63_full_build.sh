#!/usr/bin/env bash
set -euo pipefail

cd /home/stevef/dev/littlebit.axcl
RES_LOG="benchmarks/m63/full_resources.log"
BUILD_LOG="benchmarks/m63/full_build.log"
OUT_DIR="compiled/m63_7b_28l_m6_ctx8192"

: > "$RES_LOG"
: > "$BUILD_LOG"
rm -rf "$OUT_DIR"

monitor_ram() {
  local pid=$1
  while kill -0 "$pid" 2>/dev/null; do
    local line
    line=$(free -m | awk '/Mem:/ {printf "%s total=%s used=%s avail=%s swap_used=%s", strftime("%Y-%m-%dT%H:%M:%S"), $2, $3, $7, 0}')
    local swap_used
    swap_used=$(free -m | awk '/Swap:/ {print $3}')
    line="${line%0}${swap_used}"
    local avail
    avail=$(free -m | awk '/Mem:/ {print $7}')
    echo "$line" >> "$RES_LOG"
    if [ "$avail" -lt 4096 ]; then
      echo "ABORT: low available RAM ($avail MiB < 4096 MiB)" | tee -a "$BUILD_LOG" "$RES_LOG"
      docker exec littlebit-pulsar2-v7 pkill -f "llm_build.*m63_7b_28l_m6_ctx8192" || true
      kill "$pid" 2>/dev/null || true
      return 1
    fi
    sleep 15
  done
}

echo "=== M63 FULL 28L 7B 8K m6 BUILD START $(date -Iseconds) ===" | tee -a "$BUILD_LOG"

docker exec littlebit-pulsar2-v7 bash -c "unset FLOAT_MATMUL_USE_CONV_EU; /opt/pulsar2/pulsar2 llm_build --input_path /workspace/checkpoints/m31_qwen7b_rtn_int4 --output_path /workspace/compiled/m63_7b_28l_m6_ctx8192 --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --kv_cache_len 8191 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 2048 --last_kv_cache_len 4096 --last_kv_cache_len 8128 --chip AX650 --parallel 2 --check_level 0" >> "$BUILD_LOG" 2>&1 &
DOCKER_PID=$!

monitor_ram "$DOCKER_PID" &
MON_PID=$!

set +e
wait "$DOCKER_PID"
RC=$?
set -e

wait "$MON_PID" || true
echo "=== M63 FULL BUILD END $(date -Iseconds) rc=$RC ===" | tee -a "$BUILD_LOG"
ls -lh "$OUT_DIR" >> "$BUILD_LOG" 2>&1 || true
exit "$RC"

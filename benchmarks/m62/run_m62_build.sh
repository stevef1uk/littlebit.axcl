#!/usr/bin/env bash
set -euo pipefail

cd /home/stevef/dev/littlebit.axcl
RES_LOG="benchmarks/m62/resources.log"
BUILD_LOG="benchmarks/m62/build_38l_m6_ctx4096.log"
: > "$RES_LOG"

monitor_ram() {
  local target_pid="$1"
  while kill -0 "$target_pid" 2>/dev/null; do
    local line
    line=$(free -m | awk '/^Mem:/ {printf "%s total=%s used=%s free=%s avail=%s\n", strftime("%Y-%m-%dT%H:%M:%S"), $2, $3, $4, $7}')
    echo "$line" >> "$RES_LOG"
    local avail
    avail=$(echo "$line" | sed -n 's/.*avail=\([0-9]*\).*/\1/p')
    if [[ -n "$avail" && "$avail" -lt 4096 ]]; then
      echo "ABORT: OMEN available RAM ${avail} MiB < 4096 MiB" | tee -a "$RES_LOG" "$BUILD_LOG"
      kill -TERM "$target_pid" 2>/dev/null || true
      exit 99
    fi
    sleep 15
  done
}

echo "=== START M62_38l_m6_ctx4096 $(date -Iseconds) ===" | tee "$BUILD_LOG"
docker exec littlebit-pulsar2-v7 bash -c "unset FLOAT_MATMUL_USE_CONV_EU; /opt/pulsar2/pulsar2 llm_build --input_path /workspace/checkpoints/m62_qwen14b_38l_probe --output_path /workspace/compiled/m62_14b_38l_m6_ctx4096 --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --kv_cache_len 4095 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 2048 --last_kv_cache_len 3968 --chip AX650 --parallel 2 --check_level 0" >> "$BUILD_LOG" 2>&1 &
BPID=$!
monitor_ram "$BPID" &
MPID=$!
set +e
wait "$BPID"
RC=$?
set -e
kill "$MPID" 2>/dev/null || true
wait "$MPID" 2>/dev/null || true
echo "=== END M62_38l_m6_ctx4096 rc=$RC $(date -Iseconds) ===" | tee -a "$BUILD_LOG"
ls -lh compiled/m62_14b_38l_m6_ctx4096/*.axmodel >> "$BUILD_LOG" 2>&1 || true
exit "$RC"

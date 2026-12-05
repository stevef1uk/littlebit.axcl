#!/usr/bin/env bash
set -euo pipefail

cd /home/stevef/dev/littlebit.axcl
RES_LOG="benchmarks/m61/resources.log"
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
      echo "ABORT: OMEN available RAM ${avail} MiB < 4096 MiB" | tee -a "$RES_LOG"
      kill -TERM "$target_pid" 2>/dev/null || true
      exit 99
    fi
    sleep 15
  done
}

run_build() {
  local name="$1"
  local out_dir="$2"
  local log_file="$3"
  shift 3
  echo "=== START $name $(date -Iseconds) ===" | tee "$log_file"
  docker exec littlebit-pulsar2-v7 bash -c "unset FLOAT_MATMUL_USE_CONV_EU; /opt/pulsar2/pulsar2 llm_build --input_path /workspace/checkpoints/m61_qwen14b_2layer_probe --output_path $out_dir --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --chip AX650 --parallel 2 --check_level 0 $*" >> "$log_file" 2>&1 &
  local bpid=$!
  monitor_ram "$bpid" &
  local mpid=$!
  set +e
  wait "$bpid"
  local rc=$?
  set -e
  kill "$mpid" 2>/dev/null || true
  wait "$mpid" 2>/dev/null || true
  echo "=== END $name rc=$rc $(date -Iseconds) ===" | tee -a "$log_file"
  return "$rc"
}

run_build "ProbeA_2l_m4_ctx2048" "/workspace/compiled/m61_2l_m4_ctx2048" "benchmarks/m61/build_2l_m4_ctx2048.log" \
  "--kv_cache_len 2047 --prefill_len 4 --last_kv_cache_len 512 --last_kv_cache_len 1920"

run_build "ProbeB_2l_m4_ctx4096" "/workspace/compiled/m61_2l_m4_ctx4096" "benchmarks/m61/build_2l_m4_ctx4096.log" \
  "--kv_cache_len 4095 --prefill_len 4 --last_kv_cache_len 512 --last_kv_cache_len 2048 --last_kv_cache_len 3968"

if ! run_build "ProbeC_2l_m6_ctx2048" "/workspace/compiled/m61_2l_m6_ctx2048" "benchmarks/m61/build_2l_m6_ctx2048.log" \
  "--kv_cache_len 2047 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 1920"; then
  echo "ProbeC (prefill_len 6) failed; running fallback ProbeC2 (prefill_len 8)"
  run_build "ProbeC2_2l_m8_ctx2048" "/workspace/compiled/m61_2l_m8_ctx2048" "benchmarks/m61/build_2l_m8_ctx2048.log" \
    "--kv_cache_len 2047 --prefill_len 8 --last_kv_cache_len 512 --last_kv_cache_len 1920"
fi

ls -lh compiled/m61_2l_*/*.axmodel

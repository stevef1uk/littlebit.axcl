#!/usr/bin/env bash
set -euo pipefail

cd /home/stevef/dev/littlebit.axcl

SRC_DIR="compiled/m62_14b_38l_m6_ctx4096"
DST_DIR="~/dev/littlebit.axcl/models/m62_14b_38l_m6_ctx4096"
LOG="benchmarks/m62/sync_to_pi.log"
RSYNC_SSH="ssh -F /dev/null -o BatchMode=yes"
PI_HOST="stevef@192.168.1.60"

: > "$LOG"
echo "=== START SYNC_TO_PI $(date -Iseconds) ===" >> "$LOG"

sync_ready() {
  local files=()
  if [[ -d "$SRC_DIR" ]]; then
    mapfile -t files < <(find "$SRC_DIR" -maxdepth 1 -type f -name 'qwen2_p6_l*_together.axmodel' -mmin +1 | sort)
  fi
  if [[ ${#files[@]} -eq 0 ]]; then
    echo "[$(date -Iseconds)] no ready .axmodel files yet" >> "$LOG"
    return 0
  fi

  echo "[$(date -Iseconds)] syncing ${#files[@]} ready .axmodel file(s)..." >> "$LOG"
  rsync -av --partial --stats -e "$RSYNC_SSH" "${files[@]}" "${PI_HOST}:${DST_DIR}/" >> "$LOG" 2>&1

  local remote_count
  remote_count=$($RSYNC_SSH "$PI_HOST" "ls -1 ${DST_DIR}/qwen2_p6_l*_together.axmodel 2>/dev/null | wc -l" || echo "?")
  echo "[$(date -Iseconds)] Pi now has ${remote_count} / 38 layer files" >> "$LOG"
}

while pgrep -f 'benchmarks/m62/run_m62_build.sh' >/dev/null 2>&1; do
  sync_ready || echo "[$(date -Iseconds)] WARN: sync_ready returned $?" >> "$LOG"
  if pgrep -f 'benchmarks/m62/run_m62_build.sh' >/dev/null 2>&1; then
    sleep 300
  fi
done

echo "[$(date -Iseconds)] build process exited; running final sync..." >> "$LOG"
mapfile -t all_files < <(find "$SRC_DIR" -maxdepth 1 -type f -name 'qwen2_p6_l*_together.axmodel' | sort)
if [[ ${#all_files[@]} -gt 0 ]]; then
  rsync -av --partial --stats -e "$RSYNC_SSH" "${all_files[@]}" "${PI_HOST}:${DST_DIR}/" >> "$LOG" 2>&1
fi

local_summary=$(ls -1 "$SRC_DIR"/qwen2_p6_l*_together.axmodel 2>/dev/null | wc -l)
local_bytes=$(stat -c '%s' "$SRC_DIR"/qwen2_p6_l*_together.axmodel 2>/dev/null | awk '{s+=$1} END {print s+0}')
remote_info=$($RSYNC_SSH "$PI_HOST" "count=\$(ls -1 ${DST_DIR}/qwen2_p6_l*_together.axmodel 2>/dev/null | wc -l); bytes=\$(stat -c '%s' ${DST_DIR}/qwen2_p6_l*_together.axmodel 2>/dev/null | awk '{s+=\$1} END {print s+0}'); echo \"\${count} \${bytes}\"")

echo "[$(date -Iseconds)] verify local_count=${local_summary} local_bytes=${local_bytes} remote=(${remote_info})" >> "$LOG"
echo "=== SYNC_COMPLETE $(date -Iseconds) ===" >> "$LOG"

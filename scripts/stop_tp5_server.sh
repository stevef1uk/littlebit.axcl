#!/usr/bin/env bash
# Gracefully stop any running TP-5 (or TP-4) HTTP server on OMEN and verify all
# 5 Pi 5 worker ranks have exited cleanly.
#
# Usage:
#   ~/dev/littlebit.axcl/scripts/stop_tp5_server.sh

set -euo pipefail

JUMP_HOST="stevef@192.168.1.60"
SSH_DIRECT=(ssh -o BatchMode=yes -o ConnectTimeout=8)
SSH_JUMP=(ssh -J "${JUMP_HOST}" -o BatchMode=yes -o ConnectTimeout=8)

NODES=(
  "rpi5d|jump|stevef@192.168.10.6"
  "rpi58|jump|pi@192.168.10.3"
  "rpi4-4|jump|pi@192.168.10.4"
  "rpi5b|jump|pi@192.168.10.2"
  "rpi8c|direct|stevef@192.168.1.60"
)

if pgrep -f 'tp5?_prefixcache_http_server|tp14b_http_server' >/dev/null 2>&1; then
  echo "[stop_tp5_server] sending SIGTERM to local TP HTTP server..."
  pkill -TERM -f 'tp5?_prefixcache_http_server|tp14b_http_server' 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! pgrep -f 'tp5?_prefixcache_http_server|tp14b_http_server' >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
else
  echo "[stop_tp5_server] no local TP HTTP server running."
fi

for entry in "${NODES[@]}"; do
  IFS='|' read -r NAME MODE TARGET <<< "${entry}"
  if [ "${MODE}" = "jump" ]; then
    OUT="$("${SSH_JUMP[@]}" "${TARGET}" 'pkill -TERM -f "[t]p-daemon" 2>/dev/null || true; sleep 0.3; pgrep -af "[t]p-daemon" || echo CLEAN')"
  else
    OUT="$("${SSH_DIRECT[@]}" "${TARGET}" 'pkill -TERM -f "[t]p-daemon" 2>/dev/null || true; sleep 0.3; pgrep -af "[t]p-daemon" || echo CLEAN')"
  fi
  echo "[stop_tp5_server] ${NAME}: ${OUT}"
done

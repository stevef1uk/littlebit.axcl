#!/usr/bin/env bash
# Gracefully stop any running TP-4 HTTP server on OMEN and verify all 4 Pi 5
# worker ranks have exited cleanly.
#
# Usage:
#   ~/dev/littlebit.axcl/scripts/stop_tp4_server.sh

set -euo pipefail

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8)
NODES=(
  "rpi5d|stevef@192.168.10.6"
  "rpi58|pi@192.168.10.3"
  "rpi4-4|pi@192.168.10.4"
  "rpi5b|pi@192.168.10.2"
)

if pgrep -f 'tp_(prefixcache|14b)_http_server' >/dev/null 2>&1 || pgrep -f 'tp14b_http_server' >/dev/null 2>&1; then
  echo "[stop_tp4_server] sending SIGTERM to local TP-4 HTTP server..."
  pkill -TERM -f 'tp_prefixcache_http_server|tp14b_http_server' 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! pgrep -f 'tp_prefixcache_http_server|tp14b_http_server' >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
else
  echo "[stop_tp4_server] no local TP-4 HTTP server running."
fi

for entry in "${NODES[@]}"; do
  NAME="${entry%%|*}"
  TARGET="${entry##*|}"
  OUT="$(ssh "${SSH_OPTS[@]}" "${TARGET}" 'pkill -TERM -f "[t]p-daemon" 2>/dev/null || true; sleep 0.3; pgrep -af "[t]p-daemon" || echo CLEAN')"
  echo "[stop_tp4_server] ${NAME}: ${OUT}"
done

#!/usr/bin/env bash
# Start the 5-Pi uneven TP-5 OpenAI-compatible HTTP server for 7B, 14B, or 32B
# with opt-in KV prefix caching and recommended chunk=8 defaults.
# Routes 192.168.10.x ranks via JumpHost stevef@192.168.1.60 (rpi8c).
#
# Usage:
#   ~/dev/littlebit.axcl/scripts/start_tp5_server.sh <7b|14b|32b> [cache_mib] [port]

set -euo pipefail

MODEL="${1:-14b}"
PORT="${3:-18891}"
REPO="/home/stevef/dev/littlebit.axcl"
TOKENIZER="${REPO}/models/qwen2.5-coder-14b-instruct-bf16-20261213/tokenizer.json"
JUMP_HOST="stevef@192.168.1.60"

case "${MODEL,,}" in
  7b)
    CFG="qwen2_5_coder_7b"
    MID="qwen2.5-coder-7b-int4-tp5"
    CACHE_MIB="${2:-256}"
    BASE_PORT=22100
    S0="/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r0_20261216"
    S1="/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r1_20261216"
    S2="/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r2_20261216"
    S3="/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp5_r3_20261216"
    S4="/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp5_20261216/rank_4"
    ;;
  14b)
    CFG="qwen2_5_coder_14b"
    MID="qwen2.5-coder-14b-int4-tp5"
    CACHE_MIB="${2:-512}"
    BASE_PORT=22140
    S0="/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp5_r0_20261216"
    S1="/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp5_r1_20261216"
    S2="/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp5_r2_20261216"
    S3="/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp5_r3_20261216"
    S4="/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp5_r4_20261216"
    ;;
  32b)
    CFG="qwen2_5_coder_32b"
    MID="qwen2.5-coder-32b-int4-tp5"
    CACHE_MIB="${2:-256}"
    BASE_PORT=22180
    S0="/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r0_20261216"
    S1="/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r1_20261216"
    S2="/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r2_20261216"
    S3="/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r3_20261216"
    S4="/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp5_r4_20261216"
    ;;
  *)
    echo "Usage: $0 <7b|14b|32b> [cache_mib] [port]" >&2
    exit 1
    ;;
esac

echo "[start_tp5_server] starting ${MID} on http://127.0.0.1:${PORT} (prefix_cache=${CACHE_MIB} MiB, chunk=8, slots=4, world=5)"
echo "[start_tp5_server] press Ctrl-C to stop all 5 Pi ranks cleanly"

exec python3 -u "${REPO}/server/tp5_prefixcache_http_server_20261216.py" \
  --jump-host "${JUMP_HOST}" \
  --tokenizer "${TOKENIZER}" \
  --model-config "${CFG}" \
  --model-id "${MID}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --base-port "${BASE_PORT}" \
  --max-pos 1024 \
  --max-slots 4 \
  --prefill-chunk 8 \
  --max-batch-tokens 8 \
  --max-queue 8 \
  --threads 4 \
  --rank-spec "stevef@192.168.10.6|192.168.10.6|LITTLEBIT_PREFIX_CACHE_MIB=${CACHE_MIB} /home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache-tp5|${S0}" \
  --rank-spec "pi@192.168.10.3|192.168.10.3|/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon-prefixcache-tp5|${S1}" \
  --rank-spec "pi@192.168.10.4|192.168.10.4|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache-tp5|${S2}" \
  --rank-spec "pi@192.168.10.2|192.168.10.2|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache-tp5|${S3}" \
  --rank-spec "stevef@192.168.1.60|192.168.10.7|/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache-tp5|${S4}"

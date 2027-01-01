#!/usr/bin/env bash
# Start the 4-Pi TP-4 OpenAI-compatible HTTP server for 7B, 14B, or 32B
# with opt-in KV prefix caching and recommended chunk=8 defaults.
#
# Usage:
#   ~/dev/littlebit.axcl/scripts/start_tp4_server.sh <7b|14b|32b> [cache_mib] [port]
#
# Examples:
#   ~/dev/littlebit.axcl/scripts/start_tp4_server.sh 7b
#   ~/dev/littlebit.axcl/scripts/start_tp4_server.sh 14b 512 18891
#   ~/dev/littlebit.axcl/scripts/start_tp4_server.sh 32b 256 18891
#   ~/dev/littlebit.axcl/scripts/start_tp4_server.sh 14b 0 18891   # cache disabled

set -euo pipefail

MODEL="${1:-14b}"
PORT="${3:-18891}"
REPO="/home/stevef/dev/littlebit.axcl"
TOKENIZER="${REPO}/models/qwen2.5-coder-14b-instruct-bf16-20261213/tokenizer.json"

# Opt-in speed optimisations (all OFF by default to preserve production baseline):
#   LITTLEBIT_DRAFT_K=0|2|3|auto|adaptive
#                                      (auto -> 7B: K=2, 14B: K=3; active only when conc==1)
#   LITTLEBIT_DRAFT_MODEL_DIR=/path    (rank 0 only, e.g. .../models/cpu_draft_05b_int4)
#   LITTLEBIT_KV_MODE=f32|q8_gqa       (independent opt-in flag; default f32)
DRAFT_K="${LITTLEBIT_DRAFT_K:-0}"
DRAFT_DIR="${LITTLEBIT_DRAFT_MODEL_DIR:-}"
KV_MODE="${LITTLEBIT_KV_MODE:-f32}"

case "${MODEL,,}" in
  7b)
    CFG="qwen2_5_coder_7b"
    MID="qwen2.5-coder-7b-int4-tp4"
    CACHE_MIB="${2:-256}"
    BASE_PORT=21900
    S0="/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0"
    S1="/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213"
    S2="/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213"
    S3="/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213"
    ;;
  14b)
    CFG="qwen2_5_coder_14b"
    MID="qwen2.5-coder-14b-int4-tp4"
    CACHE_MIB="${2:-512}"
    BASE_PORT=21920
    S0="/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213"
    S1="/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213"
    S2="/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213"
    S3="/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213"
    ;;
  32b)
    CFG="qwen2_5_coder_32b"
    MID="qwen2.5-coder-32b-int4-tp4"
    CACHE_MIB="${2:-256}"
    BASE_PORT=21940
    S0="/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213"
    S1="/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213"
    S2="/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213"
    S3="/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213"
    ;;
  *)
    echo "Usage: $0 <7b|14b|32b> [cache_mib] [port]" >&2
    exit 1
    ;;
esac

RANK0_ENV="LITTLEBIT_PREFIX_CACHE_MIB=${CACHE_MIB} LITTLEBIT_KV_MODE=${KV_MODE}"
WORKER_ENV="LITTLEBIT_KV_MODE=${KV_MODE}"
if [[ "${DRAFT_K}" != "0" && -n "${DRAFT_DIR}" ]]; then
  RANK0_ENV="${RANK0_ENV} LITTLEBIT_DRAFT_K=${DRAFT_K} LITTLEBIT_DRAFT_MODEL_DIR=${DRAFT_DIR}"
fi

echo "[start_tp4_server] starting ${MID} on http://127.0.0.1:${PORT} (prefix_cache=${CACHE_MIB} MiB, chunk=8, slots=4, draft_k=${DRAFT_K}, kv=${KV_MODE})"
echo "[start_tp4_server] press Ctrl-C to stop all 4 Pi ranks cleanly"

exec python3 -u "${REPO}/server/tp_prefixcache_http_server_20261214.py" \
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
  --rank-spec "stevef@192.168.10.6|192.168.10.6|${RANK0_ENV} /home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache|${S0}" \
  --rank-spec "pi@192.168.10.3|192.168.10.3|${WORKER_ENV} /home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon-prefixcache|${S1}" \
  --rank-spec "pi@192.168.10.4|192.168.10.4|${WORKER_ENV} /home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache|${S2}" \
  --rank-spec "pi@192.168.10.2|192.168.10.2|${WORKER_ENV} /home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache|${S3}"

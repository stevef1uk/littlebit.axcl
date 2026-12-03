#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
 target) image=pulsar2:7.0-patch1-lite; src=checkpoints/m31_qwen7b_rtn_int4; dst=compiled/m31_qwen7b_m4_ctx2048; args=(--kv_cache_len 2047 --prefill_len 4 --last_kv_cache_len 4 --last_kv_cache_len 128 --last_kv_cache_len 512 --parallel 2);;
 draft) image=pulsar2:4.2; src=checkpoints/Qwen2.5-Coder-0.5B-Instruct; dst=compiled/qwen_coder_05b_s4_ctx1024; args=(--kv_cache_len 1023 --prefill_len 128 --parallel 4);;
 *) echo 'Usage: compile_models.sh target|draft [--execute]'; exit 2;;
esac
cmd=(docker run --rm --shm-size=8g -v "$PWD:/workspace" -w /workspace --entrypoint /bin/bash "$image" -c 'unset FLOAT_MATMUL_USE_CONV_EU; exec pulsar2 llm_build "$@"' bash --input_path "$src" --output_path "$dst" --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --chip AX650 --check_level 0 "${args[@]}")
printf '%q ' "${cmd[@]}"; echo
[[ ${2:-} == --execute ]] || exit 0
[[ -f $src/config.json && ! -e $dst ]] || { echo 'Missing checkpoint or output exists'; exit 1; }
mkdir -p build_logs
"${cmd[@]}" 2>&1 | tee "build_logs/$(basename "$dst").log"

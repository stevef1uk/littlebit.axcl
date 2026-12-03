#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DRAFT_REVISION:?Supply verified upstream 0.5B commit SHA}"
[[ $DRAFT_REVISION =~ ^[0-9a-f]{40}$ ]]
hf download Qwen/Qwen2.5-Coder-7B-Instruct --revision c03e6d358207e414f1eca0bb1891e29f1db0e242 --local-dir checkpoints/Qwen2.5-Coder-7B-Instruct
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct --revision "$DRAFT_REVISION" --local-dir checkpoints/Qwen2.5-Coder-0.5B-Instruct

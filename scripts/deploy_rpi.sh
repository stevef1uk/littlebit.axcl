#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${1:?Usage: deploy_rpi.sh user@host remote_repo}"
: "${2:?Remote repository absolute path required}"
[[ $2 =~ ^/[a-zA-Z0-9_./-]+$ ]]
for d in m31_qwen7b_m4_ctx2048 qwen_coder_05b_s4_ctx1024; do
  src="models/$d"; test -d "$src"
  (cd "$src"; find -L . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  ssh "$1" "test ! -e '$2/models/$d' && mkdir -p '$2/models/$d'"
  rsync -avL "$src/" "$1:$2/models/$d/"
  ssh "$1" "cd '$2/models/$d' && sha256sum -c SHA256SUMS"
done

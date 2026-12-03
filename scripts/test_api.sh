#!/usr/bin/env bash
set -euo pipefail
url=${1:-http://127.0.0.1:8000}
auth=(); if [[ -n ${M44C_API_KEY:-} ]]; then auth=(-H "Authorization: Bearer $M44C_API_KEY"); fi
curl -fsS "${auth[@]}" "$url/v1/models" | jq
curl -fsS "${auth[@]}" "$url/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"qwen2.5-coder-7b","messages":[{"role":"user","content":"Write a Python binary search function."}],"max_tokens":512,"stream":false}' | jq '{answer:.choices[0].message.content,usage,timings}'

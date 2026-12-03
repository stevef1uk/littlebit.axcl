#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f ~/.m44c_api.env ]]; then source ~/.m44c_api.env; fi
exec /usr/bin/python3 benchmarks/m44c/server.py "$@"

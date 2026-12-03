#!/usr/bin/env bash
set -euo pipefail
uname -a; free -h; df -h .
case ${1:-} in
 omen) docker image inspect pulsar2:4.2 pulsar2:7.0-patch1-lite >/dev/null; docker --version;;
 pi) axcl-smi; test -r /usr/include/axcl/axcl.h; test -r /usr/lib/axcl/libaxcl_rt.so; g++ --version; /usr/bin/python3 -c 'import transformers; print(transformers.__version__)';;
 *) echo 'Usage: check_environment.sh omen|pi'; exit 2;;
esac

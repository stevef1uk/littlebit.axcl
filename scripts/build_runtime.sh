#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../benchmarks/m44c"
g++ -O3 -std=c++17 -I/usr/include/axcl native.cpp -L/usr/lib/axcl -laxcl_rt -o native.new
mv native.new native

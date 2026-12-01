#!/bin/bash

cd /workspace
set -o pipefail

mkdir -p benchmarks

echo "START: $(date)"

echo "=== NUMERICAL VALIDATION ==="

python3 -u export/validate_gate14b_tiles.py \
    > benchmarks/gate14b_validation.log 2>&1

if [ $? -ne 0 ]; then
    echo "Validation failed. Check validation log."
    exit 1
fi

echo "Validation PASS"

python3 export/build_gate14b_tiles.py || exit 1

for K in 5120 3712; do
    for N in 128 256 512 1024; do

        NAME="gate14b_tile_${K}x${N}"
        DIR="compiled/$NAME"

        mkdir -p "$DIR"

        echo "$(date) Building $NAME"

        if pulsar2 build \
            --input "models/$NAME.onnx" \
            --config configs/binary_fused_s8lut.json \
            --output_dir "$DIR" \
            --output_name "$NAME.axmodel" \
            --compiler.npu_perf true \
            > "$DIR/build.log" 2>&1
        then
            echo "$NAME PASS"
        else
            echo "$NAME FAIL"
            tail -n 5 "$DIR/build.log"
        fi

    done
done

echo "=== COMPILER SUMMARY ==="

python3 - <<'PY'
import csv
from pathlib import Path
from collections import defaultdict

print(f"{'MODEL':30s} {'CYCLES':>12s} "
      f"{'CYCLES/WEIGHT':>15s} {'GATHER %':>10s}")

for d in sorted(Path("compiled").glob("gate14b_tile_*")):

    K,N = map(int,d.name.split("_")[-1].split("x"))
    profiles = list(d.rglob("op_profile.csv"))

    if not profiles:
        print(d.name, "NO PROFILE")
        continue

    totals = defaultdict(float)

    for p in profiles:
        with p.open() as f:
            for r in csv.DictReader(f):
                totals[r["type"]] += float(r["cycles"])

    total = sum(totals.values())

    if total:
        print(
            f"{d.name:30s} {total:12,.0f} "
            f"{total/(K*N):15.6f} "
            f"{100*totals['AxGather']/total:9.2f}%"
        )
PY

echo "FINISHED: $(date)"

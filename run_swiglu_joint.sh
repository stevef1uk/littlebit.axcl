#!/bin/bash

set -euo pipefail

for branch in gate up; do
    for factor in V U; do

        echo
        echo "=== COMPILING $branch $factor ==="

        pulsar2 build \
            --input "models/swiglu_joint_v1/$branch/gate14b_factor_${factor}_joint.onnx" \
            --config configs/binary_fused_s8lut.json \
            --output_dir "compiled/swiglu_joint_v1/$branch/$factor" \
            --output_name "gate14b_factor_${factor}_joint.axmodel" \
            --compiler.npu_perf true

    done
done

echo
echo "ALL FOUR JOINT AXMODELS COMPILED"

find compiled/swiglu_joint_v1 \
    -name '*.axmodel' \
    -exec ls -lh {} \;

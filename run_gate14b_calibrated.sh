#!/bin/bash

cd /workspace

echo "START: $(date)"

for FACTOR in V U; do
    NAME="gate14b_factor_${FACTOR}_calibrated"
    DIR="compiled/$NAME"

    mkdir -p "$DIR"

    echo "Building $NAME"

    if pulsar2 build \
        --input "models/$NAME.onnx" \
        --config configs/binary_fused_s8lut.json \
        --output_dir "$DIR" \
        --output_name "$NAME.axmodel" \
        --compiler.npu_perf true \
        > "$DIR/build.log" 2>&1
    then
        echo "$NAME PASS"
        ls -lh "$DIR"/*.axmodel
    else
        echo "$NAME FAIL"
        tail -n 15 "$DIR/build.log"
    fi
done

echo "FINISHED: $(date)"

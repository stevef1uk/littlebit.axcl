#!/usr/bin/env python3
"""Build a batch-two FP32-output constant-packed full V graph."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "objective_l_constant_packed_v_full_layer1_unitlut_fp32.onnx"
OUTPUT = ROOT / "models" / "objective_l_constant_packed_v_full_layer1_batch2_unitlut_fp32.onnx"


def main():
    model = onnx.load(SOURCE)
    for value in [*model.graph.input, *model.graph.output]:
        value.type.tensor_type.shape.dim[0].dim_value = 2
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

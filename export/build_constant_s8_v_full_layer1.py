#!/usr/bin/env python3
"""Build a layer-one-calibrated full constant-S8 V diagnostic graph."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "objective_l_constant_s8_v_full.onnx"
OUTPUT = ROOT / "models" / "objective_l_constant_s8_v_full_layer1.onnx"


def set_floats(node, name, values):
    for attribute in node.attribute:
        if attribute.name == name:
            del attribute.floats[:]
            attribute.floats.extend(values)
            return
    raise KeyError(f"{node.name}: {name}")


def set_ints(node, name, values):
    for attribute in node.attribute:
        if attribute.name == name:
            del attribute.ints[:]
            attribute.ints.extend(values)
            return
    raise KeyError(f"{node.name}: {name}")


def main() -> None:
    model = onnx.load(SOURCE)
    quantize = next(n for n in model.graph.node if n.op_type == "AxQuantizeLinear")
    matmul = next(n for n in model.graph.node if n.op_type == "AxQuantizedMatMul")
    dequantize = next(n for n in model.graph.node if n.op_type == "AxDequantizeLinear")
    set_floats(quantize, "output_scales", [1.0])
    set_ints(quantize, "output_zeropoints", [0])
    set_floats(matmul, "input_scales", [1.0, 1.0 / 127.0])
    set_ints(matmul, "input_zeropoints", [0, 0])
    set_floats(matmul, "output_scales", [1.0])
    set_ints(matmul, "output_zeropoints", [128])
    set_floats(dequantize, "input_scales", [1.0])
    set_ints(dequantize, "input_zeropoints", [128])
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

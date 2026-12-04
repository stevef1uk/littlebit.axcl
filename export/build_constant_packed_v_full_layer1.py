#!/usr/bin/env python3
"""Build a layer-one-calibrated full constant-packed binary V graph."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "models" / "gate14b_factor_V_calibrated.onnx"
WEIGHTS = ROOT / "models" / "littlebit_compact_v1" / "layer_01" / "weights.npz"
OUTPUT = ROOT / "models" / "objective_l_constant_packed_v_full_layer1_unitlut_fp32.onnx"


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
    model = onnx.load(TEMPLATE)
    packed = np.load(WEIGHTS)["gate_V_packed"]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        axis=1,
        bitorder="little",
    )
    constants = []
    keep_inputs = []
    for value in model.graph.input:
        if not value.name.endswith("_packed"):
            keep_inputs.append(value)
            continue
        tile = int(value.name.split("_tile", 1)[1].split("_", 1)[0])
        start = tile * 256
        stop = min(start + 256, packed.shape[0])
        tile_bits = bits.T[:, start:stop]
        payload = np.packbits(tile_bits.reshape(-1), bitorder="little")
        constants.append(
            numpy_helper.from_array(
                payload.reshape(tuple(d.dim_value for d in value.type.tensor_type.shape.dim)),
                name=value.name,
            )
        )
    del model.graph.input[:]
    model.graph.input.extend(keep_inputs)
    model.graph.initializer.extend(constants)
    for node in model.graph.node:
        if node.op_type == "AxQuantizeLinear":
            set_floats(node, "output_scales", [1.0])
            set_ints(node, "output_zeropoints", [0])
        elif node.op_type == "AxQuantizedMatMul":
            set_floats(node, "input_scales", [1.0, 1.0 / 127.0])
            set_ints(node, "input_zeropoints", [0, 0])
            set_floats(node, "output_scales", [1.0])
            set_ints(node, "output_zeropoints", [128])
        elif node.op_type == "AxDequantizeLinear":
            set_floats(node, "input_scales", [1.0])
            set_ints(node, "input_zeropoints", [128])
    dequant_outputs = {}
    for node in model.graph.node:
        if node.op_type == "AxQuantizedMatMul":
            for attribute in node.attribute:
                if attribute.name == "output_dtype":
                    attribute.s = b"FP32"
            set_floats(node, "output_scales", [1.0])
            set_ints(node, "output_zeropoints", [0])
        elif node.op_type == "AxDequantizeLinear":
            dequant_outputs[node.output[0]] = node.input[0]
    for node in model.graph.node:
        node.input[:] = [
            dequant_outputs.get(value, value) for value in node.input
        ]
    nodes = [
        node for node in model.graph.node
        if node.op_type != "AxDequantizeLinear"
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    for initializer in model.graph.initializer:
        if initializer.name.endswith("_lut"):
            values = np.asarray(
                numpy_helper.to_array(initializer), dtype=np.int8
            )
            initializer.CopyFrom(
                numpy_helper.from_array(
                    np.where(values < 0, -1, 1).astype(np.int8),
                    name=initializer.name,
                )
            )
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(f"constant packed bytes={sum(x.raw_data.__len__() for x in constants)}")


if __name__ == "__main__":
    main()

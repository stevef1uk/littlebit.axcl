#!/usr/bin/env python3
"""Build a constant-S8 V tile from the frozen layer-one compact factors."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "models" / "gate14b_tile_5120x128.onnx"
WEIGHTS = ROOT / "models" / "littlebit_compact_v1" / "layer_01" / "weights.npz"
OUTPUT = ROOT / "models" / "objective_l_constant_s8_v128.onnx"


def attr(node: onnx.NodeProto, name: str):
    for item in node.attribute:
        if item.name == name:
            return helper.get_attribute_value(item)
    raise KeyError(f"{node.name}: missing attribute {name}")


def main() -> None:
    template = onnx.load(TEMPLATE)
    quantize = next(n for n in template.graph.node if n.op_type == "AxQuantizeLinear")
    matmul = next(n for n in template.graph.node if n.op_type == "AxQuantizedMatMul")
    dequantize = next(n for n in template.graph.node if n.op_type == "AxDequantizeLinear")

    packed = np.load(WEIGHTS)["gate_V_packed"]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(packed.shape[0], packed.shape[1] * 32)[:, :5120]
    # The compact V matrix is [rank, hidden], while MatMul consumes [hidden, tile].
    weight = (1 - 2 * bits[:128].astype(np.int8)).T

    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 5120])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 128])
    initializer = numpy_helper.from_array(weight, name="constant_s8_v128")

    q = helper.make_node(
        quantize.op_type,
        ["input"],
        ["input_q"],
        name="input_QuantizeLinear",
        **{a.name: helper.get_attribute_value(a) for a in quantize.attribute},
    )
    mm = helper.make_node(
        matmul.op_type,
        ["input_q", initializer.name],
        ["output_q"],
        name="constant_s8_v128",
        **{a.name: helper.get_attribute_value(a) for a in matmul.attribute},
    )
    dq = helper.make_node(
        dequantize.op_type,
        ["output_q"],
        ["output"],
        name="output_DequantizeLinear",
        **{a.name: helper.get_attribute_value(a) for a in dequantize.attribute},
    )
    graph = helper.make_graph(
        [q, mm, dq],
        "objective_l_constant_s8_v128",
        [input_info],
        [output_info],
        [initializer],
    )
    model = helper.make_model(
        graph,
        producer_name="littlebit.axcl",
        opset_imports=list(template.opset_import),
    )
    model.ir_version = template.ir_version
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(f"weight shape={weight.shape} dtype={weight.dtype}")
    print(f"input_scale={attr(quantize, 'output_scales')[0]}")
    print(f"output_scale={attr(matmul, 'output_scales')[0]}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a diagnostic full constant-S8 V projection."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "models" / "gate14b_factor_V_calibrated.onnx"
WEIGHTS = ROOT / "models" / "littlebit_compact_v1" / "layer_01" / "weights.npz"
OUTPUT = ROOT / "models" / "objective_l_constant_s8_v_full.onnx"


def values(node: onnx.NodeProto) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def main() -> None:
    template = onnx.load(TEMPLATE)
    quantize = next(n for n in template.graph.node if n.op_type == "AxQuantizeLinear")
    matmul = next(n for n in template.graph.node if n.op_type == "AxQuantizedMatMul")
    dequantize = next(n for n in template.graph.node if n.op_type == "AxDequantizeLinear")
    packed = np.load(WEIGHTS)["gate_V_packed"]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(3712, 5120)
    weight = (1 - 2 * bits.astype(np.int8)).T
    initializer = numpy_helper.from_array(weight, name="constant_s8_v_full")
    inputs = [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 5120])]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3712])]
    nodes = [
        helper.make_node(
            quantize.op_type, ["input"], ["input_q"],
            name="input_QuantizeLinear", **values(quantize),
        ),
        helper.make_node(
            matmul.op_type, ["input_q", initializer.name], ["output_q"],
            name="constant_s8_v_full", **values(matmul),
        ),
        helper.make_node(
            dequantize.op_type, ["output_q"], ["output"],
            name="output_DequantizeLinear", **values(dequantize),
        ),
    ]
    graph = helper.make_graph(
        nodes, "objective_l_constant_s8_v_full", inputs, outputs, [initializer]
    )
    model = helper.make_model(
        graph, producer_name="littlebit.axcl",
        opset_imports=list(template.opset_import),
    )
    model.ir_version = template.ir_version
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(f"weight shape={weight.shape} bytes={weight.nbytes}")


if __name__ == "__main__":
    main()

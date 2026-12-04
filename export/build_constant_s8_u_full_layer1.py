#!/usr/bin/env python3
"""Build a full constant-S8 U projection performance control."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "models" / "gate14b_factor_U_calibrated.onnx"
WEIGHTS = ROOT / "models" / "littlebit_compact_v1" / "layer_01" / "weights.npz"
OUTPUT = ROOT / "models" / "objective_l_constant_s8_u_full_layer1.onnx"


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def set_floats(node, name, values):
    for a in node.attribute:
        if a.name == name:
            del a.floats[:]
            a.floats.extend(values)
            return


def set_ints(node, name, values):
    for a in node.attribute:
        if a.name == name:
            del a.ints[:]
            a.ints.extend(values)
            return


def main():
    template = onnx.load(TEMPLATE)
    q = next(n for n in template.graph.node if n.op_type == "AxQuantizeLinear")
    mm = next(n for n in template.graph.node if n.op_type == "AxQuantizedMatMul")
    dq = next(n for n in template.graph.node if n.op_type == "AxDequantizeLinear")
    packed = np.load(WEIGHTS)["gate_U_packed"]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(13824, 3712)
    weight = (1 - 2 * bits.astype(np.int8)).T
    initializer = numpy_helper.from_array(weight, name="constant_s8_u_full")
    set_floats(q, "output_scales", [1.0])
    set_ints(q, "output_zeropoints", [0])
    set_floats(mm, "input_scales", [1.0, 1.0 / 127.0])
    set_ints(mm, "input_zeropoints", [0, 0])
    set_floats(mm, "output_scales", [32.0])
    set_ints(mm, "output_zeropoints", [128])
    set_floats(dq, "input_scales", [32.0])
    set_ints(dq, "input_zeropoints", [128])
    graph = helper.make_graph(
        [
            helper.make_node(q.op_type, ["input"], ["input_q"],
                             name="input_QuantizeLinear", **attrs(q)),
            helper.make_node(mm.op_type, ["input_q", initializer.name], ["output_q"],
                             name="constant_s8_u_full", **attrs(mm)),
            helper.make_node(dq.op_type, ["output_q"], ["output"],
                             name="output_DequantizeLinear", **attrs(dq)),
        ],
        "objective_l_constant_s8_u_full_layer1",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3712])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 13824])],
        [initializer],
    )
    model = helper.make_model(
        graph, producer_name="littlebit.axcl",
        opset_imports=list(template.opset_import),
    )
    model.ir_version = template.ir_version
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(f"weight bytes={weight.nbytes}")


if __name__ == "__main__":
    main()

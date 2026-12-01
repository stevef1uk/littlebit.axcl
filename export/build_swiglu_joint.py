import json
from pathlib import Path

import onnx
from onnx import helper

ROOT = Path("models/swiglu_joint_v1")

calibration = json.loads(
    (ROOT / "joint_calibration_results.json")
    .read_text()
)

def replace_attribute(node, name, value):

    matches = [
        a for a in node.attribute
        if a.name == name
    ]

    assert len(matches) == 1, (
        node.op_type, node.name, name
    )

    matches[0].CopyFrom(
        helper.make_attribute(name, value)
    )

for branch in ("gate", "up"):

    scales = calibration[f"{branch}_scales"]

    destination = ROOT / branch
    destination.mkdir(parents=True, exist_ok=True)

    for factor in ("V", "U"):

        source = Path(
            f"models/gate14b_factor_{factor}.onnx"
        )

        model = onnx.load(str(source))

        input_scale = float(
            scales[f"{factor}_input"]
        )

        output_scale = float(
            scales[f"{factor}_output"]
        )

        counts = {
            "AxQuantizeLinear": 0,
            "AxQuantizedMatMul": 0,
            "AxDequantizeLinear": 0
        }

        for node in model.graph.node:

            if node.op_type == "AxQuantizeLinear":

                replace_attribute(
                    node, "output_scales",
                    [input_scale]
                )

                counts[node.op_type] += 1

            elif node.op_type == "AxQuantizedMatMul":

                replace_attribute(
                    node, "input_scales",
                    [input_scale, 2.0 / 255.0]
                )

                replace_attribute(
                    node, "input_zeropoints",
                    [0, 0]
                )

                replace_attribute(
                    node, "output_scales",
                    [output_scale]
                )

                replace_attribute(
                    node, "output_zeropoints",
                    [128]
                )

                counts[node.op_type] += 1

            elif node.op_type == "AxDequantizeLinear":

                replace_attribute(
                    node, "input_scales",
                    [output_scale]
                )

                replace_attribute(
                    node, "input_zeropoints",
                    [128]
                )

                counts[node.op_type] += 1

        expected = 15 if factor == "V" else 54

        assert all(
            count == expected
            for count in counts.values()
        ), counts

        path = destination / (
            f"gate14b_factor_{factor}_joint.onnx"
        )

        onnx.save(model, str(path))

        print(
            branch, factor,
            "input scale:", input_scale,
            "output scale:", output_scale,
            "updated:", counts
        )

        print("Saved:", path)

print("\nJOINT CALIBRATION GRAPH GENERATION PASS")

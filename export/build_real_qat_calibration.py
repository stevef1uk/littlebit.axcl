from pathlib import Path
import json
import onnx

ROOT = Path("models/real_qat_v1")

calibration = json.loads(
    (ROOT / "calibration_results.json").read_text()
)

scales = calibration["scales"]

def attr(node, name):
    matches = [
        a for a in node.attribute
        if a.name == name
    ]
    assert len(matches) == 1, (node.name, name)
    return matches[0]

for factor, expected in (("V", 15), ("U", 54)):

    source = Path(
        f"models/gate14b_factor_{factor}.onnx"
    )

    assert source.exists(), source

    model = onnx.load(str(source))

    input_scale = scales[factor + "_input"]
    output_scale = scales[factor + "_output"]

    counts = {
        "input_quantizers": 0,
        "matmuls": 0,
        "output_dequantizers": 0
    }

    for node in model.graph.node:

        if (
            node.op_type == "AxQuantizeLinear"
            and node.input[0] == "input"
        ):
            attr(
                node, "output_scales"
            ).floats[0] = input_scale

            counts["input_quantizers"] += 1

        elif node.op_type == "AxQuantizedMatMul":

            attr(
                node, "input_scales"
            ).floats[0] = input_scale

            attr(
                node, "output_scales"
            ).floats[0] = output_scale

            attr(
                node, "output_zeropoints"
            ).ints[0] = 128

            counts["matmuls"] += 1

        elif node.op_type == "AxDequantizeLinear":

            attr(
                node, "input_scales"
            ).floats[0] = output_scale

            attr(
                node, "input_zeropoints"
            ).ints[0] = 128

            counts["output_dequantizers"] += 1

    assert all(
        n == expected
        for n in counts.values()
    ), counts

    destination = ROOT / (
        f"gate14b_factor_{factor}_real.onnx"
    )

    onnx.save(model, str(destination))

    print("\nFactor:", factor)
    print("Input scale:", input_scale)
    print("Output scale:", output_scale)
    print("Modified nodes:", counts)
    print("Saved:", destination)

print("\nREAL QAT GRAPH CALIBRATION PASS")

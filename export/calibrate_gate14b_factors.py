import onnx

configs = {
    "V": (0.0045, 0.35),
    "U": (0.0075, 0.65),
}

for factor, (input_scale, output_scale) in configs.items():

    name = f"gate14b_factor_{factor}"

    model = onnx.load(f"models/{name}.onnx")

    counts = {
        "input_quant": 0,
        "matmul": 0,
        "output_dequant": 0,
    }

    for node in model.graph.node:

        attrs = {a.name: a for a in node.attribute}

        if node.op_type == "AxQuantizeLinear":
            if node.input[0] == "input":
                attrs["output_scales"].floats[0] = input_scale
                counts["input_quant"] += 1

        elif node.op_type == "AxQuantizedMatMul":
            attrs["input_scales"].floats[0] = input_scale
            attrs["output_scales"].floats[0] = output_scale
            attrs["output_zeropoints"].ints[0] = 128
            counts["matmul"] += 1

        elif node.op_type == "AxDequantizeLinear":
            attrs["input_scales"].floats[0] = output_scale
            attrs["input_zeropoints"].ints[0] = 128
            counts["output_dequant"] += 1

    expected = 15 if factor == "V" else 54

    print(f"\nFactor {factor}")
    print("  Input scale:", input_scale)
    print("  Output scale:", output_scale)
    print("  Modified nodes:", counts)

    assert all(v == expected for v in counts.values()), counts

    path = f"models/{name}_calibrated.onnx"
    onnx.save(model, path)

    print("  Saved:", path)

print("\nCALIBRATION COMPLETE")

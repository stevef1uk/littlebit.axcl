import onnx
from onnx import helper, TensorProto
from pathlib import Path

source = next(
    Path("compiled/sdk_matmul_s8_NPU1")
    .rglob("matmul.onnx")
)

out = Path("models/sdk_matmul_controls")
out.mkdir(parents=True, exist_ok=True)

for dtype in ["FP32", "U8"]:
    m = onnx.load(str(source))

    # Align output width to 1024.
    m.graph.input[1].type.tensor_type.shape.dim[0].dim_value = 1024
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1024

    node = m.graph.node[0]

    if dtype == "U8":
        attrs = {
            "output_dtype": "U8",
            "output_scales": [32768.0],
            "output_zeropoints": [128],
        }

        for i, a in enumerate(node.attribute):
            if a.name in attrs:
                node.attribute[i].CopyFrom(
                    helper.make_attribute(a.name, attrs[a.name])
                )

        m.graph.output[0].type.tensor_type.elem_type = (
            TensorProto.UINT8
        )

    path = out / f"matmul_aligned_{dtype.lower()}.onnx"
    onnx.save(m, str(path))

    print("\nSaved:", path)
    print(helper.printable_graph(m.graph))

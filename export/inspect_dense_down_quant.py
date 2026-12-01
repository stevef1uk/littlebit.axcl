from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper

root = Path("compiled/dense_down_int8")

files = list(root.rglob("quant_axmodel.onnx"))

if not files:
    print("No quant_axmodel.onnx found")
    raise SystemExit(1)

for path in files:

    print("\nMODEL:", path)

    model = onnx.load(str(path))

    print("\n=== INITIALIZERS ===")

    for t in model.graph.initializer:

        a = numpy_helper.to_array(t)

        print(
            t.name,
            "shape:", a.shape,
            "dtype:", a.dtype,
            "MiB:", a.nbytes / 2**20
        )

        if a.size <= 16:
            print(" Values:", a)

        elif np.issubdtype(a.dtype, np.number):
            print(
                " Min:", a.min(),
                "Max:", a.max()
            )

    print("\n=== OPERATORS ===")

    for node in model.graph.node:

        print("\nOP:", node.op_type)
        print("Name:", node.name)
        print("Inputs:", list(node.input))
        print("Outputs:", list(node.output))

        for attr in node.attribute:

            value = helper.get_attribute_value(attr)

            if isinstance(value, onnx.TensorProto):
                a = numpy_helper.to_array(value)
                print(
                    attr.name,
                    "tensor:", a.shape,
                    a.dtype
                )
            else:
                print(
                    attr.name,
                    str(value)[:500]
                )

print("\nQUANTIZATION INSPECTION COMPLETE")

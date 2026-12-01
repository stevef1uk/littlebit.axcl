from pathlib import Path
import math
import onnx
from onnx import TensorProto, helper

paths = [
    Path("models/dense_down_v1/down_proj_compensated.onnx"),
    Path("models/dense_down_int4_v1/down_proj_4w8f.onnx")
]

for path in paths:

    print("\n" + "=" * 70)
    print("MODEL:", path)
    print("File MiB:", path.stat().st_size / 2**20)

    model = onnx.load(str(path))

    print("IR version:", model.ir_version)

    print("Opsets:", [
        (o.domain, o.version)
        for o in model.opset_import
    ])

    print("\n=== METADATA ===")

    for item in model.metadata_props:
        print(item.key, item.value)

    print("\n=== INITIALIZERS ===")

    total_bytes = 0

    for t in model.graph.initializer:

        size = len(t.SerializeToString())
        total_bytes += size

        print({
            "name": t.name,
            "shape": list(t.dims),
            "dtype": TensorProto.DataType.Name(t.data_type),
            "elements": math.prod(t.dims),
            "raw_bytes": len(t.raw_data),
            "serialized_mib": size / 2**20
        })

    print("Total initializer MiB:", total_bytes / 2**20)

    print("\n=== NODES ===")

    for node in model.graph.node:

        print({
            "name": node.name,
            "op": node.op_type,
            "domain": node.domain,
            "inputs": list(node.input),
            "outputs": list(node.output)
        })

        for attr in node.attribute:

            value = helper.get_attribute_value(attr)
            print("  ", attr.name, str(value)[:300])

    print("\n=== QUANTIZATION ANNOTATIONS ===")

    for annotation in model.graph.quantization_annotation:
        print(annotation)

print("\n4W8F GRAPH INSPECTION COMPLETE")

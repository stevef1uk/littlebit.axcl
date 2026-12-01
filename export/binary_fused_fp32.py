import onnx
from onnx import helper, TensorProto

source = "models/binary_fused_s8lut.onnx"
target = "models/binary_fused_fp32.onnx"

m = onnx.load(source)

mm = next(
    n for n in m.graph.node
    if n.op_type == "AxQuantizedMatMul"
)

dq = next(
    n for n in m.graph.node
    if n.op_type == "AxDequantizeLinear"
    and mm.output[0] in n.input
)

attrs = {
    "output_dtype": "FP32",
    "output_scales": [1.0],
    "output_zeropoints": [0],
}

for i, a in enumerate(mm.attribute):
    if a.name in attrs:
        mm.attribute[i].CopyFrom(
            helper.make_attribute(a.name, attrs[a.name])
        )

# Connect MatMul directly to the graph output.
mm.output[0] = dq.output[0]

m.graph.node.remove(dq)

m.graph.output[0].type.tensor_type.elem_type = (
    TensorProto.FLOAT
)

# Remove stale intermediate tensor metadata.
del m.graph.value_info[:]

onnx.save(m, target)

print("Saved:", target)
print(helper.printable_graph(m.graph))

print("\n=== MATMUL ATTRIBUTES ===")
for a in mm.attribute:
    print(a.name, helper.get_attribute_value(a))

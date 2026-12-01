from pathlib import Path
import onnx
import numpy as np
from onnx import helper, numpy_helper, TensorProto

source = (
    "compiled/binary_fused_u8/"
    "quant/quant_axmodel.onnx"
)

m = onnx.load(source, load_external_data=True)

g = m.graph

q = next(
    n for n in g.node
    if n.name == "unpacked_QuantizeLinear"
)

attrs = {
    a.name: helper.get_attribute_value(a)
    for a in q.attribute
}

scale = np.float32(attrs["output_scales"][0])
zp = attrs["output_zeropoints"][0]

lut = next(t for t in g.initializer if t.name == "lut")

original = numpy_helper.to_array(lut)

quantized = np.clip(
    np.rint(original / scale) + zp,
    -128, 127
).astype(np.int8)

lut.CopyFrom(
    numpy_helper.from_array(quantized, "lut")
)

old_output = q.output[0]
new_output = q.input[0]

for n in g.node:
    for i, name in enumerate(n.input):
        if name == old_output:
            n.input[i] = new_output

g.node.remove(q)

for v in list(g.value_info):
    if v.name == old_output:
        g.value_info.remove(v)
    elif v.name in ("lut", "unpacked", "weights"):
        v.type.tensor_type.elem_type = TensorProto.INT8

path = Path("models/binary_fused_s8lut.onnx")

onnx.save(m, str(path))

print("Original LUT:", original.dtype)
print("New LUT:", quantized.dtype)
print("Original bytes:", original.nbytes)
print("New bytes:", quantized.nbytes)
print("Quantized values:", np.unique(quantized))
print("Scale:", scale)
print("Zero point:", zp)

print("\n=== MODIFIED OPERATORS ===")

for n in g.node:
    print(n.op_type, list(n.input), "->", list(n.output))

print("\nSaved:", path)

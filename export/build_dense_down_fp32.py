import onnx
from onnx import helper, TensorProto
from pathlib import Path

source = Path(
    "compiled/dense_down_int8/quant/quant_axmodel.onnx"
)

target = Path("models/dense_down_fp32_v1")
target.mkdir(parents=True, exist_ok=True)

# Load the external INT8 weights as well.
m = onnx.load(str(source), load_external_data=True)

fc = next(
    n for n in m.graph.node
    if n.op_type == "AxQuantizedFullyConnected"
)

dq = next(
    n for n in m.graph.node
    if n.op_type == "AxDequantizeLinear"
    and fc.output[0] in n.input
)

print("=== ORIGINAL FC ATTRIBUTES ===")

for a in fc.attribute:
    v = helper.get_attribute_value(a)
    if a.name != "weight_scales":
        print(a.name, "=", v)

attrs = {
    "output_dtype": "FP32",
    "output_scales": [1.0],
    "output_zeropoints": [0],
}

for name, value in attrs.items():
    existing = next(
        (a for a in fc.attribute if a.name == name),
        None
    )

    replacement = helper.make_attribute(name, value)

    if existing is None:
        fc.attribute.append(replacement)
    else:
        existing.CopyFrom(replacement)

# Bypass output dequantisation.
fc.output[0] = dq.output[0]
m.graph.node.remove(dq)

del m.graph.value_info[:]

m.graph.output[0].type.tensor_type.elem_type = (
    TensorProto.FLOAT
)

path = target / "down_proj_compensated_fp32.onnx"

onnx.save(m, str(path))

print("\n=== MODIFIED GRAPH ===")

for n in m.graph.node:
    print(n.op_type, list(n.input), list(n.output))

print("\n=== MODIFIED FC ATTRIBUTES ===")

for a in fc.attribute:
    if a.name != "weight_scales":
        print(a.name, helper.get_attribute_value(a))

print("\nSaved:", path)
print("Size MiB:", path.stat().st_size / 2**20)
print("PASS")

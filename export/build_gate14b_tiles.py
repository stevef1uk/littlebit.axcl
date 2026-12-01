import onnx
import math

cases = [
    (5120, 128),
    (5120, 256),
    (5120, 512),
    (5120, 1024),
    (3712, 128),
    (3712, 256),
    (3712, 512),
    (3712, 1024),
]

for K, N in cases:
    m = onnx.load("models/binary_fused_s8lut.onnx")

    packed_bytes = K*N//8

    # Select a block size that divides the packed
    # payload exactly and avoids oversized dimensions.
    block = min(32768, packed_bytes)

    while packed_bytes % block:
        block //= 2

    for v in m.graph.input:
        dims = v.type.tensor_type.shape.dim

        if v.name == "packed":
            del dims[:]

            for size in (1, packed_bytes//block, block):
                dims.add().dim_value = size

        elif v.name == "input":
            dims[1].dim_value = K

    for v in m.graph.output:
        v.type.tensor_type.shape.dim[1].dim_value = N

    for node in m.graph.node:
        for a in node.attribute:

            if node.op_type == "AxReshape" and a.name == "shape":
                del a.ints[:]
                a.ints.extend([K,N])

            if (
                node.op_type == "AxQuantizedMatMul"
                and a.name == "output_scales"
            ) or (
                node.op_type == "AxDequantizeLinear"
                and a.name == "input_scales"
            ):
                a.floats[0] *= math.sqrt(K/512)

    del m.graph.value_info[:]

    name = f"gate14b_tile_{K}x{N}"

    onnx.save(m, f"models/{name}.onnx")

    print(name, "packed bytes:", packed_bytes)

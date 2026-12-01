from pathlib import Path
import onnx

source = "models/binary_fused_s8lut.onnx"

for n in (1024, 2048, 4096):
    m = onnx.load(source)

    g = m.graph
    packed_size = n * n // 8

    for v in g.input:
        dims = v.type.tensor_type.shape.dim

        if v.name == "packed":
            dims[1].dim_value = packed_size
        elif v.name == "input":
            dims[1].dim_value = n

    for v in g.output:
        v.type.tensor_type.shape.dim[1].dim_value = n

    for node in g.node:
        if node.op_type == "AxReshape":
            for a in node.attribute:
                if a.name == "shape":
                    del a.ints[:]
                    a.ints.extend([n, n])

    # Remove stale intermediate shape metadata.
    del g.value_info[:]

    path = Path(f"models/binary_s8lut_{n}.onnx")
    onnx.save(m, str(path))

    print(
        f"{n}x{n}: "
        f"{packed_size:,} packed bytes -> {path}"
    )

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator

# All 256 possible byte values
values = np.arange(256, dtype=np.uint32)

# LittleBit uses LSB-first packing
shifts = np.arange(8, dtype=np.uint32)

bits = (values[:, None] >> shifts) & 1
lut = 1.0 - 2.0 * bits.astype(np.float32)

graph = helper.make_graph(
    [
        helper.make_node(
            "Gather",
            ["lut", "packed"],
            ["unpacked"],
            axis=0
        ),
        helper.make_node(
            "Reshape",
            ["unpacked", "shape"],
            ["output"]
        )
    ],
    "binary_unpack_lut",
    [
        helper.make_tensor_value_info(
            "packed", TensorProto.INT32, [1, 128]
        )
    ],
    [
        helper.make_tensor_value_info(
            "output", TensorProto.FLOAT, [1, 1024]
        )
    ],
    [
        numpy_helper.from_array(lut, "lut"),
        numpy_helper.from_array(
            np.array([1, 1024], dtype=np.int64),
            "shape"
        )
    ]
)

model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 17)],
    ir_version=8
)

onnx.checker.check_model(model)

path = "models/binary_unpack_lut.onnx"
onnx.save(model, path)

rng = np.random.default_rng(42)

packed = rng.integers(
    0, 256, size=(1, 128), dtype=np.int32
)

expected = 1.0 - 2.0 * np.unpackbits(
    packed.astype(np.uint8),
    axis=1,
    bitorder="little"
).astype(np.float32)

actual = ReferenceEvaluator(model).run(
    None, {"packed": packed}
)[0]

np.testing.assert_array_equal(actual, expected)

print("ONNX validation: PASS")
print("Binary unpacking: PASS")
print("Input shape:", packed.shape)
print("Output shape:", actual.shape)
print("Unique values:", np.unique(actual))
print("Saved:", path)

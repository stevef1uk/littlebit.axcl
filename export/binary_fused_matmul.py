import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator

K = 512
N = 512

values = np.arange(256, dtype=np.uint32)
shifts = np.arange(8, dtype=np.uint32)

lut = 1.0 - 2.0 * (
    (values[:, None] >> shifts) & 1
).astype(np.float32)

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
            ["weights"]
        ),
        helper.make_node(
            "MatMul",
            ["input", "weights"],
            ["output"]
        )
    ],
    "binary_fused_matmul",
    [
        helper.make_tensor_value_info(
            "packed", TensorProto.INT32,
            [1, K * N // 8]
        ),
        helper.make_tensor_value_info(
            "input", TensorProto.FLOAT,
            [1, K]
        )
    ],
    [
        helper.make_tensor_value_info(
            "output", TensorProto.FLOAT,
            [1, N]
        )
    ],
    [
        numpy_helper.from_array(lut, "lut"),
        numpy_helper.from_array(
            np.array([K, N], dtype=np.int64),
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

path = "models/binary_fused_matmul.onnx"
onnx.save(model, path)

rng = np.random.default_rng(42)

packed = rng.integers(
    0, 256,
    size=(1, K * N // 8),
    dtype=np.int32
)

x = rng.standard_normal(
    (1, K)
).astype(np.float32)

weights = 1.0 - 2.0 * np.unpackbits(
    packed.astype(np.uint8),
    axis=1,
    bitorder="little"
).astype(np.float32)

weights = weights.reshape(K, N)

expected = x @ weights

actual = ReferenceEvaluator(model).run(
    None,
    {"packed": packed, "input": x}
)[0]

np.testing.assert_allclose(
    actual, expected, atol=1e-4, rtol=1e-4
)

print("ONNX validation: PASS")
print("Fused computation: PASS")
print("Binary weights:", K * N)
print("Packed bytes:", K * N // 8)
print("Output shape:", actual.shape)
print("Output bytes:", actual.nbytes)
print("Saved:", path)

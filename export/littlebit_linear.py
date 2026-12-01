from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

torch.manual_seed(42)
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

IN_FEATURES = 2048
OUT_FEATURES = 2048
TARGET_BITS = 0.55

a = IN_FEATURES
b = OUT_FEATURES

rank = max(
    8,
    int((a*b*TARGET_BITS - 16*(a+b))
        / (a+b+16)) // 8 * 8
)


def binary_matrix(rows, cols):
    return (
        torch.randint(0, 2, (rows, cols))
        .float() * 2 - 1
    )


class LittleBitLinear(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer(
            "V", binary_matrix(rank, a)
        )
        self.register_buffer(
            "U", binary_matrix(b, rank)
        )

        self.register_buffer(
            "v2", torch.rand(1, a) + 0.5
        )
        self.register_buffer(
            "v1", torch.rand(1, rank) + 0.5
        )
        self.register_buffer(
            "u2", torch.rand(1, rank) + 0.5
        )
        self.register_buffer(
            "u1",
            (torch.rand(1, b) + 0.5)
            / np.sqrt(a * rank)
        )

    def forward(self, x):
        return (
            (
                ((x * self.v2) @ self.V.t())
                * (self.v1 * self.u2)
            ) @ self.U.t()
        ) * self.u1

    def dense_weight(self):
        V_scaled = self.V * self.v2
        U_scaled = self.U * (self.v1 * self.u2)

        W = U_scaled @ V_scaled
        return W * self.u1.t()


class DenseLinear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, x):
        return x @ self.weight.t()


littlebit = LittleBitLinear().eval()
dense = DenseLinear(littlebit.dense_weight()).eval()

x = torch.randn(1, a)

print("=== Configuration ===")
print("Input features:", a)
print("Output features:", b)
print("Rank:", rank)
print("Target bits:", TARGET_BITS)

with torch.no_grad():
    y_lb = littlebit(x)
    y_dense = dense(x)

print("\n=== PyTorch validation ===")
print("Maximum absolute error:",
      (y_lb - y_dense).abs().max().item())

torch.testing.assert_close(
    y_lb, y_dense, atol=1e-4, rtol=1e-4
)

for name, model in [
    ("littlebit_linear", littlebit),
    ("dense_linear", dense)
]:
    path = MODELS / f"{name}.onnx"

    torch.onnx.export(
        model,
        (x,),
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True
    )

    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)

    print(f"\n=== {name} ===")
    print("File:", path)
    print("Size MiB:",
          path.stat().st_size / 1024**2)

    print("ONNX operations:")
    for node in graph.graph.node:
        print(" ", node.op_type)

    session = ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"]
    )

    result = session.run(
        None, {"input": x.numpy()}
    )[0]

    error = np.max(
        np.abs(result - y_lb.numpy())
    )

    print("ONNX maximum absolute error:", error)

    np.testing.assert_allclose(
        result,
        y_lb.numpy(),
        atol=1e-4,
        rtol=1e-4
    )

print("\nAll validation tests passed.")

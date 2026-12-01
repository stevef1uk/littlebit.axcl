from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path("/workspace")

class BinaryProjection(nn.Module):
    def __init__(self, path, device):
        super().__init__()

        with np.load(path) as data:
            for name in ("U", "V"):
                shape = tuple(data[f"{name}_shape"])
                packed = np.ascontiguousarray(
                    data[f"{name}_packed"],
                    dtype="<i4"
                )
                bits = np.unpackbits(
                    packed.view(np.uint8),
                    axis=1,
                    bitorder="little"
                )[:, :shape[1]]

                weights = 1.0 - 2.0 * bits.astype(
                    np.float32
                )

                assert weights.shape == shape

                self.register_buffer(
                    name,
                    torch.from_numpy(weights).to(device)
                )

            for name in ("u1", "u2", "v1", "v2"):
                self.register_buffer(
                    name,
                    torch.from_numpy(
                        data[name].astype(np.float32)
                    ).to(device)
                )

    def forward(self, x):
        x = x.float() * self.v2
        x = x @ self.V.T
        x = x * (self.v1 * self.u2)
        x = x @ self.U.T
        return x * self.u1


class HybridMLP(nn.Module):
    def __init__(self, device):
        super().__init__()

        self.gate = BinaryProjection(
            ROOT / "models/real_qat_v1/"
            "gate_proj_14b_packed.npz",
            device
        )

        self.up = BinaryProjection(
            ROOT / "models/up_qat_v1/"
            "up_proj_14b_packed.npz",
            device
        )

        checkpoint = torch.load(
            ROOT / "training/checkpoints/"
            "down_proj_14b_dense_compensating_best.pt",
            map_location="cpu",
            weights_only=True
        )

        weight = checkpoint["student"]["weight"]

        assert tuple(weight.shape) == (5120, 13824)

        self.register_buffer(
            "down_weight",
            weight.float().to(device)
        )

    def forward(self, x):
        dtype = x.dtype

        gate = self.gate(x)
        up = self.up(x)

        hidden = F.silu(gate) * up

        return F.linear(
            hidden, self.down_weight
        ).to(dtype)


def install_hybrid(model):
    layer = model.model.layers[0]
    device = layer.mlp.gate_proj.weight.device

    assert device.type == "cuda", device

    print("Replacing layer-zero MLP")
    print("Execution device:", device)

    del layer.mlp
    torch.cuda.empty_cache()

    layer.mlp = HybridMLP(device).eval()

    with torch.inference_mode():
        x = torch.randn(
            1, 8, 5120,
            device=device,
            dtype=torch.bfloat16
        )

        y = layer.mlp(x)

        assert y.shape == x.shape
        assert torch.isfinite(y).all()

    print("Hybrid MLP smoke test: PASS")
    print("GPU allocated MiB:",
          torch.cuda.memory_allocated() / 2**20)

    return model

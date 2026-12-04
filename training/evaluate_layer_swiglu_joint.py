import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from swiglu_fp32_simulator import (
    unpack,
    load_teacher_weight,
    DEVICE
)

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
parser.add_argument("--run", default="v1")
args = parser.parse_args()

L = args.layer
BATCH = 64

torch.backends.cuda.matmul.allow_tf32 = False

BASE = Path(f"training/checkpoints/layer_{L:02d}")
DATA = Path(
    f"training/activations/layer_{L:02d}/real_coding_v1"
)

OUT = Path(
    f"training/evaluation/layer_{L:02d}/"
    f"swiglu_joint_{args.run}/packed_evaluation.json"
)

if OUT.exists():
    raise FileExistsError(OUT)


class PackedProjection:

    def __init__(self, checkpoint):

        s = checkpoint["student"]
        latent = checkpoint["latent_parameters"]

        self.U = unpack(
            s["U_packed"], s["U_shape"]
        ).to(DEVICE)

        self.V = unpack(
            s["V_packed"], s["V_shape"]
        ).to(DEVICE)

        for name in ("U", "V"):
            expected = torch.where(
                latent[name] >= 0, 1.0, -1.0
            )

            actual = getattr(self, name).cpu()

            assert torch.equal(actual, expected), (
                f"Packed sign mismatch: {name}"
            )

        for name in ("u1", "u2", "v1", "v2"):
            setattr(
                self, name,
                s[name].to(DEVICE, dtype=torch.float32)
            )

        self.payload_bytes = sum(
            s[k].numel() * s[k].element_size()
            for k in (
                "U_packed", "V_packed",
                "u1", "u2", "v1", "v2"
            )
        )

        self.rank = self.V.shape[0]
        self.step = checkpoint["step"]

        assert self.rank == 3712

        print(
            "PACKED VERIFICATION PASS",
            checkpoint["projection"],
            "step:", self.step,
            "rank:", self.rank
        )

    def __call__(self, x):
        return (
            (
                ((x * self.v2) @ self.V.T)
                * (self.v1 * self.u2)
            ) @ self.U.T
        ) * self.u1


def load_independent(branch):

    ck = torch.load(
        BASE / f"{branch}_proj/best.pt",
        map_location="cpu",
        weights_only=True
    )

    return PackedProjection(ck)


original_gate = load_independent("gate")
original_up = load_independent("up")

joint = torch.load(
    BASE / f"swiglu_joint_{args.run}/best.pt",
    map_location="cpu",
    weights_only=True
)

joint_gate = PackedProjection(
    joint["branches"]["gate"]
)

joint_up = PackedProjection(
    joint["branches"]["up"]
)

joint_step = joint["step"]
del joint

WG = load_teacher_weight(L, "gate_proj")
WU = load_teacher_weight(L, "up_proj")
WD = load_teacher_weight(L, "down_proj")


class Accumulator:

    def __init__(self):
        self.error = 0.0
        self.energy = 0.0
        self.cosine = 0.0
        self.count = 0
        self.token_errors = []

    def add(self, pred, target):

        assert torch.isfinite(pred).all()

        diff = pred - target

        self.error += diff.square().sum().item()
        self.energy += target.square().sum().item()

        self.cosine += F.cosine_similarity(
            pred, target, dim=-1
        ).sum().item()

        self.count += len(target)

        token_error = (
            diff.norm(dim=-1)
            / target.norm(dim=-1).clamp_min(1e-12)
        )

        self.token_errors.append(token_error.cpu())

    def result(self):

        t = torch.cat(self.token_errors)

        return {
            "relative_error": (
                self.error / max(self.energy, 1e-30)
            ) ** 0.5,
            "mean_cosine": self.cosine / self.count,
            "mean_token_error": t.mean().item(),
            "median_token_error": t.median().item(),
            "p95_token_error":
                torch.quantile(t, 0.95).item(),
            "p99_token_error":
                torch.quantile(t, 0.99).item(),
            "worst_token_error": t.max().item()
        }


result = {
    "layer": L,
    "joint_step": joint_step,
    "rank": joint_gate.rank,
    "original_payload_bytes": (
        original_gate.payload_bytes
        + original_up.payload_bytes
    ),
    "joint_payload_bytes": (
        joint_gate.payload_bytes
        + joint_up.payload_bytes
    ),
    "splits": {}
}

assert (
    result["original_payload_bytes"]
    == result["joint_payload_bytes"]
)

with torch.inference_mode():

    for split in ("validation", "test"):

        x = torch.load(
            DATA / f"{split}.pt",
            map_location="cpu",
            weights_only=True
        )

        assert x.shape == (4096, 5120)
        assert torch.isfinite(x).all()

        names = ("gate", "up", "swiglu", "mlp")

        variants = {
            "independent": (original_gate, original_up),
            "joint": (joint_gate, joint_up)
        }

        accum = {
            variant: {
                name: Accumulator()
                for name in names
            }
            for variant in variants
        }

        for xb in x.split(BATCH):

            xb = xb.to(DEVICE)

            gt = xb @ WG.T
            ut = xb @ WU.T
            ht = F.silu(gt) * ut
            yt = ht @ WD.T

            for variant, (gate, up) in variants.items():

                g = gate(xb)
                u = up(xb)
                h = F.silu(g) * u
                y = h @ WD.T

                for name, pred, target in (
                    ("gate", g, gt),
                    ("up", u, ut),
                    ("swiglu", h, ht),
                    ("mlp", y, yt)
                ):
                    accum[variant][name].add(
                        pred, target
                    )

        result["splits"][split] = {
            variant: {
                name: metric.result()
                for name, metric in metrics.items()
            }
            for variant, metrics in accum.items()
        }

        print("\nCOMPLETED:", split, flush=True)

result["payload_mib"] = (
    result["joint_payload_bytes"] / 2**20
)

result["bits_per_weight"] = (
    result["joint_payload_bytes"] * 8
    / (2 * 13824 * 5120)
)

result["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

OUT.parent.mkdir(parents=True, exist_ok=True)

with OUT.open("x") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
print("\nSaved:", OUT)
print("JOINT PACKED EVALUATION COMPLETE")

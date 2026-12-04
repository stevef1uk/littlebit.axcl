import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from compressed_mlp import CompressedMLP
from swiglu_fp32_simulator import load_teacher_weight
from runtime.compact_mlp import CompactMLP

torch.backends.cuda.matmul.allow_tf32 = False

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
args = parser.parse_args()
L = args.layer
assert 1 <= L < 48
BATCH = 64

DATA = Path(
    f"training/activations/layer_{L:02d}/real_coding_v1"
)

ARTIFACT = Path(
    f"models/littlebit_compact_v1/layer_{L:02d}"
)

OUT = ARTIFACT / "validation.json"

if OUT.exists():
    raise FileExistsError(OUT)

start = time.perf_counter()

torch.cuda.reset_peak_memory_stats()

reference = CompressedMLP(L).eval()
compact = CompactMLP(ARTIFACT).eval()

assert compact.joint_step == reference.joint_step
assert compact.down_step == reference.down_step
assert compact.gs == reference.gs
assert compact.us == reference.us
assert compact.passes == reference.passes

print("=== WEIGHT REGRESSION ===")

for branch in ("gate", "up"):
    a = getattr(reference, branch)
    b = getattr(compact, branch)

    for name in (
        "U", "V", "u1", "u2",
        "v1", "v2", "rank_scale"
    ):
        assert torch.equal(
            getattr(a, name),
            getattr(b, name)
        ), (branch, name)

        print(branch, name, "EXACT")

assert torch.equal(
    reference.down_weight,
    compact.down_weight
)

print("Down weight: EXACT")
print("Calibration: EXACT")

WG = load_teacher_weight(L, "gate_proj")
WU = load_teacher_weight(L, "up_proj")
WD = load_teacher_weight(L, "down_proj")

results = {
    "layer": L,
    "joint_step": compact.joint_step,
    "down_step": compact.down_step,
    "weights_sha256": compact.manifest["weights_sha256"],
    "payload_bytes": compact.manifest["payload_bytes"],
    "weights_exact": True,
    "calibration_exact": True,
    "tf32": False,
    "batch_size": BATCH,
    "splits": {}
}

reference_path = Path(
    f"training/evaluation/layer_{L:02d}/"
    "swiglu_joint_v1/complete_mlp_test_v1.json"
)

evaluation = json.loads(reference_path.read_text())

assert evaluation["layer"] == L
assert evaluation["joint_step"] == compact.joint_step
assert evaluation["down_step"] == compact.down_step
assert evaluation["selected"] == "compensated_INT4_G32"
assert evaluation["gate_scales"] == list(compact.gs)
assert evaluation["up_scales"] == list(compact.us)
assert evaluation["passes"] == list(compact.passes)
assert evaluation["down_activation_quantization"] is False

expected_errors = {
    split: evaluation["splits"][split][
        "compensated_INT4_G32"
    ]["relative_error"]
    for split in ("validation", "test")
}

print("Expected errors:", expected_errors)

with torch.inference_mode():

    for split in ("validation", "test"):

        print(f"\n=== {split.upper()} ===")

        X = torch.load(
            DATA / f"{split}.pt",
            map_location="cpu",
            weights_only=True
        )

        assert isinstance(X, torch.Tensor)
        assert X.shape == (4096, 5120)

        error_energy = 0.0
        teacher_energy = 0.0
        cosine_sum = 0.0
        count = 0

        for xb in X.split(BATCH):

            xb = xb.cuda().float()

            ha = reference.student_hidden(xb)
            hb = compact.student_hidden(xb)

            assert torch.equal(ha, hb), (
                split, count, "SwiGLU mismatch"
            )

            ya = reference.forward_fp32(xb)
            yb = compact.forward_fp32(xb)

            assert torch.equal(ya, yb), (
                split, count, "MLP mismatch"
            )

            ht = F.silu(xb @ WG.T) * (xb @ WU.T)
            yt = ht @ WD.T

            assert torch.isfinite(yb).all()
            assert torch.isfinite(yt).all()

            error_energy += (
                (yb - yt).square().sum().item()
            )

            teacher_energy += (
                yt.square().sum().item()
            )

            cosine_sum += F.cosine_similarity(
                yb, yt, dim=-1
            ).sum().item()

            count += len(xb)

        relative_error = (
            error_energy / teacher_energy
        ) ** 0.5

        mean_cosine = cosine_sum / count

        assert count == 4096

        assert abs(
            relative_error - expected_errors[split]
        ) < 1e-5

        results["splits"][split] = {
            "tokens": count,
            "swiglu_exact": True,
            "mlp_exact": True,
            "max_absolute_difference": 0.0,
            "relative_error_vs_teacher": relative_error,
            "mean_cosine_vs_teacher": mean_cosine
        }

        print("SwiGLU outputs: EXACT")
        print("MLP outputs: EXACT")
        print("Relative error:", relative_error)
        print("Mean cosine:", mean_cosine)
        print("Tokens:", count)

torch.cuda.synchronize()

results["elapsed_seconds"] = (
    time.perf_counter() - start
)

results["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

with OUT.open("x") as f:
    json.dump(results, f, indent=2)

print("\nElapsed:", results["elapsed_seconds"])
print("Peak VRAM MiB:", results["peak_vram_mib"])
print("Saved:", OUT)
print("COMPACT MLP REGRESSION PASS")

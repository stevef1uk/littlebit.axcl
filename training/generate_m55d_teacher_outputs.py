"""M55D-1 Stage B: Generate FP32 teacher MLP outputs for expanded layer 27 dataset."""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")


def load_mlp_weights(layer, device):
    idx = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    ws = []
    for branch in ("gate", "up", "down"):
        key = f"model.layers.{layer}.mlp.{branch}_proj.weight"
        with safe_open(ROOT / idx[key], framework="pt", device="cpu") as f:
            ws.append(f.get_tensor(key).to(device=device, dtype=torch.float32))
    return ws


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--data-dir", type=Path, default=Path("training/activations/layer_27/m55d_coding_v1"))
    args = parser.parse_args()

    t0 = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.cuda.reset_peak_memory_stats()
    ws = load_mlp_weights(args.layer, "cuda")
    stats = {}

    for split in ("train", "validation", "evaluation"):
        x_path = args.data_dir / f"{split}.pt"
        y_path = args.data_dir / f"{split}_teacher_y.pt"
        if y_path.exists():
            raise FileExistsError(y_path)
        x = torch.load(x_path, map_location="cpu", weights_only=True)
        assert x.dtype == torch.float32 and x.ndim == 2 and x.shape[1] == 5120
        y = torch.empty_like(x)
        for start in range(0, len(x), 128):
            stop = min(start + 128, len(x))
            xb = x[start:stop].cuda()
            yb = F.linear(F.silu(F.linear(xb, ws[0])) * F.linear(xb, ws[1]), ws[2])
            y[start:stop] = yb.cpu()
        assert torch.isfinite(y).all()
        tmp = y_path.with_suffix(".tmp")
        torch.save(y, tmp)
        tmp.replace(y_path)
        stats[split] = {
            "shape": list(y.shape),
            "dtype": str(y.dtype),
            "rms": float(y.square().mean().sqrt()),
            "min": float(y.min()),
            "max": float(y.max()),
        }
        del x, y

    report = {
        "layer": args.layer,
        "teacher_outputs": stats,
        "runtime_seconds": time.monotonic() - t0,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    (args.data_dir / "teacher_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

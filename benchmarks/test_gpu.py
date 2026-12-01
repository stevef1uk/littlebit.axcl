import time
import torch
from safetensors import safe_open

torch.manual_seed(42)

checkpoint = (
    "checkpoints/Qwen2.5-Coder-0.5B-Instruct/"
    "model.safetensors"
)

key = "model.layers.0.mlp.gate_proj.weight"

with safe_open(checkpoint, framework="pt", device="cpu") as f:
    w = f.get_tensor(key).float()

print("=== PRETRAINED WEIGHTS ===")
print("Tensor:", key)
print("Shape:", tuple(w.shape))
print("Parameters:", w.numel())
print("Mean:", w.mean().item())
print("Std:", w.std().item())
print("Min:", w.min().item())
print("Max:", w.max().item())

print("\n=== CPU VS GPU SVD ===")

times = {}

for device in ("cpu", "cuda"):
    matrix = w.to(device)

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    u, s, vh = torch.linalg.svd(
        matrix, full_matrices=False
    )

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    times[device] = elapsed

    reconstructed = (u * s) @ vh

    error = (
        torch.linalg.norm(matrix - reconstructed)
        / torch.linalg.norm(matrix)
    ).item()

    print(device.upper())
    print("SVD seconds:", elapsed)
    print("Relative reconstruction error:", error)

    del matrix, u, s, vh, reconstructed

print("GPU SVD speedup:", times["cpu"] / times["cuda"])

print("\n=== GPU PRECISION BENCHMARK ===")

for dtype in (
    torch.float32,
    torch.float16,
    torch.bfloat16
):
    weight = w.to(device="cuda", dtype=dtype)
    x = torch.randn(128, 896, device="cuda", dtype=dtype)

    for _ in range(10):
        y = x @ weight.T

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(100):
        y = x @ weight.T

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print(dtype)
    print("Mean latency ms:", elapsed * 1000 / 100)
    print("Finite:", torch.isfinite(y).all().item())

    del weight, x, y

print("\n=== BACKPROPAGATION ===")

weight = w.to("cuda").requires_grad_(True)
x = torch.randn(128, 896, device="cuda")

torch.cuda.synchronize()
start = time.perf_counter()

y = x @ weight.T
loss = y.square().mean()
loss.backward()

torch.cuda.synchronize()

print("Forward/backward ms:",
      (time.perf_counter() - start) * 1000)
print("Loss:", loss.item())
print("Finite gradients:",
      torch.isfinite(weight.grad).all().item())

print("\n=== MEMORY ===")
print("Peak allocated MiB:",
      torch.cuda.max_memory_allocated() / 2**20)

free, total = torch.cuda.mem_get_info()
print("Free VRAM GiB:", free / 2**30)

print("\nBENCHMARK COMPLETE")

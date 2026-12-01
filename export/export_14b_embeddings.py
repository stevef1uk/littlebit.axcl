import json
from pathlib import Path

import torch
from safetensors import safe_open

source = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
target = Path("compiled/qwen_coder_14b_s4_ctx1024")

config = json.loads(
    (source / "config.json").read_text()
)

index = json.loads(
    (source / "model.safetensors.index.json").read_text()
)

key = "model.embed_tokens.weight"
shard = source / index["weight_map"][key]

print("Source shard:", shard)

with safe_open(str(shard), framework="pt", device="cpu") as f:
    embedding = f.get_tensor(key)

print("Shape:", tuple(embedding.shape))
print("Dtype:", embedding.dtype)

expected = (
    config["vocab_size"],
    config["hidden_size"]
)

assert tuple(embedding.shape) == expected

embedding = embedding.to(torch.bfloat16).contiguous()

output = target / "model.embed_tokens.weight.bfloat16.bin"

embedding.view(torch.uint16).numpy().tofile(output)

expected_bytes = expected[0] * expected[1] * 2

assert output.stat().st_size == expected_bytes

print("Output:", output)
print("Bytes:", output.stat().st_size)
print("MiB:", output.stat().st_size / 1024**2)
print("PASS")

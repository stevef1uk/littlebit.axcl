import json
import shutil
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

source = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
single = Path("checkpoints/Qwen2.5-Coder-14B-S4-Layer0")
target = Path("checkpoints/Qwen2.5-Coder-14B-S4-Layers4")

target.mkdir(parents=True, exist_ok=True)

config = json.loads((single / "config.json").read_text())
config["num_hidden_layers"] = 4
config["max_window_layers"] = 4

(target / "config.json").write_text(
    json.dumps(config, indent=2)
)

weights = {}

# Preserve our compensated layer zero,
# embeddings, final norm and LM head.
with safe_open(
    str(single / "model.safetensors"),
    framework="pt", device="cpu"
) as f:
    for key in f.keys():
        weights[key] = f.get_tensor(key)

# Add three distinct original transformer layers.
prefixes = tuple(
    f"model.layers.{i}." for i in range(1, 4)
)

for shard in sorted(source.glob("*.safetensors")):
    with safe_open(
        str(shard), framework="pt", device="cpu"
    ) as f:
        for key in f.keys():
            if key.startswith(prefixes):
                weights[key] = f.get_tensor(key)

for i in range(4):
    prefix = f"model.layers.{i}."
    count = sum(k.startswith(prefix) for k in weights)
    print(f"Layer {i}: {count} tensors")
    assert count == 12, (i, count)

for p in single.iterdir():
    if p.is_file() and p.suffix != ".safetensors":
        if p.name not in (
            "config.json", "model.safetensors.index.json"
        ):
            shutil.copy2(p, target / p.name)

save_file(
    weights,
    str(target / "model.safetensors"),
    metadata={"format": "pt"}
)

params = sum(t.numel() for t in weights.values())

print(f"Total parameters: {params:,}")
print(f"Total tensors: {len(weights)}")
print(f"Checkpoint: {target}")
print("PASS")

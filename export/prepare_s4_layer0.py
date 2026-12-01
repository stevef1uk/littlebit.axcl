import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path(
    "checkpoints/Qwen2.5-Coder-14B-Instruct"
)

DST = Path(
    "checkpoints/Qwen2.5-Coder-14B-S4-Layer0"
)

COMPENSATED = Path(
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt"
)

DST.mkdir(parents=True, exist_ok=True)

print("Loading original configuration")

config = json.loads(
    (SRC / "config.json").read_text()
)

assert config["hidden_size"] == 5120
assert config["intermediate_size"] == 13824
assert config["num_hidden_layers"] == 48

config["num_hidden_layers"] = 1
config["max_window_layers"] = 1

(DST / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("Reading Safetensors index")

index = json.loads(
    (SRC / "model.safetensors.index.json").read_text()
)

weight_map = index["weight_map"]

selected = {
    name: shard
    for name, shard in weight_map.items()
    if name.startswith("model.layers.0.")
    or name in (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight"
    )
}

print("Selected tensors:", len(selected))

DOWN = "model.layers.0.mlp.down_proj.weight"

assert DOWN in selected

weights = {}

for shard in sorted(set(selected.values())):

    names = [
        name for name, filename in selected.items()
        if filename == shard and name != DOWN
    ]

    print("Reading:", shard)

    with safe_open(
        str(SRC / shard),
        framework="pt",
        device="cpu"
    ) as f:

        for name in names:

            tensor = f.get_tensor(name)

            weights[name] = (
                tensor.to(torch.bfloat16)
                .contiguous()
            )

            print(
                name,
                tuple(tensor.shape),
                tensor.dtype
            )

print("Loading compensated down projection")

ckpt = torch.load(
    COMPENSATED,
    map_location="cpu",
    weights_only=True
)

w = ckpt["student"]["weight"].float()

assert w.shape == (5120, 13824)
assert torch.isfinite(w).all()

wb = w.to(torch.bfloat16)

rounding_error = (
    torch.linalg.vector_norm(wb.float() - w)
    / torch.linalg.vector_norm(w)
).item()

print("Compensated checkpoint step:", ckpt.get("step"))
print("BF16 weight rounding error:", rounding_error)

weights[DOWN] = wb.contiguous()

del ckpt, w

assert set(weights) == set(selected)

print("Saving experimental checkpoint")

save_file(
    weights,
    str(DST / "model.safetensors"),
    metadata={"format": "pt"}
)

for name in (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "LICENSE"
):

    if (SRC / name).exists():
        shutil.copy2(SRC / name, DST / name)

params = sum(t.numel() for t in weights.values())

payload = sum(
    t.numel() * t.element_size()
    for t in weights.values()
)

metadata = {
    "source": str(SRC),
    "compensated_down": str(COMPENSATED),
    "layers": 1,
    "tensors": len(weights),
    "parameters": params,
    "payload_mib": payload / 2**20,
    "down_bf16_rounding_error": rounding_error
}

(DST / "experiment_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print(json.dumps(metadata, indent=2))

print("S4 LAYER0 CHECKPOINT COMPLETE")

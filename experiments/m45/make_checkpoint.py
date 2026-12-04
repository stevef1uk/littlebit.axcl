import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_num_threads(8)

SRC = Path("checkpoints/Qwen2.5-Coder-0.5B-Instruct")
DST = Path("checkpoints/m45_qwen05b_rtn_int4")

GROUP = 128
VOCAB = 151936
LAYERS = 24

DST.mkdir(parents=True, exist_ok=True)

config = json.loads((SRC / "config.json").read_text())
assert config["num_hidden_layers"] == LAYERS
assert config["vocab_size"] == VOCAB
assert config["hidden_size"] == 896

with safe_open(
    str(SRC / "model.safetensors"),
    framework="pt",
    device="cpu"
) as f:
    index = {name: "model.safetensors" for name in f.keys()}

config["num_hidden_layers"] = LAYERS
config["max_window_layers"] = LAYERS
config["vocab_size"] = VOCAB
config["torch_dtype"] = "float16"



config["quantization_config"] = {
    "bits": 4,
    "group_size": GROUP,
    "desc_act": False,
    "sym": True,
    "quant_method": "gptq"
}

def load(name):
    with safe_open(
        str(SRC / index[name]),
        framework="pt",
        device="cpu"
    ) as f:
        return f.get_tensor(name)

def pack_last(x):
    x = x.to(torch.int64).contiguous()
    x = x.reshape(*x.shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    return ((x & 15) << shifts).sum(-1).to(torch.int32)

def quantize(w):
    n, k = w.shape
    assert k % GROUP == 0
    assert n % 8 == 0

    x = w.float().reshape(n, k // GROUP, GROUP)
    scales = (x.abs().amax(-1) / 7).clamp_min(1e-7)
    scales = scales.half()

    q = (
        torch.round(x / scales.float().unsqueeze(-1))
        .clamp(-8, 7)
        .to(torch.int32) + 8
    ).reshape(n, k)

    qweight = pack_last(q).T.contiguous()

    # Legacy GPTQ stores zero-point minus one.
    zeros = torch.full((k // GROUP, n), 7,
                       dtype=torch.int32)
    qzeros = pack_last(zeros)

    g_idx = torch.arange(k, dtype=torch.int32) // GROUP

    # Verify packed weight round-trip.
    shifts = torch.arange(8, dtype=torch.int64) * 4
    unpacked = (
        (qweight.T.to(torch.int64).unsqueeze(-1)
         >> shifts) & 15
    ).reshape(n, k)

    assert torch.equal(unpacked, q.to(torch.int64))

    return {
        "qweight": qweight,
        "qzeros": qzeros,
        "scales": scales.T.contiguous(),
        "g_idx": g_idx.contiguous()
    }

out = {}

for name in sorted(index):
    match = re.match(r"model\.layers\.(\d+)\.", name)

    if match:
        if int(match.group(1)) >= LAYERS:
            continue
    elif name not in (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight"
    ):
        continue

    w = load(name)

    if name in (
        "model.embed_tokens.weight",
        "lm_head.weight"
    ):
        w = w[:VOCAB]

    if match and w.ndim == 2 and name.endswith(".weight"):
        prefix = name[:-len(".weight")]

        for suffix, tensor in quantize(w).items():
            out[f"{prefix}.{suffix}"] = tensor

        print("INT4:", name, tuple(w.shape), flush=True)
    else:
        out[name] = w.half().contiguous()
        print("FP16:", name, tuple(w.shape), flush=True)

save_file(
    out,
    str(DST / "model.safetensors"),
    metadata={"format": "pt"}
)

(DST / "config.json").write_text(
    json.dumps(config, indent=2)
)


for name in (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
):
    if (SRC / name).exists():
        shutil.copy2(SRC / name, DST / name)

(DST / "QUANTIZATION.txt").write_text(
    "Full 24-layer model, full vocabulary. "
    "Groupwise RTN INT4 in legacy GPTQ format. "
    "Not calibrated GPTQ. Quality unverified."
)

print("Saved tensors:", len(out))
print("Checkpoint:", DST)
print("Bytes:", (DST / "model.safetensors").stat().st_size)
print("PASS: packed weight round-trip checks")

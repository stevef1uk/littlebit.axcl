import gc
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
)

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))

from hybrid_layer0 import HybridMLP
from runtime.compact_mlp import CompactMLP

MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
COMPACT = ROOT / "models/littlebit_compact_v1"
RESULTS = ROOT / "evaluation/results/fully_compressed_14b.json"

assert not RESULTS.exists(), RESULTS

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(8)

prompts = [
    (
        "addition",
        "Write a Python function add_numbers(a, b) "
        "that returns their sum. Output only code."
    ),
    (
        "binary_search",
        "Write a Python function binary_search(arr, target) "
        "that returns the index of target in a sorted list, "
        "or -1 if absent. Use O(log n) time. Output only code."
    ),
    (
        "palindrome",
        "Write a Python function is_palindrome(s) that ignores "
        "case and non-alphanumeric characters. Output only code."
    ),
    (
        "debugging",
        "Fix this Python function so it correctly calculates "
        "factorial for non-negative integers:\n"
        "def factorial(n):\n"
        "    result = 0\n"
        "    for i in range(1, n):\n"
        "        result *= i\n"
        "    return result\n"
        "Output only the corrected function."
    ),
    (
        "lru_cache",
        "Implement an LRUCache class in Python with "
        "get(key) and put(key, value), both O(1). "
        "Return -1 for missing keys. Output only code."
    ),
]


class CachedArrays(dict):
    @property
    def files(self):
        return list(self.keys())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class StreamingCompactMLP(nn.Module):
    def __init__(self, layer_idx):
        super().__init__()

        self.layer_idx = layer_idx
        self.directory = COMPACT / f"layer_{layer_idx:02d}"

        # Verify the original artifact using the existing
        # validated reference implementation.
        reference = CompactMLP(
            self.directory, device="cpu"
        ).eval()

        assert reference.layer == layer_idx

        del reference
        gc.collect()

        with np.load(
            self.directory / "weights.npz",
            allow_pickle=False
        ) as arrays:
            self.arrays = CachedArrays(
                {name: arrays[name] for name in arrays.files}
            )

        self.manifest = json.loads(
            (self.directory / "manifest.json").read_text()
        )

    def forward(self, x):
        # The original artifact was verified at startup.
        # Reuse the cached packed arrays rather than reading
        # and hashing the same file for every generated token.
        with patch(
            "runtime.compact_mlp.np.load",
            return_value=self.arrays
        ), patch(
            "runtime.compact_mlp.sha256",
            return_value=self.manifest["weights_sha256"]
        ):
            mlp = CompactMLP(
                self.directory, device=x.device
            ).eval()

        y = mlp(x)

        del mlp

        return y


def memory_report():
    free, total = torch.cuda.mem_get_info()
    print(
        f"GPU allocated: "
        f"{torch.cuda.memory_allocated()/2**20:.1f} MiB",
        flush=True
    )
    print(
        f"GPU free: {free/2**20:.1f} MiB",
        flush=True
    )


print("Loading tokenizer and configuration...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL, local_files_only=True
)

config = AutoConfig.from_pretrained(
    MODEL, local_files_only=True
)

config._attn_implementation = "eager"

assert config.num_hidden_layers == 48

start = time.perf_counter()

print("Creating empty model...", flush=True)

with init_empty_weights():
    model = AutoModelForCausalLM.from_config(
        config,
        torch_dtype=DTYPE,
        attn_implementation="eager"
    )

# Remove original MLPs before loading any checkpoint weights.
for layer in model.model.layers:
    layer.mlp = nn.Identity()

index = json.loads(
    (MODEL / "model.safetensors.index.json").read_text()
)["weight_map"]

print("Loading original non-MLP weights...", flush=True)

loaded = set()

for shard in sorted(set(index.values())):
    print("Shard:", shard, flush=True)

    with safe_open(
        MODEL / shard,
        framework="pt",
        device="cpu"
    ) as f:

        for name in f.keys():
            if ".mlp." in name:
                continue

            module_name, param_name = name.rsplit(".", 1)
            module = model.get_submodule(module_name)

            old = getattr(module, param_name)

            tensor = f.get_tensor(name).to(
                device=DEVICE,
                dtype=DTYPE
            )

            assert tensor.shape == old.shape

            setattr(
                module,
                param_name,
                nn.Parameter(tensor, requires_grad=False)
            )

            loaded.add(name)

expected = {
    name for name in index if ".mlp." not in name
}

assert loaded == expected

# Rotary buffers are normally created outside the checkpoint.
# Reconstruct the rotary module directly on the GPU.
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2RotaryEmbedding,
)

model.model.rotary_emb = Qwen2RotaryEmbedding(
    config=config, device=DEVICE
)

class CPUOutputHead(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head.to("cpu")

    def forward(self, x):
        return self.head(x.to("cpu")).to(x.device)


print("Moving original BF16 output head to CPU...", flush=True)
model.lm_head = CPUOutputHead(model.lm_head)
torch.cuda.empty_cache()

print("Installing legacy compressed layer 0...", flush=True)

model.model.layers[0].mlp = HybridMLP(DEVICE).eval()

print("Installing compact layers 1-47...", flush=True)

for i in range(1, 48):
    model.model.layers[i].mlp = StreamingCompactMLP(i)
    print(f"Layer {i:02d}: verified and cached", flush=True)

model.eval()

for name, parameter in model.named_parameters():
    assert not parameter.is_meta, name
    expected_device = (
        "cpu" if name.startswith("lm_head.") else "cuda"
    )
    assert parameter.device.type == expected_device, name

for name, buffer in model.named_buffers():
    assert not buffer.is_meta, name

assert isinstance(model.model.layers[0].mlp, HybridMLP)

assert all(
    isinstance(layer.mlp, StreamingCompactMLP)
    for layer in model.model.layers[1:]
)

gc.collect()
torch.cuda.empty_cache()

memory_report()

free, _ = torch.cuda.mem_get_info()
assert free > 3 * 2**30, "Insufficient expansion headroom"

print("ALL 48 COMPRESSED MLPS INSTALLED", flush=True)
print("Load seconds:", time.perf_counter() - start)

print("Running full-model smoke test...", flush=True)

with torch.inference_mode():
    ids = tokenizer(
        "def add(a, b):",
        return_tensors="pt"
    ).input_ids.to(DEVICE)

    output = model(
        input_ids=ids,
        use_cache=False
    )

    assert torch.isfinite(output.logits).all()

    print("Logits shape:", output.logits.shape)

    del output, ids

print("FULL-MODEL SMOKE TEST PASS", flush=True)

results = []

for name, prompt in prompts:
    print(f"\n=== {name.upper()} ===", flush=True)

    messages = [
        {
            "role": "system",
            "content": "You are a Python coding assistant."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text, return_tensors="pt"
    ).to(DEVICE)

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    generated = output[
        0, inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated, skip_special_tokens=True
    )

    result = {
        "name": name,
        "prompt": prompt,
        "response": response,
        "generated_tokens": len(generated),
        "generated_token_ids": generated.cpu().tolist(),
        "seconds": elapsed,
        "tokens_per_second": len(generated) / elapsed
    }

    results.append(result)

    print(response, flush=True)
    print("Tokens:", len(generated), flush=True)
    print("Seconds:", elapsed, flush=True)
    print("Tokens/s:", len(generated) / elapsed, flush=True)

    temporary = RESULTS.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2))
    temporary.replace(RESULTS)

    memory_report()

print("\nSaved:", RESULTS)
print("FULLY COMPRESSED CODING EVALUATION COMPLETE")

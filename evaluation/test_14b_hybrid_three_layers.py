import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/workspace")
MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
RESULTS = ROOT / "evaluation/results/hybrid_three_layers_14b.json"

assert not RESULTS.exists(), RESULTS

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

print("Loading tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    local_files_only=True
)

print("Loading original BF16 14B model...", flush=True)

start = time.perf_counter()

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_memory={0: "8GiB", "cpu": "23GiB"},
    low_cpu_mem_usage=True,
    local_files_only=True,
    attn_implementation="eager"
)

model.eval()

from hybrid_layer0 import install_hybrid
model = install_hybrid(model)

sys.path.insert(0, str(ROOT))

from runtime.compact_mlp import CompactMLP

for layer_idx, joint_step, down_step in [
    (1, 2000, 900),
    (2, 1800, 1000)
]:
    layer = model.model.layers[layer_idx]
    device = layer.mlp.gate_proj.weight.device

    assert device.type == "cuda", device

    artifact = (
        ROOT / "models/littlebit_compact_v1"
        / f"layer_{layer_idx:02d}"
    )

    print(f"Replacing layer {layer_idx} MLP")
    print("Artifact:", artifact)
    print("Execution device:", device)

    del layer.mlp
    torch.cuda.empty_cache()

    layer.mlp = CompactMLP(artifact).eval()

    assert layer.mlp.layer == layer_idx
    assert layer.mlp.joint_step == joint_step
    assert layer.mlp.down_step == down_step

    with torch.inference_mode():
        x = torch.randn(
            1, 8, 5120,
            device=device,
            dtype=torch.bfloat16
        )

        y = layer.mlp(x)

        assert y.shape == x.shape
        assert y.dtype == x.dtype
        assert y.device == x.device
        assert torch.isfinite(y).all()

        del x, y

    print(f"Layer {layer_idx} compact MLP: PASS")

    torch.cuda.empty_cache()

    print(
        "GPU allocated MiB:",
        torch.cuda.memory_allocated() / 2**20
    )

free, total = torch.cuda.mem_get_info()

print("GPU free MiB:", free / 2**20)
print("GPU total MiB:", total / 2**20)

assert free > 512 * 2**20, (
    "Insufficient generation headroom"
)

assert isinstance(model.model.layers[1].mlp, CompactMLP)
assert isinstance(model.model.layers[2].mlp, CompactMLP)

print("THREE-LAYER INSTALLATION PASS")
model.eval()


print("Load seconds:", time.perf_counter() - start)
print("Device map:", model.hf_device_map)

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
        text,
        return_tensors="pt"
    ).to(model.get_input_embeddings().weight.device)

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

    generated = output[0, inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True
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
    print("Tokens:", len(generated))
    print("Seconds:", elapsed)
    print("Tokens/s:", len(generated) / elapsed)

    RESULTS.write_text(json.dumps(results, indent=2))

print("\nSaved:", RESULTS)
print("THREE-LAYER CODING EVALUATION COMPLETE")

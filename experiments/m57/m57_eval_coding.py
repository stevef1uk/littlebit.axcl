import gzip
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path("/workspace")
MODEL_DIR = ROOT_DIR / "checkpoints/Qwen2.5-Coder-14B-Instruct"
HUMANEVAL_GZ = ROOT_DIR / "evaluation/datasets/HumanEval.jsonl.gz"
OUT_DIR = ROOT_DIR / "experiments/m57"
CKPT_DIR = OUT_DIR / "checkpoints"

torch.manual_seed(2029)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(8)

CANONICAL_PROMPTS = [
    (
        "addition",
        "Write a Python function add_numbers(a, b) that returns their sum. Output only code.",
        "assert add_numbers(2, 3) == 5\nassert add_numbers(-1, 1) == 0\n",
    ),
    (
        "binary_search",
        "Write a Python function binary_search(arr, target) that returns the index of target in a sorted list, or -1 if absent. Use O(log n) time. Output only code.",
        "assert binary_search([1, 3, 5, 7, 9], 5) == 2\nassert binary_search([1, 3, 5, 7, 9], 4) == -1\nassert binary_search([], 1) == -1\n",
    ),
    (
        "palindrome",
        "Write a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Output only code.",
        "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\n",
    ),
    (
        "debugging",
        "Fix this Python function so it correctly calculates factorial for non-negative integers:\n"
        "def factorial(n):\n"
        "    result = 0\n"
        "    for i in range(1, n):\n"
        "        result *= i\n"
        "    return result\n"
        "Output only the corrected function.",
        "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\n",
    ),
    (
        "lru_cache",
        "Implement an LRUCache class in Python with get(key) and put(key, value), both O(1). Return -1 for missing keys. Output only code.",
        "c = LRUCache(2)\nc.put(1, 1)\nc.put(2, 2)\nassert c.get(1) == 1\nc.put(3, 3)\nassert c.get(2) == -1\nc.put(4, 4)\nassert c.get(1) == -1\nassert c.get(3) == 3\nassert c.get(4) == 4\n",
    ),
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1)
    return text


def run_python_check(code: str, timeout: int = 5) -> bool:
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return res.returncode == 0
    except Exception:
        return False


def trim_humaneval_completion(completion: str) -> str:
    lines = completion.splitlines()
    kept = []
    for line in lines:
        if kept and line and not line[0].isspace() and not line.startswith("#"):
            break
        kept.append(line)
    return "\n".join(kept) + "\n"


def load_humaneval_subset(n: int = 10):
    problems = [json.loads(line) for line in gzip.decompress(HUMANEVAL_GZ.read_bytes()).splitlines()]
    problems.sort(key=lambda p: p["task_id"])
    sampled = random.Random(2029).sample(problems, 50)
    return sampled[:n]


@torch.inference_mode()
def evaluate_model(model, tokenizer, he_problems, label: str):
    t0 = time.perf_counter()
    canonical_res = []
    for name, prompt, test_code in CANONICAL_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        code = extract_code(gen)
        passed = run_python_check(code + "\n" + test_code)
        canonical_res.append({"name": name, "passed": passed, "output_chars": len(gen)})
        print(f"  [{label}] canonical {name}: {'PASS' if passed else 'FAIL'}", flush=True)

    he_res = []
    for prob in he_problems:
        inputs = tokenizer(prob["prompt"], return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        comp = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        comp = trim_humaneval_completion(comp)
        full_prog = prob["prompt"] + comp + "\n" + prob["test"] + f"\ncheck({prob['entry_point']})\n"
        passed = run_python_check(full_prog)
        he_res.append({"task_id": prob["task_id"], "passed": passed})
        print(f"  [{label}] {prob['task_id']}: {'PASS' if passed else 'FAIL'}", flush=True)

    elapsed = time.perf_counter() - t0
    return {
        "label": label,
        "elapsed_seconds": elapsed,
        "canonical_passed": sum(1 for r in canonical_res if r["passed"]),
        "canonical_total": len(canonical_res),
        "canonical_details": canonical_res,
        "humaneval_passed": sum(1 for r in he_res if r["passed"]),
        "humaneval_total": len(he_res),
        "humaneval_details": he_res,
    }


def replace_l20_l21_with_block(model, state_dict_path: Path):
    layers = list(model.model.layers)
    # Keep layer 20 module slot, drop layer 21, and load state_dict into slot 20
    rep = layers[20]
    dev = next(rep.parameters()).device
    dt = next(rep.parameters()).dtype
    sd = torch.load(state_dict_path, map_location="cpu", weights_only=True)
    rep.load_state_dict({k: v.to(device=dev, dtype=dt) for k, v in sd.items()}, strict=True)

    if len(layers) == 48:
        new_layers = torch.nn.ModuleList(layers[:20] + [rep] + layers[22:])
        for idx, lyr in enumerate(new_layers):
            lyr.self_attn.layer_idx = idx
        model.model.layers = new_layers
        model.config.num_hidden_layers = 47


def setup_split_device(model):
    # Move layers 0..16 to GPU (~9.5 GiB) and keep embed_tokens + layers 17..47 + norm + lm_head on CPU
    for i in range(17):
        model.model.layers[i].to("cuda:0")
    model.model.rotary_emb.to("cpu")

    def to_cuda(module, args):
        # args is (hidden_states, ...) or kwargs
        return tuple(a.to("cuda:0") if isinstance(a, torch.Tensor) else a for a in args)

    def to_cpu(module, args, output):
        if isinstance(output, tuple):
            return tuple(o.to("cpu") if isinstance(o, torch.Tensor) else o for o in output)
        return output.to("cpu")

    def to_cuda_hook(mod, args, kwargs):
        def mv(x):
            if isinstance(x, torch.Tensor):
                return x.to("cuda:0")
            if isinstance(x, tuple):
                return tuple(mv(y) for y in x)
            return x
        return tuple(mv(a) for a in args), {k: mv(v) for k, v in kwargs.items()}

    hooks = []
    for i in range(17):
        hooks.append(model.model.layers[i].register_forward_pre_hook(to_cuda_hook, with_kwargs=True))
    hooks.append(model.model.layers[16].register_forward_hook(to_cpu))
    return hooks


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    print("Loading 14B teacher model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
    )
    model.eval()
    setup_split_device(model)

    he_problems = load_humaneval_subset(5)
    results = {}

    results["teacher_48L"] = evaluate_model(model, tokenizer, he_problems, "teacher_48L")

    replace_l20_l21_with_block(model, CKPT_DIR / "baseline_layer21_init.pt")
    results["baseline_l21_init_47L"] = evaluate_model(model, tokenizer, he_problems, "baseline_l21_init_47L")

    replace_l20_l21_with_block(model, CKPT_DIR / "best_validation.pt")
    results["trained_47L"] = evaluate_model(model, tokenizer, he_problems, "trained_47L")

    (OUT_DIR / "coding_eval.json").write_text(json.dumps(results, indent=2))
    print("Saved coding_eval.json", flush=True)


if __name__ == "__main__":
    main()

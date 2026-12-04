import json
import hashlib
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

draft = Path("checkpoints/Qwen2.5-Coder-0.5B-Instruct")
target = Path("checkpoints/Qwen2.5-Coder-7B-Instruct")

for name in ("tokenizer.json", "tokenizer_config.json"):
    assert hashlib.sha256((draft/name).read_bytes()).digest() == \
           hashlib.sha256((target/name).read_bytes()).digest(), name

trace = json.loads(Path(
    "benchmarks/qwen7b_speculative_trace_csv.json"
).read_text())

tok = AutoTokenizer.from_pretrained(
    draft, local_files_only=True
)

text = tok.apply_chat_template(
    [
        {"role": "system",
         "content": "You are a Python coding assistant."},
        {"role": "user", "content": trace["prompt"]},
    ],
    tokenize=False,
    add_generation_prompt=True,
)

prefix = tok.encode(text, add_special_tokens=False)
truth = trace["token_ids"]

assert len(prefix) == trace["prompt_tokens"]

print("Prompt tokens:", len(prefix), flush=True)
print("Target tokens:", len(truth), flush=True)
print("Loading 0.5B draft...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    draft,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    attn_implementation="eager",
).eval().to("cuda")

assert max(prefix + truth) < model.config.vocab_size

ids = torch.tensor(
    [prefix + truth[:-1]], device="cuda"
)

with torch.inference_mode():
    predictions = model(
        ids, use_cache=False
    ).logits[0, len(prefix)-1:].argmax(-1).cpu().tolist()

assert len(predictions) == len(truth)
matches = [a == b for a,b in zip(predictions, truth)]

agreement = sum(matches)/len(matches)
print(f"Draft top-1 agreement: {agreement:.2%}")

results = []

for k in (1, 2, 3):
    i = 1
    cycles = 0
    accepted = 0
    histogram = [0]*(k+1)

    while i < len(truth):
        n = 0
        while n < k and i+n < len(truth) and matches[i+n]:
            n += 1
        histogram[n] += 1
        accepted += n
        i += min(n+1, len(truth)-i)
        cycles += 1

    mean = (len(truth)-1)/cycles

    result = {
        "draft_width": k,
        "cycles": cycles,
        "accepted": accepted,
        "histogram": histogram,
        "tokens_per_cycle": mean,
        "projected_tps_245ms": mean/0.245,
        "budget_ms_8tps": 1000*mean/8,
        "budget_ms_10tps": 1000*mean/10,
    }

    results.append(result)
    print(json.dumps(result, indent=2))

Path("experiments/m30/draft_acceptance.json").write_text(
    json.dumps({
        "trace": trace["run"],
        "prompt_ids": prefix,
        "target_ids": truth,
        "draft_predictions": predictions,
        "matches": matches,
        "top1_agreement": agreement,
        "results": results,
    }, indent=2)
)

print("M30 COMPLETE")

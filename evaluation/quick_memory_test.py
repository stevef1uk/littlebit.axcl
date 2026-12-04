import sys
import time
import resource
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

mode = sys.argv[1]
path = "checkpoints/Qwen2.5-Coder-14B-Instruct"

torch.manual_seed(42)
torch.set_num_threads(8)
torch.cuda.reset_peak_memory_stats()

tokenizer = AutoTokenizer.from_pretrained(
    path, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_memory={0: "10GiB", "cpu": "23GiB"},
    low_cpu_mem_usage=True,
    local_files_only=True,
    attn_implementation="eager"
)

if mode == "hybrid":
    from hybrid_layer0 import install_hybrid
    install_hybrid(model)

model.eval()

print("Model:", mode)
print("Loaded GPU MiB:",
      torch.cuda.memory_allocated()/2**20)

messages = [
    {"role": "system",
     "content": "You are a Python coding assistant."},
    {"role": "user",
     "content": "Write a Python function add_numbers(a, b) that returns their sum. Return only code."}
]

prompt = tokenizer.apply_chat_template(
    messages, tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt, return_tensors="pt"
).to(model.get_input_embeddings().weight.device)

torch.cuda.synchronize()
start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        use_cache=True
    )

torch.cuda.synchronize()
elapsed = time.perf_counter() - start
tokens = output[0, inputs["input_ids"].shape[1]:]

print(tokenizer.decode(tokens, skip_special_tokens=True))
print("\n=== RESULTS ===")
print("Model:", mode)
print("Generated tokens:", len(tokens))
print("Seconds:", round(elapsed, 3))
print("Tokens/sec:", round(len(tokens)/elapsed, 3))
print("Peak GPU allocated MiB:",
      round(torch.cuda.max_memory_allocated()/2**20, 2))
print("Peak GPU reserved MiB:",
      round(torch.cuda.max_memory_reserved()/2**20, 2))
print("Peak process RAM MiB:",
      round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2))

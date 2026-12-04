import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    Qwen2MLP,
)

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
DEVICE = "cuda"
DTYPE = torch.bfloat16


class TensorLoader:

    def __init__(self, root):
        self.root = root

        with open(root / "model.safetensors.index.json") as f:
            self.weight_map = json.load(f)["weight_map"]

    def get(self, name):
        shard = self.root / self.weight_map[name]

        with safe_open(
            str(shard), framework="pt", device="cpu"
        ) as f:
            return f.get_tensor(name)

    def load_module(self, module, prefix):
        state = {
            name: self.get(prefix + "." + name)
            for name in module.state_dict()
        }

        module.load_state_dict(state, strict=True)
        return module.to(DEVICE, DTYPE).eval()


class ActivationExtractor:

    def __init__(self, layer_idx=0):

        self.layer_idx = layer_idx

        self.config = AutoConfig.from_pretrained(
            ROOT, local_files_only=True
        )

        self.config._attn_implementation = "eager"

        if not 0 <= layer_idx < self.config.num_hidden_layers:
            raise ValueError("Invalid transformer layer index")

        self.tokenizer = AutoTokenizer.from_pretrained(
            ROOT, local_files_only=True
        )

        loader = TensorLoader(ROOT)

        self.embedding = loader.get(
            "model.embed_tokens.weight"
        ).to(DEVICE, DTYPE)

        self.rope = Qwen2RotaryEmbedding(
            self.config, device=DEVICE
        ).eval()

        self.layers = []

        for i in range(layer_idx + 1):

            print(f"Loading teacher layer {i}", flush=True)

            prefix = f"model.layers.{i}"

            attention = loader.load_module(
                Qwen2Attention(self.config, layer_idx=i),
                prefix + ".self_attn"
            )

            input_norm = loader.load_module(
                Qwen2RMSNorm(
                    self.config.hidden_size,
                    eps=self.config.rms_norm_eps
                ),
                prefix + ".input_layernorm"
            )

            post_norm = loader.load_module(
                Qwen2RMSNorm(
                    self.config.hidden_size,
                    eps=self.config.rms_norm_eps
                ),
                prefix + ".post_attention_layernorm"
            )

            mlp = None

            if i < layer_idx:
                mlp = loader.load_module(
                    Qwen2MLP(self.config),
                    prefix + ".mlp"
                )

            self.layers.append({
                "attention": attention,
                "input_norm": input_norm,
                "post_norm": post_norm,
                "mlp": mlp,
            })

        print(
            "Allocated GPU MiB:",
            torch.cuda.memory_allocated() / 2**20,
            flush=True
        )

    @torch.inference_mode()
    def extract(self, token_ids):

        ids = torch.as_tensor(
            token_ids,
            dtype=torch.long,
            device=DEVICE
        ).reshape(1, -1)

        length = ids.shape[1]

        hidden = F.embedding(ids, self.embedding)

        positions = torch.arange(
            length, device=DEVICE
        ).unsqueeze(0)

        position_embeddings = self.rope(
            hidden, positions
        )

        mask = torch.full(
            (length, length),
            torch.finfo(DTYPE).min,
            device=DEVICE,
            dtype=DTYPE
        )

        mask = torch.triu(mask, diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0)

        for i, layer in enumerate(self.layers):

            residual = hidden

            normalized = layer["input_norm"](hidden)

            attention_output = layer["attention"](
                hidden_states=normalized,
                position_embeddings=position_embeddings,
                attention_mask=mask,
                past_key_value=None,
                cache_position=positions[0]
            )[0]

            hidden = residual + attention_output

            activations = layer["post_norm"](hidden)

            if i == self.layer_idx:
                return activations.squeeze(0).float().cpu()

            hidden = hidden + layer["mlp"](activations)

        raise RuntimeError("Target layer not reached")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--layer", type=int, default=1)

    args = parser.parse_args()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    extractor = ActivationExtractor(args.layer)

    print("Load seconds:", time.perf_counter() - start)

    code = """
def fibonacci(n):
    a, b = 0, 1
    result = []
    for _ in range(n):
        result.append(a)
        a, b = b, a + b
    return result

print(fibonacci(20))
"""

    ids = extractor.tokenizer(
        code, add_special_tokens=False
    )["input_ids"]

    start = time.perf_counter()

    x = extractor.extract(ids)

    print("\n=== ACTIVATION STATISTICS ===")
    print("Layer:", args.layer)
    print("Tokens:", len(ids))
    print("Shape:", tuple(x.shape))
    print("Dtype:", x.dtype)
    print("Min:", x.min().item())
    print("Max:", x.max().item())
    print("Mean:", x.mean().item())
    print("Std:", x.std().item())
    print("RMS:", x.square().mean().sqrt().item())
    print("Extraction seconds:", time.perf_counter() - start)
    print("Peak GPU MiB:",
          torch.cuda.max_memory_allocated() / 2**20)

    assert x.shape == (
        len(ids), extractor.config.hidden_size
    )

    assert torch.isfinite(x).all()

    out = Path(
        f"training/activations/layer_{args.layer:02d}"
    )

    out.mkdir(parents=True, exist_ok=True)

    torch.save(x, out / "smoke_test.pt")

    print("\nACTIVATION EXTRACTION PASS")


if __name__ == "__main__":
    main()

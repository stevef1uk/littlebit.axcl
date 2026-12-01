import json
import time
import torch
import torch.nn.functional as F

from pathlib import Path
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

DEVICE = "cuda"
DTYPE = torch.bfloat16

ROOT = Path(
    "checkpoints/Qwen2.5-Coder-14B-Instruct"
)

class ActivationExtractor:

    def __init__(self):
        self.config = AutoConfig.from_pretrained(
            ROOT, local_files_only=True
        )

        self.config._attn_implementation = "eager"

        self.tokenizer = AutoTokenizer.from_pretrained(
            ROOT, local_files_only=True
        )

        self.attention = Qwen2Attention(
            self.config, layer_idx=0
        ).to(DEVICE, DTYPE).eval()

        self.input_norm = Qwen2RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps
        ).to(DEVICE, DTYPE).eval()

        self.post_norm = Qwen2RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps
        ).to(DEVICE, DTYPE).eval()

        self.rope = Qwen2RotaryEmbedding(
            self.config, device=DEVICE
        ).eval()

        shard = ROOT / (
            "model-00001-of-00006.safetensors"
        )

        print("Loading original pretrained tensors")

        with safe_open(
            str(shard), framework="pt", device="cpu"
        ) as f:

            self.embedding = f.get_tensor(
                "model.embed_tokens.weight"
            ).to(DEVICE, DTYPE)

            state = {
                name: f.get_tensor(
                    "model.layers.0.self_attn." + name
                )
                for name in self.attention.state_dict()
            }

            self.attention.load_state_dict(
                state, strict=True
            )

            self.input_norm.load_state_dict({
                "weight": f.get_tensor(
                    "model.layers.0.input_layernorm.weight"
                )
            })

            self.post_norm.load_state_dict({
                "weight": f.get_tensor(
                    "model.layers.0.post_attention_layernorm.weight"
                )
            })

        print("Pretrained tensors loaded")

    @torch.inference_mode()
    def extract(self, token_ids):

        ids = torch.as_tensor(
            token_ids,
            dtype=torch.long,
            device=DEVICE
        ).reshape(1,-1)

        length = ids.shape[1]

        hidden = F.embedding(ids, self.embedding)

        residual = hidden
        hidden = self.input_norm(hidden)

        positions = torch.arange(
            length, device=DEVICE
        ).unsqueeze(0)

        position_embeddings = self.rope(
            hidden, positions
        )

        mask = torch.full(
            (length,length),
            torch.finfo(DTYPE).min,
            device=DEVICE,
            dtype=DTYPE
        )

        mask = torch.triu(mask, diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0)

        attention_output = self.attention(
            hidden_states=hidden,
            position_embeddings=position_embeddings,
            attention_mask=mask,
            past_key_value=None,
            cache_position=positions[0]
        )[0]

        hidden = residual + attention_output
        activations = self.post_norm(hidden)

        return activations.squeeze(0).float().cpu()


if __name__ == "__main__":

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    extractor = ActivationExtractor()

    print("Load seconds:", time.perf_counter()-start)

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
    elapsed = time.perf_counter()-start

    print("\n=== ACTIVATION STATISTICS ===")
    print("Tokens:", len(ids))
    print("Shape:", tuple(x.shape))
    print("Dtype:", x.dtype)
    print("Min:", x.min().item())
    print("Max:", x.max().item())
    print("Mean:", x.mean().item())
    print("Std:", x.std().item())
    print("RMS:", x.square().mean().sqrt().item())

    print("Absolute percentiles:",
          torch.quantile(
              x.abs().flatten(),
              torch.tensor([0.5,0.95,0.99,0.999])
          ).tolist())

    print("Extraction seconds:", elapsed)

    print("Peak GPU MiB:",
          torch.cuda.max_memory_allocated()/2**20)

    assert x.shape == (len(ids),5120)
    assert torch.isfinite(x).all()

    torch.save(
        x,
        "training/activations/smoke_test.pt"
    )

    print("\nACTIVATION EXTRACTION PASS")

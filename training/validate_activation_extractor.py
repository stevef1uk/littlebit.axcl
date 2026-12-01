import torch
from safetensors import safe_open

from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
)

from extract_coding_activations import (
    ActivationExtractor,
    ROOT,
    DEVICE,
    DTYPE,
)

extractor = ActivationExtractor()

print("\nLoading complete original decoder layer")

layer = Qwen2DecoderLayer(
    extractor.config,
    layer_idx=0
).to(DEVICE, DTYPE).eval()

shard = ROOT / "model-00001-of-00006.safetensors"

with safe_open(
    str(shard), framework="pt", device="cpu"
) as f:
    state = {
        name: f.get_tensor("model.layers.0." + name)
        for name in layer.state_dict()
    }

    layer.load_state_dict(state, strict=True)

del state

captured = []

def capture(module, args):
    captured.append(
        args[0].detach().squeeze(0).float().cpu()
    )

hook = layer.mlp.gate_proj.register_forward_pre_hook(
    capture
)

samples = [
    "def add(a, b):\n    return a + b\n",
    "int main() { return 0; }",
    "function square(x) { return x * x; }",
    """
class Stack:
    def __init__(self):
        self.items = []

    def push(self, value):
        self.items.append(value)

    def pop(self):
        return self.items.pop()
""",
]

with torch.inference_mode():

    for i, code in enumerate(samples):

        ids = extractor.tokenizer(
            code, add_special_tokens=False
        )["input_ids"]

        actual = extractor.extract(ids)

        tokens = torch.tensor(
            [ids], device=DEVICE
        )

        hidden = torch.nn.functional.embedding(
            tokens, extractor.embedding
        )

        length = tokens.shape[1]

        positions = torch.arange(
            length, device=DEVICE
        ).unsqueeze(0)

        mask = torch.full(
            (length,length),
            torch.finfo(DTYPE).min,
            device=DEVICE,
            dtype=DTYPE
        )

        mask = torch.triu(
            mask, diagonal=1
        )[None,None,:,:]

        captured.clear()

        layer(
            hidden_states=hidden,
            attention_mask=mask,
            position_ids=positions,
            position_embeddings=extractor.rope(
                hidden, positions
            ),
            cache_position=positions[0],
            use_cache=False,
            output_attentions=False
        )

        assert len(captured) == 1

        expected = captured[0]

        difference = actual - expected

        relative = (
            difference.norm() / expected.norm()
        ).item()

        maximum = difference.abs().max().item()

        exact = torch.equal(actual, expected)

        print(f"\nSample {i+1}")
        print("Tokens:", length)
        print("Relative error:", relative)
        print("Maximum absolute error:", maximum)
        print("Bit-exact:", exact)

        assert relative < 1e-5

hook.remove()

print("\nPeak GPU MiB:",
      torch.cuda.max_memory_allocated()/2**20)

print("\nEXTRACTOR VALIDATION PASS")

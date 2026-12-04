import argparse
import gc
import torch
import torch.nn.functional as F

from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
)

from extract_layer_activations import (
    ActivationExtractor,
    TensorLoader,
    ROOT,
    DEVICE,
    DTYPE,
)

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, default=1)
args = parser.parse_args()

extractor = ActivationExtractor(args.layer)

code = """
def binary_search(values, target):
    low = 0
    high = len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
"""

ids = extractor.tokenizer(
    code, add_special_tokens=False
)["input_ids"]

actual = extractor.extract(ids)

config = extractor.config
embedding = extractor.embedding
rope = extractor.rope

del extractor
gc.collect()
torch.cuda.empty_cache()

loader = TensorLoader(ROOT)
captured = []

def capture_mlp_input(module, inputs):
    captured.append(
        inputs[0].squeeze(0).float().cpu().clone()
    )

with torch.inference_mode():

    tokens = torch.tensor(
        ids, device=DEVICE
    ).reshape(1, -1)

    hidden = F.embedding(tokens, embedding)

    length = tokens.shape[1]

    positions = torch.arange(
        length, device=DEVICE
    ).unsqueeze(0)

    position_embeddings = rope(hidden, positions)

    mask = torch.full(
        (length, length),
        torch.finfo(DTYPE).min,
        device=DEVICE,
        dtype=DTYPE
    )

    mask = torch.triu(
        mask, diagonal=1
    )[None, None, :, :]

    for i in range(args.layer + 1):

        print(f"Reference decoder layer {i}")

        layer = loader.load_module(
            Qwen2DecoderLayer(config, layer_idx=i),
            f"model.layers.{i}"
        )

        hook = None

        if i == args.layer:
            hook = layer.mlp.register_forward_pre_hook(
                capture_mlp_input
            )

        hidden = layer(
            hidden_states=hidden,
            attention_mask=mask,
            position_ids=positions,
            past_key_value=None,
            use_cache=False,
            cache_position=positions[0],
            position_embeddings=position_embeddings
        )[0]

        if hook is not None:
            hook.remove()

        del layer
        gc.collect()
        torch.cuda.empty_cache()

assert len(captured) == 1

reference = captured[0]
error = actual - reference

print("\n=== INDEPENDENT VALIDATION ===")
print("Layer:", args.layer)
print("Tokens:", len(ids))
print("Reference shape:", tuple(reference.shape))
print("Actual shape:", tuple(actual.shape))
print("Exact equality:", torch.equal(actual, reference))
print("Maximum absolute error:", error.abs().max().item())
print("Relative RMSE:",
      (error.square().mean() /
       reference.square().mean()).sqrt().item())

print("Cosine similarity:",
      F.cosine_similarity(
          actual.flatten(),
          reference.flatten(),
          dim=0
      ).item())

torch.testing.assert_close(
    actual, reference, rtol=0, atol=0
)

print("\nINDEPENDENT VALIDATION PASS")

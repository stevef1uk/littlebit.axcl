import sys
import json
import hashlib
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from extract_layer_activations import (
    ActivationExtractor,
    TensorLoader,
    Qwen2MLP,
    ROOT,
    DEVICE,
    DTYPE
)

from compressed_mlp import CompressedMLP

sys.path.insert(0, "/workspace/evaluation")

from hybrid_layer0 import HybridMLP

torch.backends.cuda.matmul.allow_tf32 = False

SOURCE = Path(
    "training/activations/real_coding_v1"
)

LAYER1_DATA = Path(
    "training/activations/layer_01/real_coding_v1"
)

OUT = Path(
    "training/evaluation/progressive_two_layers_heldout_v1"
)

if OUT.exists():
    raise FileExistsError(OUT)

start = time.perf_counter()

torch.cuda.reset_peak_memory_stats()

print("=== LOADING TRANSFORMER ===")

extractor = ActivationExtractor(1)

loader = TensorLoader(ROOT)

# The extractor normally stops before layer-one MLP.
# Load that MLP to obtain complete block outputs.

extractor.layers[1]["mlp"] = loader.load_module(
    Qwen2MLP(extractor.config),
    "model.layers.1.mlp"
)

print("\n=== LOADING COMPRESSED MLPS ===")

compressed0 = HybridMLP(DEVICE).eval()
compressed1 = CompressedMLP(1).eval()

from compressed_mlp import grouped_quantize

progressive_checkpoint = torch.load(
    "training/checkpoints/layer_01/"
    "down_proj_progressive_v1/best.pt",
    map_location="cpu",
    weights_only=True
)

assert progressive_checkpoint["step"] == 1000

assert progressive_checkpoint["projection"] == (
    "model.layers.1.mlp.down_proj.weight"
)

progressive_weight = grouped_quantize(
    progressive_checkpoint["student"]["weight"]
    .to(DEVICE).float(),
    4, 32
)

del progressive_checkpoint

print("Loaded progressive INT4 G32 step 1000")


assert compressed1.joint_step == 2000
assert compressed1.down_step == 900

print(
    "Allocated GPU MiB:",
    torch.cuda.memory_allocated() / 2**20
)


class Accumulator:

    def __init__(self):
        self.error = 0.0
        self.energy = 0.0
        self.cosine = 0.0
        self.count = 0
        self.tokens = []

    def add(self, pred, ref):

        assert pred.shape == ref.shape

        pred = pred.reshape(-1, 5120).float()
        ref = ref.reshape(-1, 5120).float()

        assert torch.isfinite(pred).all()
        assert torch.isfinite(ref).all()

        diff = pred - ref

        self.error += diff.square().sum().item()
        self.energy += ref.square().sum().item()

        self.cosine += F.cosine_similarity(
            pred, ref, dim=-1
        ).sum().item()

        self.count += len(ref)

        self.tokens.append((
            diff.norm(dim=-1)
            / ref.norm(dim=-1).clamp_min(1e-12)
        ).cpu())

    def result(self):

        t = torch.cat(self.tokens)

        return {
            "relative_error": (
                self.error / max(self.energy, 1e-24)
            )**0.5,

            "mean_cosine":
                self.cosine / self.count,

            "mean_token_error":
                t.mean().item(),

            "median_token_error":
                t.median().item(),

            "p95_token_error":
                torch.quantile(t, 0.95).item(),

            "p99_token_error":
                torch.quantile(t, 0.99).item(),

            "worst_token_error":
                t.max().item(),

            "tokens": self.count
        }


@torch.inference_mode()
def execute(token_ids, use_compressed0, use_compressed1):

    ids = torch.as_tensor(
        token_ids,
        dtype=torch.long,
        device=DEVICE
    ).reshape(1, -1)

    length = ids.shape[1]

    hidden = F.embedding(
        ids, extractor.embedding
    )

    positions = torch.arange(
        length, device=DEVICE
    ).unsqueeze(0)

    position_embeddings = extractor.rope(
        hidden, positions
    )

    mask = torch.full(
        (length, length),
        torch.finfo(DTYPE).min,
        device=DEVICE,
        dtype=DTYPE
    )

    mask = torch.triu(
        mask, diagonal=1
    ).unsqueeze(0).unsqueeze(0)

    outputs = {}

    for i, layer in enumerate(extractor.layers):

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

        outputs[f"layer{i}_pre_mlp_residual"] = hidden

        activations = layer["post_norm"](hidden)

        outputs[f"layer{i}_mlp_input"] = activations

        if i == 0 and use_compressed0:
            mlp_output = compressed0(activations)

        elif i == 1 and use_compressed1:
            if use_compressed1 == "progressive":

                h = compressed1.student_hidden(
                    activations
                )

                mlp_output = (
                    h @ progressive_weight.T
                ).to(activations.dtype)

            else:

                mlp_output = compressed1(activations)

        else:
            mlp_output = layer["mlp"](activations)

        outputs[f"layer{i}_mlp_output"] = mlp_output

        hidden = hidden + mlp_output

        outputs[f"layer{i}_block_output"] = hidden

    return outputs


PATHS = {
    "A_teacher": (False, False),
    "B_layer0_only": (True, False),
    "C_layer1_only": (False, True),
    "D_both_layers": (True, True),
    "E_progressive": (True, "progressive")
}

STAGES = [
    "layer0_mlp_input",
    "layer0_mlp_output",
    "layer0_block_output",
    "layer1_mlp_input",
    "layer1_pre_mlp_residual",
    "layer1_mlp_output",
    "layer1_block_output"
]


@torch.inference_mode()
def evaluate(split):

    manifest = json.loads(
        (SOURCE / f"{split}_manifest.json").read_text()
    )

    clean0 = torch.load(
        SOURCE / f"{split}.pt",
        map_location="cpu",
        weights_only=True
    )

    clean1 = torch.load(
        LAYER1_DATA / f"{split}.pt",
        map_location="cpu",
        weights_only=True
    )

    assert clean0.shape == clean1.shape == (4096, 5120)

    accum = {
        name: {
            stage: Accumulator()
            for stage in STAGES
        }
        for name in PATHS
        if name != "A_teacher"
    }

    local = {
        "C_layer1_only": Accumulator(),
        "D_both_layers": Accumulator(),
        "E_progressive": Accumulator()
    }

    correction = {
        "inherited_error_vs_teacher_mlp": Accumulator(),
        "required_progressive_mlp_vs_teacher": Accumulator(),
        "current_mlp_vs_progressive_target": Accumulator()
    }

    offset = 0
    used_sequences = set()

    print(f"\n=== {split.upper()} ===")

    for index, record in enumerate(manifest):

        raw = Path(record["path"]).read_bytes()

        assert hashlib.sha256(
            raw
        ).hexdigest() == record["sha256"]

        ids = extractor.tokenizer(
            raw.decode("utf-8"),
            add_special_tokens=False,
            verbose=False
        )["input_ids"]

        pos = record["token_start"]
        count = record["token_count"]

        chunk = ids[pos:pos + count]

        assert len(chunk) == count

        digest = hashlib.sha256(
            json.dumps(chunk).encode()
        ).hexdigest()

        assert digest == record["sequence_sha256"]
        assert digest not in used_sequences
        assert offset == record["activation_offset"]

        used_sequences.add(digest)

        paths = {
            name: execute(chunk, *flags)
            for name, flags in PATHS.items()
        }

        teacher = paths["A_teacher"]

        # Exact teacher activation regression.

        for layer, saved in (
            (0, clean0),
            (1, clean1)
        ):

            actual = teacher[
                f"layer{layer}_mlp_input"
            ].squeeze(0).float().cpu()

            expected = saved[offset:offset + count]

            assert torch.equal(actual, expected), (
                split,
                layer,
                index,
                (actual - expected).abs().max().item()
            )

        # Causal consistency checks.

        assert torch.equal(
            paths["A_teacher"]["layer0_block_output"],
            paths["C_layer1_only"]["layer0_block_output"]
        )

        assert torch.equal(
            paths["B_layer0_only"]["layer0_block_output"],
            paths["D_both_layers"]["layer0_block_output"]
        )

        assert torch.equal(
            paths["B_layer0_only"]["layer1_mlp_input"],
            paths["D_both_layers"]["layer1_mlp_input"]
        )

        assert torch.equal(
            paths["A_teacher"]["layer1_mlp_input"],
            paths["C_layer1_only"]["layer1_mlp_input"]
        )

        for name, stages in accum.items():

            for stage, metric in stages.items():

                metric.add(
                    paths[name][stage],
                    teacher[stage]
                )

        # Local layer-one compression error:
        # compare against the original MLP receiving
        # exactly the same input activations.

        local["C_layer1_only"].add(
            paths["C_layer1_only"]["layer1_mlp_output"],
            teacher["layer1_mlp_output"]
        )

        local["D_both_layers"].add(
            paths["D_both_layers"]["layer1_mlp_output"],
            paths["B_layer0_only"]["layer1_mlp_output"]
        )

        local["E_progressive"].add(
            paths["E_progressive"]["layer1_mlp_output"],
            paths["B_layer0_only"]["layer1_mlp_output"]
        )

        assert torch.equal(
            paths["D_both_layers"]["layer1_mlp_input"],
            paths["E_progressive"]["layer1_mlp_input"]
        )

        assert torch.equal(
            paths["D_both_layers"]["layer0_block_output"],
            paths["E_progressive"]["layer0_block_output"]
        )

        deployed = paths["D_both_layers"]

        clean_pre = teacher[
            "layer1_pre_mlp_residual"
        ].float()

        compressed_pre = deployed[
            "layer1_pre_mlp_residual"
        ].float()

        clean_mlp = teacher[
            "layer1_mlp_output"
        ].float()

        clean_block = teacher[
            "layer1_block_output"
        ].float()

        current_mlp = deployed[
            "layer1_mlp_output"
        ].float()

        # Desired MLP output that would reconstruct
        # the clean block in FP32 before BF16 rounding.
        progressive_target = clean_block - compressed_pre

        inherited_error = compressed_pre - clean_pre

        correction[
            "inherited_error_vs_teacher_mlp"
        ].add(
            clean_mlp + inherited_error,
            clean_mlp
        )

        correction[
            "required_progressive_mlp_vs_teacher"
        ].add(
            progressive_target,
            clean_mlp
        )

        correction[
            "current_mlp_vs_progressive_target"
        ].add(
            current_mlp,
            progressive_target
        )

        offset += count

        print(
            f"Sequence {index + 1}/{len(manifest)} "
            f"tokens={offset}/4096",
            flush=True
        )

        del paths, teacher

    assert offset == 4096

    result = {
        name: {
            stage: metric.result()
            for stage, metric in stages.items()
        }
        for name, stages in accum.items()
    }

    for name, metric in local.items():
        result[name]["layer1_local_mlp_error"] = (
            metric.result()
        )

    result["progressive_diagnostics"] = {
        name: metric.result()
        for name, metric in correction.items()
    }

    print("\nTEACHER ACTIVATION REGRESSION PASS")
    print("CAUSAL CONSISTENCY CHECKS PASS")

    for name, stages in result.items():

        print(f"\n=== {name} ===")

        for stage, row in stages.items():

            print(
                f"{stage:26s} "
                f"error={row['relative_error']:.6f} "
                f"cosine={row['mean_cosine']:.6f} "
                f"p95={row['p95_token_error']:.6f} "
                f"p99={row['p99_token_error']:.6f}"
            )

    return result


results = {
    "experiment": "progressive_two_layers_heldout_v1",
    "split": "test",
    "progressive_step": 1000,
    "layer0_arithmetic": (
        "ideal_packed_gate_up_dense_FP32_down"
    ),
    "layer1_arithmetic": (
        "residual_V_2_1_compensated_INT4_G32"
    ),
    "transformer_dtype": str(DTYPE),
    "down_activation_quantization": False,
    "joint_step": compressed1.joint_step,
    "down_step": compressed1.down_step,
    "paths": PATHS,
    "training_performed": False,
    "splits": {}
}

results["splits"]["test"] = evaluate(
    "test"
)

test = results["splits"]["test"]

independent = test["D_both_layers"][
    "layer1_block_output"
]["relative_error"]

progressive = test["E_progressive"][
    "layer1_block_output"
]["relative_error"]

results["progressive_comparison"] = {
    "independent_error": independent,
    "progressive_error": progressive,
    "relative_improvement_percent":
        100 * (1 - progressive / independent)
}

print("\n=== HELD-OUT COMPARISON ===")
print(json.dumps(
    results["progressive_comparison"],
    indent=2
))

torch.cuda.synchronize()

results["elapsed_seconds"] = (
    time.perf_counter() - start
)

results["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

OUT.mkdir(parents=True, exist_ok=False)

path = OUT / "results.json"

with path.open("x") as f:
    json.dump(results, f, indent=2)

print("\nElapsed seconds:", results["elapsed_seconds"])
print("Peak VRAM MiB:", results["peak_vram_mib"])
print("Saved:", path)
print("PROGRESSIVE HELD-OUT EVALUATION COMPLETE")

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
    "training/activations/layer_01/progressive_v1"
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
            mlp_output = compressed1(activations)

        else:
            mlp_output = layer["mlp"](activations)

        outputs[f"layer{i}_mlp_output"] = mlp_output

        hidden = hidden + mlp_output

        outputs[f"layer{i}_block_output"] = hidden

    return outputs


import shutil

free_gib = shutil.disk_usage(".").free / 2**30

print("Available disk GiB:", free_gib)

assert free_gib > 10

OUT.mkdir(parents=True, exist_ok=False)


@torch.inference_mode()
def prepare(split, expected_samples):

    begin = time.perf_counter()

    manifest = json.loads(
        (SOURCE / f"{split}_manifest.json").read_text()
    )

    clean1 = torch.load(
        LAYER1_DATA / f"{split}.pt",
        map_location="cpu",
        weights_only=True
    )

    assert clean1.shape == (expected_samples, 5120)

    student_hidden = torch.empty(
        (expected_samples, 13824),
        dtype=torch.float32
    )

    target = torch.empty(
        (expected_samples, 5120),
        dtype=torch.float32
    )

    validation = split == "validation"

    if validation:

        pre_residual = torch.empty(
            (expected_samples, 5120),
            dtype=torch.bfloat16
        )

        teacher_block = torch.empty_like(
            pre_residual
        )

        local_target = torch.empty_like(
            pre_residual
        )

    offset = 0
    used_sequences = set()

    error = 0.0
    energy = 0.0

    print(f"\n=== PREPARING {split.upper()} ===")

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

        teacher = execute(
            chunk, False, False
        )

        deployed = execute(
            chunk, True, True
        )

        actual = teacher[
            "layer1_mlp_input"
        ].squeeze(0).float().cpu()

        expected = clean1[offset:offset + count]

        assert torch.equal(actual, expected)

        x = deployed[
            "layer1_mlp_input"
        ].squeeze(0)

        hs = compressed1.student_hidden(x)

        rs = deployed[
            "layer1_pre_mlp_residual"
        ].squeeze(0)

        rt = teacher[
            "layer1_block_output"
        ].squeeze(0)

        yt = rt.float() - rs.float()

        end = offset + count

        assert torch.isfinite(hs).all()
        assert torch.isfinite(yt).all()

        student_hidden[offset:end] = hs.cpu()
        target[offset:end] = yt.cpu()

        # Reproduce the existing independently
        # compressed INT4 G32 block baseline.
        pred = (
            rs + (
                hs @ compressed1.down_weight.T
            ).to(rs.dtype)
        ).float()

        error += (
            (pred - rt.float()).square().sum().item()
        )

        energy += rt.float().square().sum().item()

        if validation:

            pre_residual[offset:end] = rs.cpu()
            teacher_block[offset:end] = rt.cpu()

            local = extractor.layers[1]["mlp"](x)

            local_target[offset:end] = local.cpu()

        offset = end

        print(
            f"Sequence {index + 1}/{len(manifest)} "
            f"tokens={offset}/{expected_samples}",
            flush=True
        )

        del teacher, deployed, hs, yt

    assert offset == expected_samples

    baseline = (error / energy)**0.5

    print("Cumulative baseline error:", baseline)

    if validation:

        previous = json.loads(
            Path(
                "training/evaluation/"
                "progressive_two_layers_diagnostics_v1/"
                "results.json"
            ).read_text()
        )

        expected = previous[
            "splits"
        ]["validation"][
            "D_both_layers"
        ]["layer1_block_output"]["relative_error"]

        delta = abs(baseline - expected)

        print("Expected baseline:", expected)
        print("Difference:", delta)

        assert delta < 1e-6

        print("PROGRESSIVE BASELINE REPRODUCTION PASS")

    payload = {
        "student_hidden": student_hidden,
        "progressive_target": target
    }

    if validation:

        payload.update({
            "pre_mlp_residual": pre_residual,
            "teacher_block": teacher_block,
            "local_mlp_target": local_target
        })

    destination = OUT / f"{split}.pt"
    temporary = OUT / f"{split}.pt.tmp"

    assert not destination.exists()
    assert not temporary.exists()

    torch.save(payload, temporary)
    temporary.rename(destination)

    result = {
        "samples": expected_samples,
        "cumulative_baseline_error": baseline,
        "teacher_block_energy": energy,
        "file_mib": destination.stat().st_size / 2**20,
        "seconds": time.perf_counter() - begin
    }

    print(json.dumps(result, indent=2))

    return result


results = {
    "layer": 1,
    "joint_step": compressed1.joint_step,
    "down_step": compressed1.down_step,
    "objective": "clean_teacher_block_reconstruction",
    "layer0_arithmetic":
        "ideal_packed_gate_up_dense_FP32_down",
    "layer1_arithmetic":
        "residual_V_2_1_compensated_INT4_G32",
    "splits": {}
}

results["splits"]["validation"] = prepare(
    "validation", 4096
)

results["splits"]["train"] = prepare(
    "train", 32768
)

torch.cuda.synchronize()

results["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

with (OUT / "preparation_results.json").open("x") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))

print("Remaining disk GiB:",
      shutil.disk_usage(OUT).free / 2**30)

print("PROGRESSIVE DATASET PREPARATION COMPLETE")

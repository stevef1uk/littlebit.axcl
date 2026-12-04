import sys
import json
import hashlib
import time
from pathlib import Path
from itertools import product

import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")

from runtime.compact_mlp import CompactMLP

from extract_layer_activations import (
    ActivationExtractor,
    TensorLoader,
    Qwen2MLP,
    ROOT,
    DEVICE,
    DTYPE
)

sys.path.insert(0, "/workspace/evaluation")
from hybrid_layer0 import HybridMLP

torch.backends.cuda.matmul.allow_tf32 = False

SOURCE = Path("training/activations/real_coding_v1")
OUT = Path("training/evaluation/cumulative_four_layers_v1")

if OUT.exists():
    raise FileExistsError(OUT)

start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()

print("=== LOADING TEACHER ===")

extractor = ActivationExtractor(3)
loader = TensorLoader(ROOT)

extractor.layers[3]["mlp"] = loader.load_module(
    Qwen2MLP(extractor.config),
    "model.layers.3.mlp"
)

print("=== LOADING COMPRESSED MLPS ===")

compressed = [
    HybridMLP(DEVICE).eval(),
    CompactMLP("models/littlebit_compact_v1/layer_01").eval(),
    CompactMLP("models/littlebit_compact_v1/layer_02").eval(),
    CompactMLP("models/littlebit_compact_v1/layer_03").eval()
]

assert compressed[1].joint_step == 2000
assert compressed[1].down_step == 900
assert compressed[2].joint_step == 1800
assert compressed[2].down_step == 1000
assert compressed[3].joint_step == 1700
assert compressed[3].down_step == 800

# Reuse the validated accumulator implementation.
source = Path(
    "training/evaluate_cumulative_two_layers.py"
).read_text()

accumulator_code = source.split(
    "class Accumulator:", 1
)[1].split(
    "@torch.inference_mode()", 1
)[0]

exec("class Accumulator:" + accumulator_code)

# Reuse the validated transformer execution implementation.
execute_code = source.split(
    "@torch.inference_mode()\ndef execute(", 1
)[1].split("\nPATHS =", 1)[0]

execute_code = (
    "@torch.inference_mode()\ndef execute(" + execute_code
)

execute_code = execute_code.replace(
    "token_ids, use_compressed0, use_compressed1",
    "token_ids, flags"
)

old = """        if i == 0 and use_compressed0:
            mlp_output = compressed0(activations)

        elif i == 1 and use_compressed1:
            mlp_output = compressed1(activations)

        else:
            mlp_output = layer["mlp"](activations)"""

new = """        if flags[i]:
            mlp_output = compressed[i](activations)
        else:
            mlp_output = layer["mlp"](activations)"""

assert execute_code.count(old) == 1
execute_code = execute_code.replace(old, new)

exec(execute_code)

PATHS = {
    "".join(str(int(x)) for x in flags): flags
    for flags in product([False, True], repeat=4)
}

assert len(PATHS) == 16
assert len(compressed) == 4
assert len(extractor.layers) == 4

STAGES = [
    f"layer{i}_{stage}"
    for i in range(4)
    for stage in (
        "mlp_input",
        "mlp_output",
        "block_output"
    )
]

@torch.inference_mode()
def evaluate(split):

    manifest = json.loads(
        (SOURCE / f"{split}_manifest.json").read_text()
    )

    clean = [
        torch.load(
            SOURCE / f"{split}.pt",
            map_location="cpu",
            weights_only=True
        )
    ]

    for i in (1, 2, 3):
        clean.append(torch.load(
            Path(
                f"training/activations/layer_{i:02d}"
                f"/real_coding_v1/{split}.pt"
            ),
            map_location="cpu",
            weights_only=True
        ))

    assert all(x.shape == (4096, 5120) for x in clean)

    accum = {
        name: {
            stage: Accumulator()
            for stage in STAGES
        }
        for name in PATHS
        if name != "0000"
    }

    local = {
        "layer3_clean": Accumulator(),
        "layer3_perturbed": Accumulator()
    }

    offset = 0
    used = set()

    print(f"\n=== {split.upper()} ===")

    for index, record in enumerate(manifest):

        raw = Path(record["path"]).read_bytes()

        assert hashlib.sha256(raw).hexdigest() == record["sha256"]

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
        assert digest not in used
        assert offset == record["activation_offset"]
        used.add(digest)

        paths = {
            name: execute(chunk, flags)
            for name, flags in PATHS.items()
        }

        teacher = paths["0000"]

        for i in range(4):

            actual = teacher[
                f"layer{i}_mlp_input"
            ].squeeze(0).float().cpu()

            expected = clean[i][offset:offset + count]

            assert torch.equal(actual, expected), (
                split, i, index
            )

        # Changing a later MLP must not affect earlier layers.
        for name, flags in PATHS.items():
            for i in range(4):

                other = list(name)
                other[i] = "1" if name[i] == "0" else "0"
                other = "".join(other)

                assert torch.equal(
                    paths[name][f"layer{i}_mlp_input"],
                    paths[other][f"layer{i}_mlp_input"]
                )

                for j in range(i):
                    assert torch.equal(
                        paths[name][f"layer{j}_block_output"],
                        paths[other][f"layer{j}_block_output"]
                    )

        for name, stages in accum.items():
            for stage, metric in stages.items():
                metric.add(paths[name][stage], teacher[stage])

        local["layer3_clean"].add(
            paths["0001"]["layer3_mlp_output"],
            paths["0000"]["layer3_mlp_output"]
        )

        local["layer3_perturbed"].add(
            paths["1111"]["layer3_mlp_output"],
            paths["1110"]["layer3_mlp_output"]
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

    result["local"] = {
        name: metric.result()
        for name, metric in local.items()
    }

    print("TEACHER ACTIVATION REGRESSION PASS")
    print("CAUSAL CONSISTENCY CHECKS PASS")

    for name in accum:
        print(f"\n=== PATH {name} ===")

        for stage, row in result[name].items():
            print(
                f"{stage:26s} "
                f"error={row['relative_error']:.6f} "
                f"cosine={row['mean_cosine']:.6f} "
                f"p95={row['p95_token_error']:.6f}"
            )

    print("\n=== LOCAL LAYER 3 ERROR ===")
    print(json.dumps(result["local"], indent=2))

    return result

results = {
    "experiment": "cumulative_four_layers_v1",
    "paths": PATHS,
    "transformer_dtype": str(DTYPE),
    "layer0_arithmetic": "legacy_hybrid",
    "layer1_arithmetic": "compact_v1",
    "layer2_arithmetic": "compact_v1",
    "layer3_arithmetic": "compact_v1",
    "down_activation_quantization": False,
    "training_performed": False,
    "splits": {}
}

for split in ("validation", "test"):
    results["splits"][split] = evaluate(split)

torch.cuda.synchronize()

results["elapsed_seconds"] = time.perf_counter() - start
results["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

OUT.mkdir(parents=True, exist_ok=False)

path = OUT / "results.json"

with path.open("x") as f:
    json.dump(results, f, indent=2)

print("\nElapsed:", results["elapsed_seconds"])
print("Peak VRAM MiB:", results["peak_vram_mib"])
print("Saved:", path)
print("CUMULATIVE FOUR-LAYER EVALUATION COMPLETE")

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    Qwen2MLP,
)

ROOT_PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_PROJECT / "training"))
from extract_layer_activations import (
    TensorLoader, ROOT, DEVICE, DTYPE
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SOURCE = Path("training/activations/real_coding_v1")
STATE = Path("training/activations/streaming_teacher_v1")
CHECKPOINT = STATE / "residual_state.pt"
PUBLISH_ROOT = Path("research/m22c_energy_aware/results/m22h/regenerated")
REMAP = {}
KEEP_LAYERS = {6, 42}

TARGETS = {
    "train": 32768,
    "validation": 4096,
    "test": 4096,
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance():
    paths = [
        SOURCE / f"{split}_manifest.json"
        for split in TARGETS
    ]

    paths += [
        SOURCE / "corpus_manifest.json",
        ROOT / "config.json",
        ROOT / "model.safetensors.index.json",
        Path(__file__),
        ROOT_PROJECT / "training/extract_layer_activations.py",
    ]

    return {
        str(path): sha256(path)
        for path in paths
    }


def load_corpus(tokenizer):
    corpus = {}
    seen = set()
    hashes = {}

    for split, target in TARGETS.items():
        manifest = json.loads(
            (SOURCE / f"{split}_manifest.json").read_text()
        )

        records = []
        hashes[split] = set()
        offset = 0

        for record in manifest:
            raw = Path(REMAP.get(record["path"], record["path"])).read_bytes()

            digest = hashlib.sha256(raw).hexdigest()
            assert digest == record["sha256"]

            hashes[split].add(digest)

            ids = tokenizer(
                raw.decode("utf-8"),
                add_special_tokens=False,
                verbose=False,
            )["input_ids"]

            start = record["token_start"]
            count = record["token_count"]
            chunk = ids[start:start + count]

            assert len(chunk) == count
            assert offset == record["activation_offset"]

            digest = hashlib.sha256(
                json.dumps(chunk).encode()
            ).hexdigest()

            assert digest == record["sequence_sha256"]
            assert digest not in seen

            seen.add(digest)

            records.append({
                "offset": offset,
                "count": count,
                "ids": chunk,
            })

            offset += count

        assert offset == target
        corpus[split] = records

        print(
            f"{split}: {offset} tokens, "
            f"{len(records)} sequences verified"
        )

    assert not hashes["train"] & hashes["validation"]
    assert not hashes["train"] & hashes["test"]
    assert not hashes["validation"] & hashes["test"]

    return corpus, hashes


@torch.inference_mode()
def initialize_residuals(loader, config, corpus):
    embedding = loader.get(
        "model.embed_tokens.weight"
    ).to(DEVICE, DTYPE)

    residuals = {}

    for split, target in TARGETS.items():
        result = torch.empty(
            (target, config.hidden_size),
            dtype=DTYPE,
        )

        for record in corpus[split]:
            offset = record["offset"]
            count = record["count"]

            ids = torch.as_tensor(
                record["ids"],
                dtype=torch.long,
                device=DEVICE,
            ).reshape(1, -1)

            hidden = F.embedding(ids, embedding)

            result[offset:offset + count] = (
                hidden.squeeze(0).cpu()
            )

        residuals[split] = result

    del embedding
    torch.cuda.empty_cache()

    return residuals


def save_state(next_layer, residuals, source):
    temporary = CHECKPOINT.with_suffix(".tmp")

    torch.save({
        "next_layer": next_layer,
        "provenance": source,
        "residuals": residuals,
    }, temporary)

    temporary.replace(CHECKPOINT)

    print(
        f"Checkpoint saved: next_layer={next_layer}",
        flush=True,
    )


def validate_state(residuals, config):
    assert set(residuals) == set(TARGETS)

    for split, target in TARGETS.items():
        value = residuals[split]

        assert value.shape == (
            target, config.hidden_size
        )
        assert value.dtype == DTYPE
        assert value.device.type == "cpu"
        assert torch.isfinite(value).all()


@torch.inference_mode()
def execute_layer(
    layer, loader, config, corpus, residuals
):
    prefix = f"model.layers.{layer}"

    attention = loader.load_module(
        Qwen2Attention(config, layer_idx=layer),
        prefix + ".self_attn",
    )

    input_norm = loader.load_module(
        Qwen2RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        ),
        prefix + ".input_layernorm",
    )

    post_norm = loader.load_module(
        Qwen2RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        ),
        prefix + ".post_attention_layernorm",
    )

    mlp = loader.load_module(
        Qwen2MLP(config),
        prefix + ".mlp",
    )

    rope = Qwen2RotaryEmbedding(
        config, device=DEVICE
    ).eval()

    datasets = {}
    next_residuals = {}
    elapsed = {}

    for split, target in TARGETS.items():
        start = time.perf_counter()

        dataset = torch.empty(
            (target, config.hidden_size),
            dtype=torch.float32,
        )

        output = torch.empty(
            (target, config.hidden_size),
            dtype=DTYPE,
        )

        for i, record in enumerate(corpus[split]):
            offset = record["offset"]
            count = record["count"]

            hidden = residuals[split][
                offset:offset + count
            ].unsqueeze(0).to(DEVICE)

            positions = torch.arange(
                count, device=DEVICE
            ).unsqueeze(0)

            position_embeddings = rope(
                hidden, positions
            )

            mask = torch.full(
                (count, count),
                torch.finfo(DTYPE).min,
                device=DEVICE,
                dtype=DTYPE,
            )

            mask = torch.triu(mask, diagonal=1)
            mask = mask.unsqueeze(0).unsqueeze(0)

            residual = hidden
            normalized = input_norm(hidden)

            attention_output = attention(
                hidden_states=normalized,
                position_embeddings=position_embeddings,
                attention_mask=mask,
                past_key_value=None,
                cache_position=positions[0],
            )[0]

            hidden = residual + attention_output

            activations = post_norm(hidden)

            dataset[offset:offset + count] = (
                activations.squeeze(0).float().cpu()
            )

            hidden = hidden + mlp(activations)

            output[offset:offset + count] = (
                hidden.squeeze(0).cpu()
            )

            if (i + 1) % 8 == 0:
                print(
                    f"Layer {layer} {split}: "
                    f"{offset + count}/{target}",
                    flush=True,
                )

        assert torch.isfinite(dataset).all()
        assert torch.isfinite(output).all()

        datasets[split] = dataset
        next_residuals[split] = output
        elapsed[split] = time.perf_counter() - start

    return datasets, next_residuals, elapsed


def publish_dataset(
    layer, datasets, corpus, hashes, elapsed
):
    if layer not in KEEP_LAYERS:
        return
    out = PUBLISH_ROOT / f"layer_{layer:02d}" / "real_coding_v1"

    # Existing datasets must reproduce exactly.
    if out.exists():
        for split in TARGETS:
            assert sha256(
                out / f"{split}_manifest.json"
            ) == sha256(
                SOURCE / f"{split}_manifest.json"
            )

            reference = torch.load(
                out / f"{split}.pt",
                map_location="cpu",
                weights_only=True,
            )

            actual = datasets[split]

            assert reference.shape == actual.shape
            assert reference.dtype == actual.dtype

            if not torch.equal(reference, actual):
                delta = actual - reference

                error = (
                    torch.linalg.vector_norm(delta)
                    / torch.linalg.vector_norm(reference)
                ).item()

                print("Maximum difference:",
                      delta.abs().max().item())
                print("Relative error:", error)

                raise RuntimeError(
                    f"Layer {layer} {split}: "
                    "EXACT REGRESSION FAILED"
                )

            print(
                f"Layer {layer} {split}: EXACT",
                flush=True,
            )

            del reference

        return

    temporary = out.with_name(out.name + ".tmp")

    assert not temporary.exists(), temporary
    temporary.mkdir(parents=True)

    summary = {
        "layer": layer,
        "source": str(SOURCE),
        "extractor": "streaming_teacher_v1",
        "splits": {},
    }

    for split, dataset in datasets.items():
        stats = {
            "tokens": len(dataset),
            "shape": list(dataset.shape),
            "dtype": str(dataset.dtype),
            "sequences": len(corpus[split]),
            "source_files": len(hashes[split]),
            "min": dataset.min().item(),
            "max": dataset.max().item(),
            "mean": dataset.mean().item(),
            "std": dataset.std().item(),
            "rms": dataset.square().mean().sqrt().item(),
            "storage_mib": (
                dataset.numel()
                * dataset.element_size() / 2**20
            ),
            "elapsed_seconds": elapsed[split],
        }

        torch.save(
            dataset, temporary / f"{split}.pt"
        )

        name = f"{split}_manifest.json"

        shutil.copy2(
            SOURCE / name, temporary / name
        )

        summary["splits"][split] = stats

    shutil.copy2(
        SOURCE / "corpus_manifest.json",
        temporary / "corpus_manifest.json",
    )

    summary["peak_gpu_mib"] = (
        torch.cuda.max_memory_allocated() / 2**20
    )

    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    temporary.rename(out)

    print("Dataset published:", out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--through", type=int, required=True
    )
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--remapping", required=True)
    parser.add_argument("--output-root", required=True)

    args = parser.parse_args()

    global SOURCE, STATE, CHECKPOINT, PUBLISH_ROOT, REMAP
    SOURCE = Path(args.source_root)
    STATE = Path(args.output_root) / "state"
    CHECKPOINT = STATE / "residual_state.pt"
    PUBLISH_ROOT = Path(args.output_root) / "layers"
    remap_data = json.loads(Path(args.remapping).read_text())
    REMAP = {
        row["original_path"]: str(ROOT_PROJECT / row["recovered_path"])
        for row in remap_data["files"]
    }

    config = AutoConfig.from_pretrained(
        ROOT, local_files_only=True
    )

    config._attn_implementation = "eager"

    assert 0 <= args.through < config.num_hidden_layers

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT, local_files_only=True
    )

    loader = TensorLoader(ROOT)

    STATE.mkdir(parents=True, exist_ok=True)
    PUBLISH_ROOT.mkdir(parents=True, exist_ok=True)

    source = provenance()
    corpus, hashes = load_corpus(tokenizer)

    if CHECKPOINT.exists():
        saved = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True,
        )

        assert saved["provenance"] == source

        next_layer = saved["next_layer"]
        residuals = saved["residuals"]

        assert 0 <= next_layer <= config.num_hidden_layers

        del saved

        print("Resuming at layer", next_layer)

    else:
        print("Initializing teacher embeddings")

        residuals = initialize_residuals(
            loader, config, corpus
        )

        next_layer = 0

        validate_state(residuals, config)
        save_state(next_layer, residuals, source)

    validate_state(residuals, config)

    if next_layer > args.through:
        raise RuntimeError(
            "Requested layer already passed by "
            "the streaming checkpoint"
        )

    for layer in range(next_layer, args.through + 1):
        print(f"\n=== STREAMING LAYER {layer} ===")

        start = time.perf_counter()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        datasets, following, elapsed = execute_layer(
            layer, loader, config, corpus, residuals
        )

        publish_dataset(
            layer, datasets, corpus, hashes, elapsed
        )

        validate_state(following, config)

        save_state(layer + 1, following, source)

        residuals = following

        del datasets, following

        torch.cuda.empty_cache()

        print(
            "Peak GPU MiB:",
            torch.cuda.max_memory_allocated() / 2**20,
        )

        print(
            "Layer seconds:",
            time.perf_counter() - start,
        )

        print(f"STREAMING LAYER {layer} PASS")

    print("\nSTREAMING TEACHER COMPLETE")


if __name__ == "__main__":
    main()

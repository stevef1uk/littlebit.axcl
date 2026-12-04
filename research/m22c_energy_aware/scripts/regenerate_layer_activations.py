import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
from extract_layer_activations import ActivationExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
parser.add_argument("--output-root", required=True)
parser.add_argument("--source-root", default="training/activations/real_coding_v1")
parser.add_argument("--remapping", default=None)
args = parser.parse_args()

SOURCE = Path(args.source_root)

OUT = Path(args.output_root)

TARGETS = {
    "train": 32768,
    "validation": 4096,
    "test": 4096,
}

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing dataset: {OUT}"
    )

OUT.mkdir(parents=True)

torch.cuda.reset_peak_memory_stats()

extractor = ActivationExtractor(args.layer)

summary = {
    "layer": args.layer,
    "source": str(SOURCE),
    "splits": {},
}

used_sequences = set()
file_hashes = {}
remapping = {}
if args.remapping:
    remapping = {
        row["original_path"]: str(ROOT / row["recovered_path"])
        for row in json.loads(Path(args.remapping).read_text())["files"]
    }

for split, target in TARGETS.items():

    start = time.perf_counter()

    manifest_path = SOURCE / f"{split}_manifest.json"

    with open(manifest_path) as f:
        manifest = json.load(f)

    dataset = torch.empty(
        (target, extractor.config.hidden_size),
        dtype=torch.float32
    )

    offset = 0
    file_hashes[split] = set()

    print(f"\n=== BUILDING {split.upper()} ===")

    for i, record in enumerate(manifest):

        raw_path = Path(remapping.get(record["path"], record["path"]))
        raw = raw_path.read_bytes()

        digest = hashlib.sha256(raw).hexdigest()

        assert digest == record["sha256"]

        file_hashes[split].add(digest)

        ids = extractor.tokenizer(
            raw.decode("utf-8"),
            add_special_tokens=False,
            verbose=False
        )["input_ids"]

        pos = record["token_start"]
        count = record["token_count"]

        chunk = ids[pos:pos + count]

        assert len(chunk) == count

        sequence_hash = hashlib.sha256(
            json.dumps(chunk).encode()
        ).hexdigest()

        assert sequence_hash == record["sequence_sha256"]
        assert sequence_hash not in used_sequences
        assert offset == record["activation_offset"]

        used_sequences.add(sequence_hash)

        x = extractor.extract(chunk)

        assert x.shape == (
            count, extractor.config.hidden_size
        )

        assert torch.isfinite(x).all()

        dataset[offset:offset + count] = x

        offset += count

        if (i + 1) % 8 == 0:
            print(
                f"{split}: {offset}/{target} tokens",
                flush=True
            )

    assert offset == target

    stats = {
        "tokens": target,
        "shape": list(dataset.shape),
        "dtype": str(dataset.dtype),
        "sequences": len(manifest),
        "source_files": len(file_hashes[split]),
        "min": dataset.min().item(),
        "max": dataset.max().item(),
        "mean": dataset.mean().item(),
        "std": dataset.std().item(),
        "rms": dataset.square().mean().sqrt().item(),
        "storage_mib": (
            dataset.numel() *
            dataset.element_size() / 2**20
        ),
        "elapsed_seconds": time.perf_counter() - start,
    }

    torch.save(dataset, OUT / f"{split}.pt")

    shutil.copy2(
        manifest_path,
        OUT / manifest_path.name
    )

    summary["splits"][split] = stats

    print(json.dumps(stats, indent=2))

    del dataset

assert not file_hashes["train"] & file_hashes["validation"]
assert not file_hashes["train"] & file_hashes["test"]
assert not file_hashes["validation"] & file_hashes["test"]

shutil.copy2(
    SOURCE / "corpus_manifest.json",
    OUT / "corpus_manifest.json"
)

summary["peak_gpu_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL SUMMARY ===")
print(json.dumps(summary, indent=2))

print("\nLAYER ACTIVATION DATASET PASS")

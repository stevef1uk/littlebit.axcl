import hashlib
import json
import random
import sysconfig
import time
from pathlib import Path

import torch

from extract_coding_activations import ActivationExtractor

SEED = 2029
SEQ_LEN = 512

TARGETS = {
    "train": 32768,
    "validation": 4096,
    "test": 4096,
}

ROOTS = {
    "python": (
        Path(sysconfig.get_path("stdlib")),
        {".py"},
    ),
    "headers": (
        Path("/usr/include"),
        {".h", ".hpp", ".c", ".cpp"},
    ),
}

EXCLUDED = {
    ".git", "__pycache__", "site-packages",
    "dist-packages", ".venv", "node_modules",
}

OUT = Path("training/activations/real_coding_v1")
OUT.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)
torch.manual_seed(SEED)

seen = set()
corpus = {}

print("Scanning source corpus", flush=True)

for category, (root, extensions) in ROOTS.items():

    records = []

    for path in sorted(root.rglob("*")):

        if not path.is_file() or path.is_symlink():
            continue

        if path.suffix not in extensions:
            continue

        if EXCLUDED.intersection(path.parts):
            continue

        if not 256 <= path.stat().st_size <= 500000:
            continue

        raw = path.read_bytes()

        digest = hashlib.sha256(raw).hexdigest()

        if digest in seen:
            continue

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue

        seen.add(digest)

        records.append({
            "path": str(path),
            "sha256": digest,
            "category": category,
        })

    rng.shuffle(records)

    n = len(records)
    a = int(n * 0.8)
    b = int(n * 0.9)

    corpus[category] = {
        "train": records[:a],
        "validation": records[a:b],
        "test": records[b:],
    }

    print(category, "unique files:", n)

    for split, files in corpus[category].items():
        print(" ", split, len(files))

# Verify that exact file contents do not cross splits.

hashes = {
    split: {
        r["sha256"]
        for category in corpus.values()
        for r in category[split]
    }
    for split in TARGETS
}

assert not hashes["train"] & hashes["validation"]
assert not hashes["train"] & hashes["test"]
assert not hashes["validation"] & hashes["test"]

print("File-level split validation PASS")

with open(OUT / "corpus_manifest.json", "w") as f:
    json.dump(corpus, f, indent=2)

torch.cuda.reset_peak_memory_stats()

extractor = ActivationExtractor()

summary = {}
used_sequences = set()

for split, target in TARGETS.items():

    print("\n=== BUILDING", split.upper(), "===")

    start = time.perf_counter()

    dataset = torch.empty(
        (target, 5120), dtype=torch.float32
    )

    offset = 0
    manifest = []

    for category in ROOTS:

        quota = target // len(ROOTS)
        collected = 0

        for record in corpus[category][split]:

            if collected >= quota:
                break

            path = Path(record["path"])
            raw = path.read_bytes()

            assert hashlib.sha256(raw).hexdigest() == \
                record["sha256"]

            text = raw.decode("utf-8")

            ids = extractor.tokenizer(
                text,
                add_special_tokens=False,
                verbose=False,
            )["input_ids"]

            if len(ids) < 32:
                continue

            # Limit each file to four sampled windows.
            # This prevents very large files dominating.

            starts = list(range(0, len(ids), SEQ_LEN))
            rng.shuffle(starts)

            for pos in starts[:4]:

                remaining = quota - collected

                if remaining <= 0:
                    break

                chunk = ids[pos:pos + SEQ_LEN]

                if len(chunk) < 32:
                    continue

                chunk = chunk[:remaining]

                sequence_hash = hashlib.sha256(
                    json.dumps(chunk).encode()
                ).hexdigest()

                if sequence_hash in used_sequences:
                    continue

                used_sequences.add(sequence_hash)

                x = extractor.extract(chunk)

                assert x.shape == (len(chunk), 5120)
                assert torch.isfinite(x).all()

                n = x.shape[0]

                dataset[offset:offset+n] = x

                manifest.append({
                    **record,
                    "token_start": pos,
                    "token_count": n,
                    "activation_offset": offset,
                    "sequence_sha256": sequence_hash,
                })

                offset += n
                collected += n

                if len(manifest) % 16 == 0:
                    print(
                        split, category,
                        collected, "/", quota,
                        flush=True
                    )

        if collected != quota:
            raise RuntimeError(
                f"Insufficient {category} data "
                f"for {split}: {collected}/{quota}"
            )

        print(category, "quota complete:", collected)

    assert offset == target

    # Statistics from a reproducible subset.
    sample_rng = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        target, generator=sample_rng
    )[:min(target, 1024)]

    sample = dataset[indices]

    stats = {
        "tokens": target,
        "shape": list(dataset.shape),
        "dtype": str(dataset.dtype),
        "sequences": len(manifest),
        "source_files": len({
            r["sha256"] for r in manifest
        }),
        "min": dataset.min().item(),
        "max": dataset.max().item(),
        "mean": dataset.mean().item(),
        "std": dataset.std().item(),
        "sample_abs_percentiles": torch.quantile(
            sample.abs().flatten(),
            torch.tensor([0.5, 0.95, 0.99, 0.999])
        ).tolist(),
        "storage_mib": (
            dataset.numel() *
            dataset.element_size() / 2**20
        ),
        "elapsed_seconds": time.perf_counter()-start,
    }

    torch.save(dataset, OUT / f"{split}.pt")

    with open(OUT / f"{split}_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    summary[split] = stats

    print(json.dumps(stats, indent=2))

    del dataset, sample

summary["peak_gpu_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

summary["seed"] = SEED
summary["sequence_length"] = SEQ_LEN

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL DATASET SUMMARY ===")
print(json.dumps(summary, indent=2))

print("\nREAL CODING DATASET GENERATION PASS")

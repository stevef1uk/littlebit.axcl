"""M55D-1 Stage B: Build deterministic, disjoint 65536/8192/8192 coding corpus manifests."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

ROOT_CKPT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
HIST_DIR = Path("training/activations/real_coding_v1")
SKIP_SUBSTRINGS = (
    "/encodings/", "/test/", "/__pycache__/", "/pydoc_data/", "/idle_test/",
    "/turtledemo/", "unicodedata", "charsets",
)


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def collect_candidates(excluded_hashes, seed=55):
    files = []
    for base, exts in (
        (Path("/usr/local/lib/python3.12"), (".py",)),
        (Path("/usr/include"), (".h", ".hpp")),
    ):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in exts:
                continue
            sp = str(p)
            if any(s in sp for s in SKIP_SUBSTRINGS):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if 1024 <= sz <= 65536:
                files.append(p)
    rng = random.Random(seed)
    rng.shuffle(files)
    return files


def extract_sequences(files, tokenizer, target_tokens, seen_files, seen_seqs, category_fn):
    records = []
    total = 0
    for p in files:
        if total >= target_tokens:
            break
        try:
            raw = p.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        fhash = sha256_bytes(raw)
        if fhash in seen_files:
            continue
        ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        if len(ids) < 128:
            continue
        # Take up to two 512-token chunks per file for substantive code diversity
        file_used = False
        for start in range(0, min(len(ids), 1024), 512):
            if total >= target_tokens:
                break
            count = min(512, len(ids) - start, target_tokens - total)
            if count < 128 and total + count < target_tokens:
                continue
            chunk = ids[start:start + count]
            shash = sha256_bytes(json.dumps(chunk).encode())
            if shash in seen_seqs:
                continue
            seen_seqs.add(shash)
            records.append({
                "path": str(p),
                "sha256": fhash,
                "category": category_fn(p),
                "token_start": start,
                "token_count": count,
                "activation_offset": total,
                "sequence_sha256": shash,
            })
            total += count
            file_used = True
        if file_used:
            seen_files.add(fhash)
    assert total == target_tokens, f"Only collected {total}/{target_tokens} tokens"
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("training/activations/m55d_coding_v1_corpus"))
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    args.out_dir.mkdir(parents=True)

    tokenizer = AutoTokenizer.from_pretrained(ROOT_CKPT, local_files_only=True)
    hist = {s: json.loads((HIST_DIR / f"{s}_manifest.json").read_text()) for s in ("train", "validation", "test")}
    hist_val_test_hashes = {r["sha256"] for s in ("validation", "test") for r in hist[s]}
    hist_all_hashes = {r["sha256"] for s in ("train", "validation", "test") for r in hist[s]}

    # Start train with historical train records (32768 tokens), verified disjoint from hist val/test
    train_records = list(hist["train"])
    train_tokens = sum(r["token_count"] for r in train_records)
    assert train_tokens == 32768
    train_files = {r["sha256"] for r in train_records}
    assert not train_files & hist_val_test_hashes
    seen_seqs = {r["sequence_sha256"] for r in train_records}

    candidates = collect_candidates(hist_all_hashes, seed=55)
    # Build fresh validation (8192) and evaluation (8192) strictly disjoint from ALL historical sources
    seen_fresh = set(hist_all_hashes)
    cat_fn = lambda p: "python" if p.suffix == ".py" else "headers"
    val_records = extract_sequences(candidates, tokenizer, 8192, seen_fresh, seen_seqs, cat_fn)
    eval_records = extract_sequences(candidates, tokenizer, 8192, seen_fresh, seen_seqs, cat_fn)

    # Expand train from 32768 to 65536 using remaining candidates (excluding hist val/test & fresh val/eval)
    seen_train_expand = set(train_files) | hist_val_test_hashes | {r["sha256"] for r in val_records} | {r["sha256"] for r in eval_records}
    extra_train = extract_sequences(candidates, tokenizer, 32768, seen_train_expand, seen_seqs, cat_fn)
    for r in extra_train:
        r["activation_offset"] += train_tokens
    train_records.extend(extra_train)
    assert sum(r["token_count"] for r in train_records) == 65536

    # Disjointness assertions
    f_tr = {r["sha256"] for r in train_records}
    f_va = {r["sha256"] for r in val_records}
    f_ev = {r["sha256"] for r in eval_records}
    assert not f_tr & hist_val_test_hashes
    assert not f_va & hist_all_hashes
    assert not f_ev & hist_all_hashes
    assert not f_tr & f_va and not f_tr & f_ev and not f_va & f_ev

    for name, recs in (("train", train_records), ("validation", val_records), ("evaluation", eval_records)):
        (args.out_dir / f"{name}_manifest.json").write_text(json.dumps(recs, indent=2))
    (args.out_dir / "corpus_manifest.json").write_text(json.dumps({
        "schema": "m55d_coding_v1",
        "seed": 55,
        "splits": {
            "train": {"tokens": 65536, "sequences": len(train_records), "files": len(f_tr)},
            "validation": {"tokens": 8192, "sequences": len(val_records), "files": len(f_va)},
            "evaluation": {"tokens": 8192, "sequences": len(eval_records), "files": len(f_ev)},
        },
        "historical_val_test_excluded_from_train": True,
        "fresh_val_eval_disjoint_from_all_historical": True,
    }, indent=2))
    print(f"Manifests written to {args.out_dir}: train={len(f_tr)} files, val={len(f_va)} files, eval={len(f_ev)} files")


if __name__ == "__main__":
    main()

"""M55D-1 Stage A/B: Non-destructive streaming teacher activation extractor."""
import argparse
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2MLP,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

from extract_layer_activations import DEVICE, DTYPE, ROOT, TensorLoader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_preflight():
    avail_mib = int(next(
        line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )) / 1024
    if avail_mib < 8192:
        raise RuntimeError(f"Need >= 8192 MiB MemAvailable, got {avail_mib:.0f}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free_b, total_b = torch.cuda.mem_get_info()
    if free_b < 8 * 2**30:
        raise RuntimeError(f"Need >= 8 GiB free VRAM, got {free_b / 2**20:.0f}")
    disk_free_gib = shutil.disk_usage("/workspace").free / 2**30
    if disk_free_gib < 15.0:
        raise RuntimeError(f"Need >= 15 GiB free disk, got {disk_free_gib:.2f}")
    torch.cuda.set_per_process_memory_fraction(0.75)
    return {
        "mem_available_mib": avail_mib,
        "gpu_free_mib": free_b / 2**20,
        "gpu_total_mib": total_b / 2**20,
        "disk_free_gib": disk_free_gib,
    }


def load_corpus(tokenizer, source_dir, splits):
    corpus = {}
    seen = set()
    hashes = {}
    targets = {}
    for split in splits:
        manifest = json.loads((source_dir / f"{split}_manifest.json").read_text())
        records = []
        hashes[split] = set()
        offset = 0
        for record in manifest:
            raw = Path(record["path"]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            assert digest == record["sha256"], f"SHA mismatch: {record['path']}"
            hashes[split].add(digest)
            ids = tokenizer(raw.decode("utf-8"), add_special_tokens=False, verbose=False)["input_ids"]
            start = record["token_start"]
            count = record["token_count"]
            chunk = ids[start:start + count]
            assert len(chunk) == count
            assert offset == record["activation_offset"]
            seq_digest = hashlib.sha256(json.dumps(chunk).encode()).hexdigest()
            assert seq_digest == record["sequence_sha256"]
            assert seq_digest not in seen, f"Duplicate sequence across splits: {seq_digest}"
            seen.add(seq_digest)
            records.append({"offset": offset, "count": count, "ids": chunk})
            offset += count
        corpus[split] = records
        targets[split] = offset
        print(f"{split}: {offset} tokens, {len(records)} sequences verified", flush=True)
    split_list = list(splits)
    for i in range(len(split_list)):
        for j in range(i + 1, len(split_list)):
            a, b = split_list[i], split_list[j]
            assert not hashes[a] & hashes[b], f"File overlap between {a} and {b}"
    return corpus, hashes, targets


@torch.inference_mode()
def initialize_residuals(loader, config, corpus, targets):
    embedding = loader.get("model.embed_tokens.weight").to(DEVICE, DTYPE)
    residuals = {}
    for split, target in targets.items():
        result = torch.empty((target, config.hidden_size), dtype=DTYPE)
        for record in corpus[split]:
            ids = torch.as_tensor(record["ids"], dtype=torch.long, device=DEVICE).reshape(1, -1)
            result[record["offset"]:record["offset"] + record["count"]] = F.embedding(ids, embedding).squeeze(0).cpu()
        residuals[split] = result
    del embedding
    torch.cuda.empty_cache()
    return residuals


@torch.inference_mode()
def execute_layer(layer, loader, config, corpus, residuals, targets, run_mlp=True):
    prefix = f"model.layers.{layer}"
    attention = loader.load_module(Qwen2Attention(config, layer_idx=layer), prefix + ".self_attn")
    input_norm = loader.load_module(Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps), prefix + ".input_layernorm")
    post_norm = loader.load_module(Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps), prefix + ".post_attention_layernorm")
    mlp = loader.load_module(Qwen2MLP(config), prefix + ".mlp") if run_mlp else None
    rope = Qwen2RotaryEmbedding(config, device=DEVICE).eval()

    datasets = {}
    next_residuals = {} if run_mlp else None
    elapsed = {}
    for split, target in targets.items():
        start = time.perf_counter()
        dataset = torch.empty((target, config.hidden_size), dtype=torch.float32)
        output = torch.empty((target, config.hidden_size), dtype=DTYPE) if run_mlp else None
        for record in corpus[split]:
            offset, count = record["offset"], record["count"]
            hidden = residuals[split][offset:offset + count].unsqueeze(0).to(DEVICE)
            positions = torch.arange(count, device=DEVICE).unsqueeze(0)
            position_embeddings = rope(hidden, positions)
            mask = torch.full((count, count), torch.finfo(DTYPE).min, device=DEVICE, dtype=DTYPE)
            mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)
            residual = hidden
            normalized = input_norm(hidden)
            attn_out = attention(
                hidden_states=normalized,
                position_embeddings=position_embeddings,
                attention_mask=mask,
                past_key_value=None,
                cache_position=positions[0],
            )[0]
            hidden = residual + attn_out
            activations = post_norm(hidden)
            dataset[offset:offset + count] = activations.squeeze(0).float().cpu()
            if run_mlp:
                hidden = hidden + mlp(activations)
                output[offset:offset + count] = hidden.squeeze(0).cpu()
        assert torch.isfinite(dataset).all()
        if run_mlp:
            assert torch.isfinite(output).all()
            next_residuals[split] = output
        datasets[split] = dataset
        elapsed[split] = time.perf_counter() - start
    return datasets, next_residuals, elapsed


def verify_against(actual, reference_path):
    ref = torch.load(reference_path, map_location="cpu", weights_only=True)
    assert actual.shape == ref.shape and actual.dtype == ref.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(ref).all()
    exact = bool(torch.equal(actual, ref))
    diff = actual - ref
    max_abs = float(diff.abs().max())
    rel_l2 = float(diff.norm() / ref.norm().clamp_min(1e-12))
    mean_tok = float((diff.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)).mean())
    passed = exact or (rel_l2 < 1e-5 and mean_tok < 1e-5)
    return {
        "reference_path": str(reference_path),
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "exact_equal": exact,
        "max_abs": max_abs,
        "relative_l2": rel_l2,
        "mean_token_relative_l2": mean_tok,
        "all_finite": True,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--verify-against", type=Path, default=None)
    parser.add_argument("--verify-split", default="test")
    parser.add_argument("--deadline-seconds", type=float, default=600.0)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    preflight = check_preflight()
    t0 = time.monotonic()

    config = AutoConfig.from_pretrained(ROOT, local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
    loader = TensorLoader(ROOT)

    corpus, hashes, targets = load_corpus(tokenizer, args.source_dir, args.splits)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.state_dir / "residual_state.pt"
    prov = {
        str(args.source_dir / f"{s}_manifest.json"): sha256_file(args.source_dir / f"{s}_manifest.json")
        for s in args.splits
    }

    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert saved["provenance"] == prov
        next_layer = saved["next_layer"]
        residuals = saved["residuals"]
        del saved
    else:
        residuals = initialize_residuals(loader, config, corpus, targets)
        next_layer = 0
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"next_layer": next_layer, "provenance": prov, "residuals": residuals}, tmp)
        tmp.replace(ckpt)

    datasets = None
    elapsed = None
    for layer in range(next_layer, args.through + 1):
        if time.monotonic() - t0 > args.deadline_seconds:
            raise TimeoutError(f"Internal deadline {args.deadline_seconds}s reached before layer {layer}")
        is_last = layer == args.through
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        datasets, following, elapsed = execute_layer(
            layer, loader, config, corpus, residuals, targets, run_mlp=not is_last
        )
        if not is_last:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"next_layer": layer + 1, "provenance": prov, "residuals": following}, tmp)
            tmp.replace(ckpt)
            residuals = following
            del datasets, following
        print(f"Layer {layer} done ({time.monotonic() - t0:.1f}s elapsed)", flush=True)

    verification = None
    if args.verify_against is not None:
        verification = verify_against(datasets[args.verify_split], args.verify_against)
        print("VERIFICATION:", json.dumps(verification, indent=2), flush=True)
        if not verification["passed"]:
            raise RuntimeError("Stage A verification gate FAILED")

    tmp_out = args.output_dir.with_name(args.output_dir.name + ".tmp")
    tmp_out.mkdir(parents=True, exist_ok=False)
    summary = {
        "layer": args.through,
        "source": str(args.source_dir),
        "splits": {},
        "verification": verification,
        "preflight": preflight,
        "runtime_seconds": time.monotonic() - t0,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    for split, dataset in datasets.items():
        torch.save(dataset, tmp_out / f"{split}.pt")
        shutil.copy2(args.source_dir / f"{split}_manifest.json", tmp_out / f"{split}_manifest.json")
        summary["splits"][split] = {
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
            "elapsed_seconds": elapsed[split],
        }
    if (args.source_dir / "corpus_manifest.json").is_file():
        shutil.copy2(args.source_dir / "corpus_manifest.json", tmp_out / "corpus_manifest.json")
    (tmp_out / "summary.json").write_text(json.dumps(summary, indent=2))
    tmp_out.rename(args.output_dir)
    print(f"Published {args.output_dir} in {summary['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()

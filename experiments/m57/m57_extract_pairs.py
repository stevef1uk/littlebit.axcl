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
    Qwen2MLP,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

ROOT_DIR = Path("/workspace")
sys.path.insert(0, str(ROOT_DIR / "training"))

from extract_layer_activations import DEVICE, DTYPE, ROOT, TensorLoader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

EXPECTED_CONFIG_SHA256 = (
    "9051fe83840dcd3a0f7e9f5b3372fc3927419eb56983273eac2dc635a5da7eae"
)
EXPECTED_INDEX_SHA256 = (
    "425811015c8708208c9efc04c4cfae250c7927a1b04c99dda5a9121caf4bf77a"
)

SOURCE = ROOT_DIR / "training/activations/real_coding_v1"
OUT = ROOT_DIR / "training/activations/m57_l20_l21_real_coding_v1"

TARGETS = {
    "train": 32768,
    "validation": 4096,
    "test": 4096,
}


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_checkpoint() -> dict:
    ckpt = ROOT_DIR / ROOT
    cfg_sha = sha256_file(ckpt / "config.json")
    idx_sha = sha256_file(ckpt / "model.safetensors.index.json")
    assert cfg_sha == EXPECTED_CONFIG_SHA256, f"config.json sha256 mismatch: {cfg_sha}"
    assert idx_sha == EXPECTED_INDEX_SHA256, f"index sha256 mismatch: {idx_sha}"
    return {
        "checkpoint_path": str(ckpt),
        "config_sha256": cfg_sha,
        "model_safetensors_index_sha256": idx_sha,
        "tokenizer_json_sha256": sha256_file(ckpt / "tokenizer.json"),
        "tokenizer_config_sha256": sha256_file(ckpt / "tokenizer_config.json"),
    }


def load_corpus(tokenizer):
    corpus = {}
    seen_seq = set()
    file_hashes = {}

    for split, target in TARGETS.items():
        manifest = json.loads((SOURCE / f"{split}_manifest.json").read_text())
        records = []
        file_hashes[split] = set()
        offset = 0

        for record in manifest:
            raw = Path(record["path"]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            assert digest == record["sha256"], f"File hash mismatch: {record['path']}"
            file_hashes[split].add(digest)

            ids = tokenizer(
                raw.decode("utf-8"),
                add_special_tokens=False,
                verbose=False,
            )["input_ids"]

            start = record["token_start"]
            count = record["token_count"]
            chunk = ids[start : start + count]
            assert len(chunk) == count
            assert offset == record["activation_offset"]

            seq_sha = hashlib.sha256(json.dumps(chunk).encode()).hexdigest()
            assert seq_sha == record["sequence_sha256"]
            assert seq_sha not in seen_seq
            seen_seq.add(seq_sha)

            records.append({"offset": offset, "count": count, "ids": chunk})
            offset += count

        assert offset == target
        corpus[split] = records
        print(f"{split}: {offset} tokens, {len(records)} sequences verified", flush=True)

    assert not (file_hashes["train"] & file_hashes["validation"])
    assert not (file_hashes["train"] & file_hashes["test"])
    assert not (file_hashes["validation"] & file_hashes["test"])
    return corpus, file_hashes


@torch.inference_mode()
def initialize_residuals(loader, config, corpus):
    embedding = loader.get("model.embed_tokens.weight").to(DEVICE, DTYPE)
    residuals = {}
    for split, target in TARGETS.items():
        result = torch.empty((target, config.hidden_size), dtype=DTYPE)
        for record in corpus[split]:
            offset = record["offset"]
            count = record["count"]
            ids = torch.as_tensor(record["ids"], dtype=torch.long, device=DEVICE).reshape(1, -1)
            hidden = F.embedding(ids, embedding)
            result[offset : offset + count] = hidden.squeeze(0).cpu()
        residuals[split] = result
    del embedding
    torch.cuda.empty_cache()
    return residuals


@torch.inference_mode()
def execute_block(layer: int, loader: TensorLoader, config, corpus, residuals, rope):
    prefix = f"model.layers.{layer}"
    attention = loader.load_module(Qwen2Attention(config, layer_idx=layer), prefix + ".self_attn")
    input_norm = loader.load_module(
        Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        prefix + ".input_layernorm",
    )
    post_norm = loader.load_module(
        Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        prefix + ".post_attention_layernorm",
    )
    mlp = loader.load_module(Qwen2MLP(config), prefix + ".mlp")

    next_residuals = {}
    for split, target in TARGETS.items():
        output = torch.empty((target, config.hidden_size), dtype=DTYPE)
        for record in corpus[split]:
            offset = record["offset"]
            count = record["count"]
            hidden = residuals[split][offset : offset + count].unsqueeze(0).to(DEVICE)

            positions = torch.arange(count, device=DEVICE).unsqueeze(0)
            position_embeddings = rope(hidden, positions)

            mask = torch.full(
                (count, count),
                torch.finfo(DTYPE).min,
                device=DEVICE,
                dtype=DTYPE,
            )
            mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)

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
            hidden = hidden + mlp(activations)
            output[offset : offset + count] = hidden.squeeze(0).cpu()

        assert torch.isfinite(output).all()
        next_residuals[split] = output

    del attention, input_norm, post_norm, mlp
    torch.cuda.empty_cache()
    return next_residuals


def tensor_stats(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "storage_mib": t.numel() * t.element_size() / (2**20),
        "min": t.min().item(),
        "max": t.max().item(),
        "mean": t.mean().item(),
        "std": t.std().item(),
        "rms": t.square().mean().sqrt().item(),
    }


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing M57 directory: {OUT}")

    t0 = time.perf_counter()
    ckpt_info = verify_checkpoint()
    print("Verified vanilla checkpoint:", json.dumps(ckpt_info, indent=2), flush=True)

    ckpt_path = ROOT_DIR / ROOT
    config = AutoConfig.from_pretrained(ckpt_path, local_files_only=True)
    config._attn_implementation = "eager"
    assert config.num_hidden_layers == 48
    assert config.hidden_size == 5120

    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, local_files_only=True)
    loader = TensorLoader(ckpt_path)

    corpus, file_hashes = load_corpus(tokenizer)
    torch.cuda.reset_peak_memory_stats()
    residuals = initialize_residuals(loader, config, corpus)
    rope = Qwen2RotaryEmbedding(config, device=DEVICE).eval()

    saved_inputs = {}
    for layer in range(22):
        t_layer = time.perf_counter()
        if layer == 20:
            for split in TARGETS:
                saved_inputs[split] = residuals[split].float().clone()
            print("Captured Layer 20 block inputs (post-Layer 19 output).", flush=True)

        residuals = execute_block(layer, loader, config, corpus, residuals, rope)
        print(f"Layer {layer:02d} complete in {time.perf_counter() - t_layer:.2f}s", flush=True)

    saved_targets = {split: residuals[split].float() for split in TARGETS}
    print("Captured Layer 21 block outputs (post-Layer 21 MLP+residual).", flush=True)

    tmp_out = OUT.with_name(OUT.name + ".tmp")
    assert not tmp_out.exists()
    tmp_out.mkdir(parents=True)

    meta = {
        "experiment": "M57",
        "capture_points": {
            "input": "Hidden state immediately before original Layer 20 (output of Layer 19 full block)",
            "target": "Hidden state immediately after original Layer 21 (after Layer 21 MLP + residual)",
        },
        "source_corpus": str(SOURCE),
        "checkpoint": ckpt_info,
        "execution_dtype": str(DTYPE),
        "saved_dtype": "torch.float32",
        "allow_tf32": False,
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / (2**20),
        "elapsed_seconds": time.perf_counter() - t0,
        "splits": {},
    }

    for split in TARGETS:
        inp = saved_inputs[split]
        tgt = saved_targets[split]
        assert torch.isfinite(inp).all()
        assert torch.isfinite(tgt).all()
        assert not torch.equal(inp, tgt)

        inp_path = tmp_out / f"{split}_input.pt"
        tgt_path = tmp_out / f"{split}_target.pt"
        torch.save(inp, inp_path)
        torch.save(tgt, tgt_path)

        manifest_name = f"{split}_manifest.json"
        shutil.copy2(SOURCE / manifest_name, tmp_out / manifest_name)

        meta["splits"][split] = {
            "tokens": len(inp),
            "sequences": len(corpus[split]),
            "source_files": len(file_hashes[split]),
            "input": tensor_stats(inp),
            "target": tensor_stats(tgt),
            "input_sha256": sha256_file(inp_path),
            "target_sha256": sha256_file(tgt_path),
            "manifest_sha256": sha256_file(tmp_out / manifest_name),
        }

    shutil.copy2(SOURCE / "corpus_manifest.json", tmp_out / "corpus_manifest.json")
    (tmp_out / "metadata.json").write_text(json.dumps(meta, indent=2))
    tmp_out.replace(OUT)
    print(f"Saved M57 paired dataset to {OUT} in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()

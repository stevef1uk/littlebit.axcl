import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file


SRC = Path("/workspace/checkpoints/Qwen2.5-Coder-14B-Instruct")
DST = Path("/workspace/checkpoints/m62_qwen14b_38l_probe")
NUM_LAYERS = 38
PROBE_VOCAB = 256
LAYERS_PER_SHARD = 8


def main():
    DST.mkdir(parents=True, exist_ok=True)
    index = json.loads((SRC / "model.safetensors.index.json").read_text())
    src_map = index["weight_map"]

    # Organize into deterministic layer shards to keep each shard ~4.4 GB
    groups = []
    for start in range(0, NUM_LAYERS, LAYERS_PER_SHARD):
        end = min(start + LAYERS_PER_SHARD, NUM_LAYERS)
        names = []
        for l in range(start, end):
            prefix = f"model.layers.{l}."
            names.extend(sorted(k for k in src_map if k.startswith(prefix)))
        if start == 0:
            names.append("model.embed_tokens.weight")
        if end == NUM_LAYERS:
            names.extend(["model.norm.weight", "lm_head.weight"])
        groups.append(names)

    num_shards = len(groups)
    weight_map = {}
    total_bytes = 0
    total_tensors = 0

    for idx, names in enumerate(groups, start=1):
        shard_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        by_src = {}
        for name in names:
            by_src.setdefault(src_map[name], []).append(name)

        shard_tensors = {}
        for src_shard, tensor_names in sorted(by_src.items()):
            with safe_open(str(SRC / src_shard), framework="pt", device="cpu") as f:
                for name in tensor_names:
                    t = f.get_tensor(name)
                    if name in ("model.embed_tokens.weight", "lm_head.weight"):
                        t = t[:PROBE_VOCAB].contiguous()
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite tensor: {name}")
                    shard_tensors[name] = t
                    weight_map[name] = shard_name
                    total_bytes += t.numel() * t.element_size()
                    total_tensors += 1

        save_file(shard_tensors, str(DST / shard_name), metadata={"format": "pt"})
        print(f"Wrote {shard_name}: {len(shard_tensors)} tensors")

    expected_count = NUM_LAYERS * 12 + 3
    if total_tensors != expected_count:
        raise RuntimeError(f"Expected {expected_count} tensors, got {total_tensors}")

    out_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (DST / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2) + "\n")

    cfg = json.loads((SRC / "config.json").read_text())
    cfg["num_hidden_layers"] = NUM_LAYERS
    cfg["max_window_layers"] = NUM_LAYERS
    cfg["vocab_size"] = PROBE_VOCAB
    cfg["bos_token_id"] = 1
    cfg["eos_token_id"] = 2
    (DST / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for fname in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ):
        src_f = SRC / fname
        if src_f.exists():
            shutil.copy2(src_f, DST / fname)

    gen_cfg_path = DST / "generation_config.json"
    if gen_cfg_path.exists():
        gcfg = json.loads(gen_cfg_path.read_text())
        gcfg["bos_token_id"] = 1
        gcfg["eos_token_id"] = [2]
        gen_cfg_path.write_text(json.dumps(gcfg, indent=2) + "\n")

    print(
        f"Created {NUM_LAYERS}-layer probe at {DST}: "
        f"{total_tensors} tensors, {total_bytes} bytes ({total_bytes / 2**30:.2f} GiB)"
    )


if __name__ == "__main__":
    main()

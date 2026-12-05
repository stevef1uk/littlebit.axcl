import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file


SRC = Path("/workspace/checkpoints/Qwen2.5-Coder-14B-Instruct")
DST = Path("/workspace/checkpoints/m61_qwen14b_2layer_probe")
PROBE_VOCAB = 256


def main():
    DST.mkdir(parents=True, exist_ok=True)
    index = json.loads((SRC / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    wanted = {}
    for name, shard in weight_map.items():
        if (
            name.startswith("model.layers.0.")
            or name.startswith("model.layers.1.")
            or name in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")
        ):
            wanted.setdefault(shard, []).append(name)

    tensors = {}
    for shard, names in sorted(wanted.items()):
        with safe_open(str(SRC / shard), framework="pt", device="cpu") as f:
            for name in names:
                t = f.get_tensor(name)
                if name in ("model.embed_tokens.weight", "lm_head.weight"):
                    t = t[:PROBE_VOCAB].contiguous()
                if not torch.isfinite(t).all():
                    raise RuntimeError(f"Non-finite tensor: {name}")
                tensors[name] = t

    expected_count = 2 * 12 + 3  # 12 per layer + norm + embed + lm_head = 27
    if len(tensors) != expected_count:
        raise RuntimeError(f"Expected {expected_count} tensors, got {len(tensors)}: {sorted(tensors)}")

    save_file(tensors, str(DST / "model.safetensors"), metadata={"format": "pt"})

    cfg = json.loads((SRC / "config.json").read_text())
    cfg["num_hidden_layers"] = 2
    cfg["max_window_layers"] = 2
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

    sz = (DST / "model.safetensors").stat().st_size
    print(f"Created 2-layer probe at {DST}: {len(tensors)} tensors, model.safetensors={sz} bytes ({sz / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()

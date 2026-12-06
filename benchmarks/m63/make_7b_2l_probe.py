import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file

SRC = Path("/workspace/checkpoints/m31_qwen7b_rtn_int4")
DST = Path("/workspace/checkpoints/m63_qwen7b_2l_probe")
PROBE_VOCAB = 256


def main():
    DST.mkdir(parents=True, exist_ok=True)
    tensors = {}
    with safe_open(str(SRC / "model.safetensors"), framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            if (
                name.startswith("model.layers.0.")
                or name.startswith("model.layers.1.")
                or name in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")
            ):
                t = f.get_tensor(name)
                if name in ("model.embed_tokens.weight", "lm_head.weight"):
                    t = t[:PROBE_VOCAB].contiguous()
                if t.is_floating_point() and not torch.isfinite(t).all():
                    raise RuntimeError(f"Non-finite tensor: {name}")
                tensors[name] = t

    expected = 2 * 33 + 3  # 69 tensors
    if len(tensors) != expected:
        raise RuntimeError(f"Expected {expected} tensors, got {len(tensors)}")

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
        "QUANTIZATION.txt",
    ):
        src_f = SRC / fname
        if src_f.exists():
            shutil.copy2(src_f, DST / fname)

    gen_cfg = DST / "generation_config.json"
    if gen_cfg.exists():
        gcfg = json.loads(gen_cfg.read_text())
        gcfg["bos_token_id"] = 1
        gcfg["eos_token_id"] = [2]
        gen_cfg.write_text(json.dumps(gcfg, indent=2) + "\n")

    sz = (DST / "model.safetensors").stat().st_size
    print(f"Created 2-layer 7B GPTQ probe at {DST}: {len(tensors)} tensors, {sz / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()

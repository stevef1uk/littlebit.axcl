#!/usr/bin/env python3
"""Stage self-contained local HF repo for Qwen2.5-Coder-7B-Instruct 8K (M63)."""

import os
import shutil
from pathlib import Path

ROOT = Path("/home/stevef/dev/littlebit.axcl")
RELEASE = ROOT / "release"

TOKENIZER_FILES = [
    "LICENSE",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def link_file(src: Path, dst: Path):
    if not src.is_file():
        raise FileNotFoundError(f"Missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def copy_file(src: Path, dst: Path):
    if not src.is_file():
        raise FileNotFoundError(f"Missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def link_tree_bins(src_dir: Path, dst_dir: Path):
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source dir: {src_dir}")
    count = 0
    for p in sorted(src_dir.rglob("*")):
        if p.is_file():
            if p.name == "SHA256SUMS":
                continue
            if p.suffix not in (".bin", ".json"):
                raise ValueError(f"Unexpected file in {src_dir}: {p}")
            rel = p.relative_to(src_dir)
            link_file(p, dst_dir / rel)
            count += 1
    return count


def link_tokenizer(src_ckpt: Path, dst_tok: Path):
    for name in TOKENIZER_FILES:
        link_file(src_ckpt / name, dst_tok / name)


def build_7b_8k_repo():
    out = RELEASE / "hf_qwen25_coder_7b_ax8850_8k"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Top-level Apache-2.0 LICENSE
    copy_file(ROOT / "checkpoints/Qwen2.5-Coder-7B-Instruct/LICENSE", out / "LICENSE")

    # 7B M63 NPU 8K target (28 layers + qwen2_post)
    t_dst = out / "m63_7b_28l_m6_ctx8192"
    t_src = ROOT / "compiled/m63_7b_28l_m6_ctx8192"
    for i in range(28):
        link_file(t_src / f"qwen2_p6_l{i}_together.axmodel", t_dst / f"qwen2_p6_l{i}_together.axmodel")
    link_file(t_src / "qwen2_post.axmodel", t_dst / "qwen2_post.axmodel")
    embed_7b = ROOT / "models/qwen_coder_7b_s4_ctx2048/model.embed_tokens.weight.bfloat16.bin"
    assert embed_7b.stat().st_size == 1_089_994_752
    link_file(embed_7b, t_dst / "model.embed_tokens.weight.bfloat16.bin")
    link_tokenizer(ROOT / "checkpoints/Qwen2.5-Coder-7B-Instruct", t_dst / "tokenizer")

    # CPU INT4 0.5B draft + BF16 embed + tokenizer
    link_tree_bins(ROOT / "models/cpu_draft_05b_int4", out / "cpu_draft_05b_int4")
    d05_dst = out / "qwen_coder_05b_s4_ctx1024"
    embed_05b = ROOT / "compiled/qwen_coder_05b_s4_p8/model.embed_tokens.weight.bfloat16.bin"
    assert embed_05b.stat().st_size == 272_269_312
    link_file(embed_05b, d05_dst / "model.embed_tokens.weight.bfloat16.bin")
    link_tokenizer(ROOT / "checkpoints/Qwen2.5-Coder-0.5B-Instruct", d05_dst / "tokenizer")
    return out


def verify_tree(tree: Path):
    files = []
    total_bytes = 0
    for p in sorted(tree.rglob("*")):
        if p.is_symlink() and not p.exists():
            raise RuntimeError(f"Broken symlink: {p}")
        if p.is_file():
            if p.suffix == ".log" or p.name.startswith("libaxcl"):
                raise RuntimeError(f"Forbidden file staged: {p}")
            files.append(p)
            total_bytes += p.stat().st_size
    print(f"{tree.name}: files={len(files)} total_bytes={total_bytes:,} ({total_bytes / (1024**3):.2f} GiB)")


if __name__ == "__main__":
    p7_8k = build_7b_8k_repo()
    verify_tree(p7_8k)

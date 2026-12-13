import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

ROOT_DIR = Path("/workspace")
sys.path.insert(0, str(ROOT_DIR / "training"))

from extract_layer_activations import DEVICE, ROOT, TensorLoader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DATA_DIR = ROOT_DIR / "training/activations/m57_l20_l21_real_coding_v1"
OUT_DIR = ROOT_DIR / "experiments/m57"
CKPT_DIR = OUT_DIR / "checkpoints"


def load_split(split: str):
    inp = torch.load(DATA_DIR / f"{split}_input.pt", map_location="cpu", weights_only=True)
    tgt = torch.load(DATA_DIR / f"{split}_target.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((DATA_DIR / f"{split}_manifest.json").read_text())
    seqs = []
    for rec in manifest:
        off = rec["activation_offset"]
        cnt = rec["token_count"]
        seqs.append((inp[off : off + cnt], tgt[off : off + cnt]))
    return seqs


def make_causal_mask(count: int, dtype: torch.dtype, device: str):
    mask = torch.full((count, count), torch.finfo(dtype).min, device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def run_single_block(block, rope, seqs, dtype=torch.bfloat16):
    block.eval()
    preds = []
    rel_l2_all = []
    cos_all = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for inp_cpu, tgt_cpu in seqs:
        count = inp_cpu.shape[0]
        x = inp_cpu.unsqueeze(0).to(device=DEVICE, dtype=dtype)
        y = tgt_cpu.to(device=DEVICE, dtype=torch.float32)
        positions = torch.arange(count, device=DEVICE).unsqueeze(0)
        pos_emb = rope(x, positions)
        mask = make_causal_mask(count, dtype, DEVICE)

        pred = block(
            hidden_states=x,
            attention_mask=mask,
            position_ids=positions,
            position_embeddings=pos_emb,
            use_cache=False,
        )[0].squeeze(0)
        preds.append(pred.cpu())

        pred_f = pred.float()
        diff_norm = torch.linalg.vector_norm(pred_f - y, dim=-1)
        tgt_norm = torch.linalg.vector_norm(y, dim=-1).clamp_min(1e-8)
        rel_l2_all.append((diff_norm / tgt_norm).cpu())
        cos_all.append(F.cosine_similarity(pred_f, y, dim=-1).cpu())

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    rel_l2 = torch.cat(rel_l2_all)
    cos = torch.cat(cos_all)
    metrics = {
        "tokens": int(rel_l2.numel()),
        "sequences": len(seqs),
        "rel_l2_mean": rel_l2.mean().item(),
        "rel_l2_p95": torch.quantile(rel_l2, 0.95).item(),
        "cos_mean": cos.mean().item(),
        "cos_p05": torch.quantile(cos, 0.05).item(),
        "elapsed_seconds": elapsed,
        "tokens_per_sec": int(rel_l2.numel()) / elapsed,
    }
    return preds, metrics


@torch.inference_mode()
def stream_tail_and_lm_head(loader, config, rope, seqs_hidden_dict):
    """Stream layers 22..47 + norm + lm_head once across all candidate hidden lists."""
    # seqs_hidden_dict: {name: [tensor(seq_len, 5120) cpu bf16, ...]}
    state = {
        name: [t.clone() for t in lst]
        for name, lst in seqs_hidden_dict.items()
    }

    for layer_idx in range(22, config.num_hidden_layers):
        layer = Qwen2DecoderLayer(config, layer_idx=layer_idx)
        prefix = f"model.layers.{layer_idx}."
        layer.load_state_dict({k: loader.get(prefix + k) for k in layer.state_dict()}, strict=True)
        layer = layer.to(device=DEVICE, dtype=torch.bfloat16).eval()

        for name, lst in state.items():
            for i, h_cpu in enumerate(lst):
                count = h_cpu.shape[0]
                x = h_cpu.unsqueeze(0).to(device=DEVICE, dtype=torch.bfloat16)
                positions = torch.arange(count, device=DEVICE).unsqueeze(0)
                pos_emb = rope(x, positions)
                mask = make_causal_mask(count, torch.bfloat16, DEVICE)
                out = layer(
                    hidden_states=x,
                    attention_mask=mask,
                    position_ids=positions,
                    position_embeddings=pos_emb,
                    use_cache=False,
                )[0].squeeze(0)
                lst[i] = out.cpu()
        del layer
        torch.cuda.empty_cache()

    norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict({"weight": loader.get("model.norm.weight")}, strict=True)
    norm = norm.to(device=DEVICE, dtype=torch.bfloat16).eval()

    lm_head_w = loader.get("lm_head.weight").to(device=DEVICE, dtype=torch.bfloat16)

    # Compute logits per sequence and compare against teacher
    teacher_lst = state["teacher"]
    results = {}
    for name, lst in state.items():
        if name == "teacher":
            continue
        rel_divs = []
        agrees = []
        for h_stu, h_tea in zip(lst, teacher_lst):
            xs = norm(h_stu.to(device=DEVICE, dtype=torch.bfloat16))
            xt = norm(h_tea.to(device=DEVICE, dtype=torch.bfloat16))
            ls = F.linear(xs, lm_head_w).float()
            lt = F.linear(xt, lm_head_w).float()

            div = torch.linalg.vector_norm(ls - lt, dim=-1) / torch.linalg.vector_norm(lt, dim=-1).clamp_min(1e-8)
            rel_divs.append(div.cpu())
            agrees.append((ls.argmax(dim=-1) == lt.argmax(dim=-1)).float().cpu())

        rel_div = torch.cat(rel_divs)
        agree = torch.cat(agrees)
        results[name] = {
            "tokens": int(agree.numel()),
            "logit_rel_div_mean": rel_div.mean().item(),
            "logit_rel_div_p95": torch.quantile(rel_div, 0.95).item(),
            "next_token_agreement": agree.mean().item(),
        }

    del norm, lm_head_w
    torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def benchmark_teacher_two_blocks(loader, config, rope, seqs):
    l20 = Qwen2DecoderLayer(config, layer_idx=20)
    l20.load_state_dict({k: loader.get(f"model.layers.20.{k}") for k in l20.state_dict()}, strict=True)
    l20 = l20.to(device=DEVICE, dtype=torch.bfloat16).eval()

    l21 = Qwen2DecoderLayer(config, layer_idx=21)
    l21.load_state_dict({k: loader.get(f"model.layers.21.{k}") for k in l21.state_dict()}, strict=True)
    l21 = l21.to(device=DEVICE, dtype=torch.bfloat16).eval()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tokens = 0
    for inp_cpu, _ in seqs:
        count = inp_cpu.shape[0]
        tokens += count
        x = inp_cpu.unsqueeze(0).to(device=DEVICE, dtype=torch.bfloat16)
        positions = torch.arange(count, device=DEVICE).unsqueeze(0)
        pos_emb = rope(x, positions)
        mask = make_causal_mask(count, torch.bfloat16, DEVICE)
        h = l20(hidden_states=x, attention_mask=mask, position_ids=positions, position_embeddings=pos_emb, use_cache=False)[0]
        _ = l21(hidden_states=h, attention_mask=mask, position_ids=positions, position_embeddings=pos_emb, use_cache=False)[0]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (2**20)
    del l20, l21
    torch.cuda.empty_cache()
    return {
        "tokens": tokens,
        "elapsed_seconds": elapsed,
        "tokens_per_sec": tokens / elapsed,
        "peak_gpu_mib": peak_mib,
    }


def main():
    ckpt_path = ROOT_DIR / ROOT
    config = AutoConfig.from_pretrained(ckpt_path, local_files_only=True)
    config._attn_implementation = "eager"
    loader = TensorLoader(ckpt_path)
    rope = Qwen2RotaryEmbedding(config, device=DEVICE).eval()

    base_block = Qwen2DecoderLayer(config, layer_idx=20)
    base_block.load_state_dict(torch.load(CKPT_DIR / "baseline_layer21_init.pt", map_location="cpu", weights_only=True))
    base_block = base_block.to(device=DEVICE, dtype=torch.bfloat16).eval()

    trained_block = Qwen2DecoderLayer(config, layer_idx=20)
    trained_block.load_state_dict(torch.load(CKPT_DIR / "best_validation.pt", map_location="cpu", weights_only=True))
    trained_block = trained_block.to(device=DEVICE, dtype=torch.bfloat16).eval()

    report = {
        "hidden_state": {},
        "logits_and_agreement": {},
        "runtime_comparison": {},
    }

    for split in ["train", "validation", "test"]:
        seqs = load_split(split)
        base_preds, base_m = run_single_block(base_block, rope, seqs)
        trn_preds, trn_m = run_single_block(trained_block, rope, seqs)
        report["hidden_state"][split] = {
            "baseline_l21_init": base_m,
            "trained_block": trn_m,
        }
        print(f"[Hidden {split}] baseline rel_l2={base_m['rel_l2_mean']:.5f} cos={base_m['cos_mean']:.6f} | "
              f"trained rel_l2={trn_m['rel_l2_mean']:.5f} (p95={trn_m['rel_l2_p95']:.5f}) cos={trn_m['cos_mean']:.6f}",
              flush=True)

        if split in ("validation", "test"):
            teacher_targets = [tgt.bfloat16() for _, tgt in seqs]
            logit_res = stream_tail_and_lm_head(
                loader, config, rope,
                {
                    "teacher": teacher_targets,
                    "baseline_l21_init": base_preds,
                    "trained_block": trn_preds,
                },
            )
            report["logits_and_agreement"][split] = logit_res
            print(f"[Logits {split}] baseline div={logit_res['baseline_l21_init']['logit_rel_div_mean']:.5f} "
                  f"agree={logit_res['baseline_l21_init']['next_token_agreement']:.4f} | "
                  f"trained div={logit_res['trained_block']['logit_rel_div_mean']:.5f} "
                  f"(p95={logit_res['trained_block']['logit_rel_div_p95']:.5f}) "
                  f"agree={logit_res['trained_block']['next_token_agreement']:.4f}",
                  flush=True)

    # Runtime & memory benchmark on test split (1-block vs 2-block teacher)
    test_seqs = load_split("test")
    torch.cuda.reset_peak_memory_stats()
    _, single_m = run_single_block(trained_block, rope, test_seqs)
    single_peak = torch.cuda.max_memory_allocated() / (2**20)
    del base_block, trained_block
    torch.cuda.empty_cache()

    teacher_m = benchmark_teacher_two_blocks(loader, config, rope, test_seqs)
    report["runtime_comparison"]["test_split"] = {
        "teacher_two_blocks": teacher_m,
        "student_one_block": {
            "tokens": single_m["tokens"],
            "elapsed_seconds": single_m["elapsed_seconds"],
            "tokens_per_sec": single_m["tokens_per_sec"],
            "peak_gpu_mib": single_peak,
        },
    }

    (OUT_DIR / "eval_metrics.json").write_text(json.dumps(report, indent=2))
    print("Saved eval_metrics.json", flush=True)


if __name__ == "__main__":
    main()

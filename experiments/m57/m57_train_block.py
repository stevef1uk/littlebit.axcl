import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RotaryEmbedding,
)

ROOT_DIR = Path("/workspace")
sys.path.insert(0, str(ROOT_DIR / "training"))

from extract_layer_activations import DEVICE, ROOT, TensorLoader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SEED = 2029
EPOCHS = 40
GRAD_ACCUM = 4
LR = 3e-5
MIN_LR = 1e-6
WEIGHT_DECAY = 0.01
PATIENCE = 6

DATA_DIR = ROOT_DIR / "training/activations/m57_l20_l21_real_coding_v1"
OUT_DIR = ROOT_DIR / "experiments/m57"
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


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


def load_layer21_into_block(block: Qwen2DecoderLayer, loader: TensorLoader):
    prefix = "model.layers.21."
    state = {name: loader.get(prefix + name) for name in block.state_dict()}
    block.load_state_dict(state, strict=True)


@torch.inference_mode()
def evaluate_split(block, rope, seqs, dtype=torch.bfloat16):
    block.eval()
    rel_l2_all = []
    cos_all = []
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
        )[0].squeeze(0).float()

        diff_norm = torch.linalg.vector_norm(pred - y, dim=-1)
        tgt_norm = torch.linalg.vector_norm(y, dim=-1).clamp_min(1e-8)
        rel_l2_all.append((diff_norm / tgt_norm).cpu())
        cos_all.append(F.cosine_similarity(pred, y, dim=-1).cpu())

    rel_l2 = torch.cat(rel_l2_all)
    cos = torch.cat(cos_all)
    return {
        "tokens": int(rel_l2.numel()),
        "rel_l2_mean": rel_l2.mean().item(),
        "rel_l2_p95": torch.quantile(rel_l2, 0.95).item(),
        "cos_mean": cos.mean().item(),
        "cos_p05": torch.quantile(cos, 0.05).item(),
    }


def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    ckpt_path = ROOT_DIR / ROOT
    config = AutoConfig.from_pretrained(ckpt_path, local_files_only=True)
    config._attn_implementation = "eager"

    loader = TensorLoader(ckpt_path)
    block = Qwen2DecoderLayer(config, layer_idx=20)
    load_layer21_into_block(block, loader)

    # Save untrained Layer-21-initialized baseline in native bf16
    baseline_path = CKPT_DIR / "baseline_layer21_init.pt"
    torch.save({k: v.bfloat16().cpu() for k, v in block.state_dict().items()}, baseline_path)

    rope = Qwen2RotaryEmbedding(config, device=DEVICE).eval()

    train_seqs = load_split("train")
    val_seqs = load_split("validation")

    # Evaluate untrained baseline on train & validation (in bf16)
    block_bf16 = block.to(device=DEVICE, dtype=torch.bfloat16)
    base_train = evaluate_split(block_bf16, rope, train_seqs, dtype=torch.bfloat16)
    base_val = evaluate_split(block_bf16, rope, val_seqs, dtype=torch.bfloat16)
    print("Untrained L21-init baseline (train):", json.dumps(base_train), flush=True)
    print("Untrained L21-init baseline (val):", json.dumps(base_val), flush=True)

    # Train in float32 master weights with bf16 autocast
    block = block.to(device=DEVICE, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        block.parameters(),
        lr=LR,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )

    steps_per_epoch = math.ceil(len(train_seqs) / GRAD_ACCUM)
    total_steps = EPOCHS * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=MIN_LR
    )

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    best_val_l2 = base_val["rel_l2_mean"]
    best_epoch = 0
    no_improve = 0
    history = []

    best_path = CKPT_DIR / "best_validation.pt"
    torch.save({k: v.bfloat16().cpu() for k, v in block.state_dict().items()}, best_path)

    rng = torch.Generator().manual_seed(SEED)

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        block.train()
        perm = torch.randperm(len(train_seqs), generator=rng).tolist()
        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_tokens = 0

        for step_idx, seq_idx in enumerate(perm):
            inp_cpu, tgt_cpu = train_seqs[seq_idx]
            count = inp_cpu.shape[0]
            x = inp_cpu.unsqueeze(0).to(device=DEVICE, dtype=torch.bfloat16)
            y = tgt_cpu.to(device=DEVICE, dtype=torch.float32)
            positions = torch.arange(count, device=DEVICE).unsqueeze(0)
            pos_emb = rope(x, positions)
            mask = make_causal_mask(count, torch.bfloat16, DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = block(
                    hidden_states=x,
                    attention_mask=mask,
                    position_ids=positions,
                    position_embeddings=pos_emb,
                    use_cache=False,
                )[0].squeeze(0)

            pred_f = pred.float()
            sq_err = (pred_f - y).square().sum(dim=-1)
            tgt_sq = y.square().sum(dim=-1).clamp_min(1e-8)
            loss = (sq_err / tgt_sq).mean()

            ep_loss_sum += loss.item() * count
            ep_tokens += count

            is_last = (step_idx + 1) == len(perm)
            accum_denom = (len(perm) % GRAD_ACCUM or GRAD_ACCUM) if (is_last and (step_idx + 1) % GRAD_ACCUM != 0) else GRAD_ACCUM
            (loss / accum_denom).backward()

            if ((step_idx + 1) % GRAD_ACCUM == 0) or is_last:
                torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Evaluate in bf16 (matching deployment dtype)
        block_eval = Qwen2DecoderLayer(config, layer_idx=20)
        block_eval.load_state_dict({k: v.bfloat16() for k, v in block.state_dict().items()})
        block_eval = block_eval.to(device=DEVICE, dtype=torch.bfloat16)
        val_metrics = evaluate_split(block_eval, rope, val_seqs, dtype=torch.bfloat16)
        del block_eval

        train_loss = ep_loss_sum / ep_tokens
        lr_now = scheduler.get_last_lr()[0]
        rec = {
            "epoch": epoch,
            "train_rel_l2_sq": train_loss,
            "val_rel_l2_mean": val_metrics["rel_l2_mean"],
            "val_rel_l2_p95": val_metrics["rel_l2_p95"],
            "val_cos_mean": val_metrics["cos_mean"],
            "lr": lr_now,
            "epoch_seconds": time.perf_counter() - t_ep,
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.6f} | "
            f"val_rel_l2={val_metrics['rel_l2_mean']:.5f} (p95={val_metrics['rel_l2_p95']:.5f}) | "
            f"val_cos={val_metrics['cos_mean']:.6f} | lr={lr_now:.2e} | {rec['epoch_seconds']:.1f}s",
            flush=True,
        )

        if val_metrics["rel_l2_mean"] < best_val_l2 - 1e-5:
            best_val_l2 = val_metrics["rel_l2_mean"]
            best_epoch = epoch
            no_improve = 0
            torch.save({k: v.bfloat16().cpu() for k, v in block.state_dict().items()}, best_path)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).", flush=True)
                break

    total_time = time.perf_counter() - t_start
    train_summary = {
        "experiment": "M57",
        "seed": SEED,
        "epochs_configured": EPOCHS,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_rel_l2_mean": best_val_l2,
        "grad_accum": GRAD_ACCUM,
        "lr": LR,
        "min_lr": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "patience": PATIENCE,
        "training_seconds": total_time,
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / (2**20),
        "baseline_checkpoint": str(baseline_path),
        "best_checkpoint": str(best_path),
        "baseline_train": base_train,
        "baseline_val": base_val,
        "history": history,
    }
    (OUT_DIR / "train_summary.json").write_text(json.dumps(train_summary, indent=2))
    print(f"Training complete in {total_time:.2f}s. Best epoch={best_epoch}, val_rel_l2={best_val_l2:.5f}", flush=True)


if __name__ == "__main__":
    main()

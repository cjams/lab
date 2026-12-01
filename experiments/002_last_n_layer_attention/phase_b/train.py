"""Phase B trainer: from-scratch perf/FLOP comparison of depth-attention architectures."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_PHASE_B_DIR = Path(__file__).resolve().parent

if str(_PHASE_B_DIR) not in sys.path:
    sys.path.insert(0, str(_PHASE_B_DIR))

from dataset import get_val_chunks, prepare_or_load_tokens, sample_batch
from model import (
    MiniGPT,
    ModelConfig,
    count_parameters,
    estimate_train_flops_per_token,
)


@torch.no_grad()
def evaluate_model(
    model: MiniGPT,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate validation NLL, perplexity, top-1, and top-5 accuracy."""
    model.eval()
    n_seqs = val_x.shape[0]
    total_nll = 0.0
    top1_hits = 0
    top5_hits = 0
    total_tokens = 0

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        x = val_x[start:end].to(device)  # [batch, seq]
        y = val_y[start:end].to(device)  # [batch, seq]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x)  # [batch, seq, vocab]

        flat_logits = logits.float().reshape(-1, logits.shape[-1])  # [n_tokens, vocab]
        flat_y = y.reshape(-1)  # [n_tokens]

        total_nll += float(F.cross_entropy(flat_logits, flat_y, reduction="sum").item())
        top5 = flat_logits.topk(5, dim=-1).indices  # [n_tokens, 5]
        top1_hits += int((top5[:, 0] == flat_y).sum().item())
        top5_hits += int((top5 == flat_y.unsqueeze(-1)).any(dim=-1).sum().item())
        total_tokens += int(flat_y.shape[0])

    val_nll = total_nll / total_tokens
    model.train()

    return {
        "val_nll": round(val_nll, 5),
        "val_ppl": round(math.exp(min(val_nll, 20.0)), 3),
        "val_top1": round(top1_hits / total_tokens, 5),
        "val_top5": round(top5_hits / total_tokens, 5),
    }


@torch.no_grad()
def run_post_train_logit_lens(
    model: MiniGPT,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    n_last_layers: int = 4,
    max_seqs: int = 64,
    batch_size: int = 8,
    device: torch.device,
) -> dict[str, Any]:
    """Check logit-lens per-layer NLL & oracle on the last N layers of a trained Phase B model."""
    model.eval()
    n_seqs = min(max_seqs, val_x.shape[0])
    seq_len = val_x.shape[1]

    all_nll = torch.empty(n_last_layers, n_seqs, seq_len, dtype=torch.float32)
    all_corr = torch.empty(n_last_layers, n_seqs, seq_len, dtype=torch.bool)

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        x = val_x[start:end].to(device)  # [batch, seq]
        y = val_y[start:end].to(device)  # [batch, seq]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, layer_states = model.forward_hidden(x, return_layer_states=True)

        assert layer_states is not None
        tail = layer_states[-n_last_layers:]

        for offset, h in enumerate(tail):
            # h: [batch, seq, d_model]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model.lm_head(model.final_norm(h))  # [batch, seq, vocab]
            logits = logits.float()
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="none",
            ).view(end - start, seq_len)
            corr = logits.argmax(dim=-1) == y
            all_nll[offset, start:end] = nll.cpu()
            all_corr[offset, start:end] = corr.cpu()

    first_idx = model.cfg.n_layers - n_last_layers
    per_layer_nll = {first_idx + i: round(float(all_nll[i].mean()), 4) for i in range(n_last_layers)}
    per_layer_top1 = {
        first_idx + i: round(float(all_corr[i].float().mean()), 4) for i in range(n_last_layers)
    }
    oracle_nll = round(float(all_nll.min(dim=0).values.mean()), 4)
    oracle_top1 = round(float(all_corr.any(dim=0).float().mean()), 4)
    early_right_last_wrong = round(
        float((all_corr[:-1].any(dim=0) & ~all_corr[-1]).float().mean()), 4
    )

    model.train()

    return {
        "per_layer_nll": per_layer_nll,
        "per_layer_top1": per_layer_top1,
        "oracle_nll": oracle_nll,
        "oracle_top1": oracle_top1,
        "early_right_last_wrong": early_right_last_wrong,
    }


@torch.no_grad()
def capture_routing_samples(
    model: MiniGPT,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    device: torch.device,
    n_examples: int = 8,
) -> list[dict[str, Any]]:
    """Capture real validation tokens and their learned [n_heads, n_layers] depth weights."""
    if model.readout_router is None:
        return []

    model.eval()
    x = val_x[:4].to(device)  # [4, seq]
    y = val_y[:4].to(device)  # [4, seq]

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, layer_states = model.forward_hidden(x, return_layer_states=True)
        assert layer_states is not None
        tail = torch.stack(layer_states[-model.cfg.depth_window :], dim=2)
        # tail: [4, seq, n_layers, d_model]
        h_out, weights = model.readout_router(tail, return_weights=True)
        # h_out: [4, seq, d_model], weights: [4, seq, n_heads, n_layers]
        out_logits = model.lm_head(model.final_norm(h_out)).float()  # [4, seq, vocab]
        last_logits = model.lm_head(model.final_norm(tail[:, :, -1, :])).float()

    out_preds = out_logits.argmax(dim=-1)  # [4, seq]
    last_preds = last_logits.argmax(dim=-1)  # [4, seq]
    rescued = (out_preds == y) & (last_preds != y)  # [4, seq]

    # Pick up to n_examples/2 rescued tokens and n_examples/2 high-confidence tokens
    rescued_pos = rescued.nonzero(as_tuple=False).tolist()
    both_ok_pos = ((out_preds == y) & (last_preds == y)).nonzero(as_tuple=False).tolist()

    chosen: list[tuple[int, int, str]] = []

    for b_idx, t_idx in rescued_pos:
        if t_idx >= 12 and len(chosen) < n_examples // 2:
            chosen.append((b_idx, t_idx, "rescued"))

    for b_idx, t_idx in both_ok_pos:
        if t_idx >= 12 and len(chosen) < n_examples:
            chosen.append((b_idx, t_idx, "agreed"))

    samples: list[dict[str, Any]] = []

    for b_idx, t_idx, kind in chosen:
        # Per-layer solo top-1 predictions for this token
        per_layer_preds: list[int] = []

        for l_off in range(model.cfg.depth_window):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                l_logits = model.lm_head(model.final_norm(tail[b_idx, t_idx, l_off]))
            per_layer_preds.append(int(l_logits.argmax().item()))

        w_mat = weights[b_idx, t_idx].float().cpu().tolist()  # [n_heads, n_layers]
        samples.append(
            {
                "kind": kind,
                "context_ids": x[b_idx, max(0, t_idx - 12) : t_idx + 1].cpu().tolist(),
                "target_id": int(y[b_idx, t_idx].item()),
                "out_pred_id": int(out_preds[b_idx, t_idx].item()),
                "per_layer_pred_ids": per_layer_preds,
                "weights": [[round(v, 4) for v in row] for row in w_mat],
            }
        )

    model.train()

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B: From-scratch depth-attention pretrain.")
    parser.add_argument(
        "--arch",
        default="standard",
        choices=[
            "standard",
            "last_n_readout",
            "last_n_readout_rot",
            "block_attnres",
            "dca",
            "sliding_mh_attnres",
        ],
    )
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1408)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--depth-window", type=int, default=4)
    parser.add_argument("--depth-heads", type=int, default=16)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per accum step")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-seqs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--cache-dir", default=None, help="Directory holding train/val .bin files")
    parser.add_argument("--out-dir", default=None, help="Directory for output JSON reports")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    default_root = _PHASE_B_DIR.parent.parent.parent
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir is not None
        else default_root / "data" / "002_last_n_layer_attention" / "phase_b"
    )
    train_arr, val_arr = prepare_or_load_tokens(
        cache_dir=cache_dir,
        n_train_tokens=args.train_tokens,
        n_val_tokens=args.val_tokens,
        data_path=args.data_path,
    )
    val_x, val_y = get_val_chunks(val_arr, n_seqs=args.val_seqs, seq_len=args.seq_len)

    cfg = ModelConfig(
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        seq_len=args.seq_len,
        arch=args.arch,
        depth_window=args.depth_window,
        depth_heads=args.depth_heads,
        n_blocks=args.n_blocks,
    )

    raw_model = MiniGPT(cfg).to(device)
    total_params, non_embed_params = count_parameters(raw_model)
    flops_per_tok = estimate_train_flops_per_token(cfg, raw_model)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    print(
        f"Arch={cfg.arch} | total_params={total_params:,} (non_embed={non_embed_params:,}) | "
        f"FLOPs/tok={flops_per_tok / 1e6:.2f}M | tokens/step={tokens_per_step:,} | "
        f"total_tokens={args.steps * tokens_per_step / 1e6:.2f}M"
    )

    model: Any = torch.compile(raw_model) if args.compile else raw_model

    # Decoupled weight decay: only apply to 2D+ weight matrices
    decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    warmup_steps = max(1, int(0.05 * args.steps))
    eval_history: list[dict[str, Any]] = []
    train_wall_sec = 0.0

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with 5% linear warmup
        if step <= warmup_steps:
            lr_mult = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_mult

        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(args.grad_accum):
            x, y = sample_batch(
                train_arr,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                step_idx=(step - 1) * args.grad_accum + micro,
                seed=args.seed,
                device=device,
            )

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)

            assert loss is not None
            (loss / args.grad_accum).backward()
            step_loss += float(loss.detach().cpu()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()

        train_wall_sec += time.perf_counter() - t_step

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            tokens_seen = step * tokens_per_step
            cum_flops = tokens_seen * flops_per_tok
            tok_per_sec = tokens_seen / max(train_wall_sec, 1e-6)

            metrics = evaluate_model(
                raw_model,
                val_x,
                val_y,
                batch_size=args.batch_size,
                device=device,
            )
            record = {
                "step": step,
                "tokens_seen": tokens_seen,
                "cum_flops": cum_flops,
                "train_wall_sec": round(train_wall_sec, 2),
                "tok_per_sec": round(tok_per_sec, 1),
                "train_nll": round(step_loss, 5),
                **metrics,
            }
            eval_history.append(record)

            print(
                f"step {step:4d}/{args.steps} | tok={tokens_seen / 1e6:5.2f}M | "
                f"FLOPs={cum_flops / 1e15:5.2f}PF | t={train_wall_sec:6.1f}s "
                f"({tok_per_sec / 1e3:5.1f}k tok/s) | train={step_loss:.4f} | "
                f"val_nll={metrics['val_nll']:.4f} | ppl={metrics['val_ppl']:6.2f} | "
                f"top1={metrics['val_top1'] * 100:5.2f}%"
            )

    lens_diag = run_post_train_logit_lens(
        raw_model,
        val_x,
        val_y,
        n_last_layers=cfg.depth_window,
        device=device,
    )
    print(f"\nPost-train logit-lens diagnostic: {lens_diag}")

    routing_samples = capture_routing_samples(raw_model, val_x, val_y, device=device)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else default_root / "runs" / "002_last_n_layer_attention" / "phase_b"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"{cfg.arch}_L{cfg.n_layers}_D{cfg.d_model}_{stamp}.json"

    payload = {
        "timestamp_utc": stamp,
        "config": asdict(cfg),
        "args": vars(args),
        "total_params": total_params,
        "non_embed_params": non_embed_params,
        "flops_per_token": flops_per_tok,
        "eval_history": eval_history,
        "logit_lens_diag": lens_diag,
        "routing_samples": routing_samples,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Phase B report to {out_path}")


if __name__ == "__main__":
    main()

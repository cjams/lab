"""Experiment 002: Last-N Layer Attention Readout on a Frozen Pretrained LLM."""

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
from torch import nn

# Allow running directly via `uv run python experiments/002_last_n_layer_attention/run.py`
_EXP_DIR = Path(__file__).resolve().parent

if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from eval_utils import (
    HeadEvalResult,
    chunked_cross_entropy,
    evaluate_head,
    fit_optimal_temperature,
    run_oracle_diagnostic,
)
from heads import build_head
from lab_core import load_engine_model, repo_root

from data import ResidualDataset, discover_text_files, extract_or_load_cache

ALL_HEAD_KINDS = [
    "static_mix",
    "pseudo_query",
    "dynamic_depth_route",
    "dynamic_depth_gated",
    "seq_depth_route",
    "seq_depth",
]


def train_readout_head(
    model: Any,
    head: nn.Module,
    train_ds: ResidualDataset,
    *,
    n_layers: int,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    token_chunk_size: int = 1024,
) -> list[float]:
    """Train a readout head on cached frozen residuals with cosine LR decay."""
    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    if n_params == 0 or steps <= 0:
        return []

    device = model.device
    head.train()
    sliced = train_ds.slice_last_n(n_layers)  # [n_seqs, seq, n_layers, d_model]
    n_seqs = sliced.shape[0]

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    loss_history: list[float] = []

    for step in range(1, steps + 1):
        # Cosine schedule with 10% linear warmup
        warmup = max(1, steps // 10)

        if step <= warmup:
            lr_mult = step / warmup
        else:
            progress = (step - warmup) / max(1, steps - warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        for group in optimizer.param_groups:
            group["lr"] = lr * lr_mult

        idx = torch.randint(0, n_seqs, (batch_size,), generator=gen)  # [batch]
        res_batch = sliced[idx].to(device=device, dtype=torch.float32)
        # res_batch: [batch, seq, n_layers, d_model]
        t_batch = train_ds.targets[idx].to(device)  # [batch, seq]

        optimizer.zero_grad(set_to_none=True)
        h_out, _ = head(res_batch, return_weights=False)  # [batch, seq, d_model]
        temp_attr = getattr(head, "temperature", None)
        loss = chunked_cross_entropy(
            model,
            h_out,
            t_batch,
            token_chunk_size=token_chunk_size,
            temperature=temp_attr,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
        optimizer.step()

        loss_val = float(loss.detach().cpu())
        loss_history.append(loss_val)

        if step == 1 or step % max(1, steps // 4) == 0 or step == steps:
            print(f"    step {step:4d}/{steps} | train_nll={loss_val:.4f}")

    return loss_history


def format_summary_table(results: list[HeadEvalResult]) -> str:
    """Format a compact monospace summary table of all evaluated heads."""
    header = (
        f"{'head':<22} {'N':>2} {'params':>9} {'tau':>5} {'val_nll':>8} {'d_nll':>8} "
        f"{'ppl':>7} {'top1':>7} {'top5':>7} {'rescue':>7} {'regr':>7} {'net':>6} {'ent':>6}"
    )
    lines = [header, "-" * len(header)]

    for r in results:
        ent_str = f"{r.mean_weight_entropy:6.3f}" if r.mean_weight_entropy is not None else "   n/a"
        lines.append(
            f"{r.kind:<22} {r.n_layers:>2} {r.n_params:>9,} {r.temperature:>5.2f} "
            f"{r.val_nll:>8.4f} {r.delta_nll_vs_last:>+8.4f} {r.val_ppl:>7.2f} "
            f"{r.val_top1 * 100:>6.2f}% {r.val_top5 * 100:>6.2f}% "
            f"{r.rescue_rate * 100:>6.2f}% {r.regression_rate * 100:>6.2f}% "
            f"{r.net_rescued_tokens:>+6d} {ent_str}"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 002: Last-N Layer Attention Readout (Phase A)."
    )
    parser.add_argument("--model", default="google/gemma-3-1b-pt", help="HuggingFace model ID")
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional path to .txt/.jsonl/.jsonl.zst file or directory (default: cached dolmino)",
    )
    parser.add_argument("--n-train", type=int, default=512, help="Number of training sequences")
    parser.add_argument("--n-val", type=int, default=128, help="Number of validation sequences")
    parser.add_argument("--seq-len", type=int, default=256, help="Tokens per sequence")
    parser.add_argument(
        "--window-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Last-N window sizes to sweep",
    )
    parser.add_argument(
        "--heads",
        nargs="+",
        default=ALL_HEAD_KINDS,
        choices=ALL_HEAD_KINDS,
        help="Readout head architectures to train and evaluate",
    )
    parser.add_argument("--n-heads", type=int, default=8, help="Attention heads in readout modules")
    parser.add_argument("--steps", type=int, default=300, help="Training steps per readout head")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=4, help="Validation batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-temp-calibration",
        action="store_true",
        help="Disable shared learnable temperature calibration on readout heads",
    )
    parser.add_argument(
        "--diagnostic-only",
        action="store_true",
        help="Only run the logit-lens oracle diagnostic without training heads",
    )
    args = parser.parse_args()

    t0 = time.time()
    n_layers_max = max(args.window_sizes)
    files = discover_text_files(args.data_path)

    print(f"Loading frozen backbone {args.model} (eager backend)...")
    model = load_engine_model(args.model, backend="eager")

    # Freeze all backbone weights including final_norm and lm_head
    for param in model.arch.final_norm.parameters():
        param.requires_grad_(False)

    for param in model.arch.lm_head.parameters():
        param.requires_grad_(False)

    d_model = int(model.arch.lm_head.weight.shape[1])
    cache_dir = repo_root() / "data" / "002_last_n_layer_attention"

    train_ds, val_ds = extract_or_load_cache(
        model,
        args.model,
        files,
        cache_dir=cache_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        seq_len=args.seq_len,
        n_layers_max=n_layers_max,
    )

    print("\n=== Step 0: Logit-Lens Oracle Diagnostic (Last N Layers) ===")
    oracle = run_oracle_diagnostic(model, val_ds, batch_size=args.eval_batch_size)

    for layer_idx in oracle.layer_indices:
        nll = oracle.per_layer_nll[layer_idx]
        top1 = oracle.per_layer_top1[layer_idx] * 100.0
        print(f"  layer {layer_idx:2d}: val_nll={nll:.4f} | ppl={math.exp(nll):7.2f} | top1={top1:5.2f}%")

    print(
        f"  ORACLE  : val_nll={oracle.oracle_nll:.4f} | "
        f"ppl={math.exp(oracle.oracle_nll):7.2f} | top1={oracle.oracle_top1 * 100:5.2f}%"
    )
    print(f"  early beats last (NLL):       {oracle.early_beats_last_nll_rate * 100:5.2f}% of tokens")
    print(f"  early right & last wrong:     {oracle.early_right_last_wrong_rate * 100:5.2f}% of tokens")
    print(
        f"  last right & all early wrong: {oracle.last_right_all_early_wrong_rate * 100:5.2f}% of tokens"
    )

    results: list[HeadEvalResult] = []

    # Optional 1-parameter temperature calibration fitted on train_ds so no head can
    # cheat by using earlier layers as a proxy temperature knob.
    init_temp: float | None = None

    if not args.no_temp_calibration:
        print("\nFitting 1-parameter logit temperature on train split...")
        init_temp = fit_optimal_temperature(model, train_ds, batch_size=args.eval_batch_size)
        print(f"  fitted train temperature tau* = {init_temp:.2f}")

    # Baseline N=1 (unmodified last layer, calibrated if enabled)
    baseline_head = build_head("last_layer", d_model, 1, init_temp=init_temp).to(model.device)
    baseline_res = evaluate_head(
        model,
        baseline_head,
        val_ds,
        oracle,
        kind="last_layer",
        n_layers=1,
        batch_size=args.eval_batch_size,
    )
    baseline_res.delta_nll_vs_last = 0.0
    results.append(baseline_res)
    ref_nll = baseline_res.val_nll

    if not args.diagnostic_only:
        print("\n=== Training & Evaluating Readout Heads ===")

        for kind in args.heads:
            for n_win in args.window_sizes:
                # Skip trivial N=1 for pure-weighting heads that have no extra projection params
                if n_win == 1 and kind in ("static_mix", "pseudo_query", "dynamic_depth_route"):
                    continue

                print(f"\n-> {kind} (N={n_win})")
                torch.manual_seed(args.seed)
                head = build_head(
                    kind,
                    d_model,
                    n_win,
                    n_heads=args.n_heads,
                    init_temp=init_temp,
                ).to(model.device)

                train_readout_head(
                    model,
                    head,
                    train_ds,
                    n_layers=n_win,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    seed=args.seed,
                )

                res = evaluate_head(
                    model,
                    head,
                    val_ds,
                    oracle,
                    kind=kind,
                    n_layers=n_win,
                    baseline_nll=ref_nll,
                    batch_size=args.eval_batch_size,
                )
                results.append(res)

                print(
                    f"  EVAL {kind} (N={n_win}): tau={res.temperature:.2f}, "
                    f"val_nll={res.val_nll:.4f} ({res.delta_nll_vs_last:+.4f}), "
                    f"top1={res.val_top1 * 100:.2f}%, top5={res.val_top5 * 100:.2f}%, "
                    f"rescue={res.rescue_rate * 100:.2f}%, regr={res.regression_rate * 100:.2f}%, "
                    f"weights={res.mean_layer_weights}"
                )

    print("\n=== Summary ===")
    print(format_summary_table(results))

    # Persist structured report under runs/002_last_n_layer_attention/
    out_dir = repo_root() / "runs" / "002_last_n_layer_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"phase_a_{stamp}.json"

    payload = {
        "timestamp_utc": stamp,
        "elapsed_sec": round(time.time() - t0, 2),
        "config": vars(args),
        "oracle": {
            "layer_indices": oracle.layer_indices,
            "per_layer_nll": oracle.per_layer_nll,
            "per_layer_top1": oracle.per_layer_top1,
            "oracle_nll": oracle.oracle_nll,
            "oracle_top1": oracle.oracle_top1,
            "early_beats_last_nll_rate": oracle.early_beats_last_nll_rate,
            "early_right_last_wrong_rate": oracle.early_right_last_wrong_rate,
            "last_right_all_early_wrong_rate": oracle.last_right_all_early_wrong_rate,
        },
        "results": [asdict(r) for r in results],
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()

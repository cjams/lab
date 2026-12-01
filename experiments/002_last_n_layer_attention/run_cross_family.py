"""Cross-family Phase A generalization test (Gemma, Qwen, OLMo) with calibrated temperature."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

_EXP_DIR = Path(__file__).resolve().parent

if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from eval_utils import (
    evaluate_head,
    fit_optimal_temperature,
    run_oracle_diagnostic,
)
from heads import build_head
from lab_core import load_engine_model, repo_root
from run import train_readout_head

from data import discover_text_files, extract_or_load_cache

DEFAULT_MODELS = [
    "google/gemma-3-1b-pt",
    "google/gemma-3-4b-pt",
    "Qwen/Qwen3-8B",
    "allenai/Olmo-3-1025-7B",
]


def _pick_n_heads(d_model: int, target_heads: int) -> int:
    """Pick the largest divisor of ``d_model`` at or below ``target_heads``."""
    for h in range(target_heads, 0, -1):
        if d_model % h == 0:
            return h

    return 1


def run_for_model(
    model_name: str,
    *,
    files: list[Path],
    n_train: int,
    n_val: int,
    seq_len: int,
    window_sizes: list[int],
    target_heads: int,
    steps: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    """Run calibrated Phase A evaluation on a single frozen pretrained model."""
    t0 = time.time()
    print(f"\n==================== {model_name} ====================")
    model = load_engine_model(model_name, backend="eager")

    for param in model.arch.final_norm.parameters():
        param.requires_grad_(False)

    for param in model.arch.lm_head.parameters():
        param.requires_grad_(False)

    d_model = int(model.arch.lm_head.weight.shape[1])
    n_heads = _pick_n_heads(d_model, target_heads)
    n_layers_max = max(window_sizes)
    cache_dir = repo_root() / "data" / "002_last_n_layer_attention"

    train_ds, val_ds = extract_or_load_cache(
        model,
        model_name,
        files,
        cache_dir=cache_dir,
        n_train=n_train,
        n_val=n_val,
        seq_len=seq_len,
        n_layers_max=n_layers_max,
        extract_batch_size=eval_batch_size,
    )

    oracle = run_oracle_diagnostic(model, val_ds, batch_size=eval_batch_size)
    init_temp = fit_optimal_temperature(model, train_ds, batch_size=eval_batch_size)

    print(
        f"  layers={model.n_layers}, d_model={d_model}, n_heads={n_heads}, "
        f"tau*={init_temp:.2f}, oracle_nll={oracle.oracle_nll:.4f}, "
        f"early_right_last_wrong={oracle.early_right_last_wrong_rate * 100:.2f}%"
    )

    base_head = build_head("last_layer", d_model, 1, init_temp=init_temp).to(model.device)
    base_res = evaluate_head(
        model,
        base_head,
        val_ds,
        oracle,
        kind="last_layer",
        n_layers=1,
        batch_size=eval_batch_size,
    )
    base_res.delta_nll_vs_last = 0.0

    results = [base_res]
    print(
        f"  BASE last_layer: val_nll={base_res.val_nll:.4f}, ppl={base_res.val_ppl:.2f}, "
        f"top1={base_res.val_top1 * 100:.2f}%, top5={base_res.val_top5 * 100:.2f}%"
    )

    for n_win in window_sizes:
        if n_win <= 1:
            continue

        torch.manual_seed(seed)
        head = build_head(
            "dynamic_depth_route",
            d_model,
            n_win,
            n_heads=n_heads,
            init_temp=init_temp,
        ).to(model.device)

        train_readout_head(
            model,
            head,
            train_ds,
            n_layers=n_win,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=1e-2,
            seed=seed,
        )

        res = evaluate_head(
            model,
            head,
            val_ds,
            oracle,
            kind=f"dynamic_depth_route_h{n_heads}",
            n_layers=n_win,
            baseline_nll=base_res.val_nll,
            batch_size=eval_batch_size,
        )
        results.append(res)

        print(
            f"  ROUTE (N={n_win}, h={n_heads}): tau={res.temperature:.2f}, "
            f"val_nll={res.val_nll:.4f} ({res.delta_nll_vs_last:+.4f}), "
            f"ppl={res.val_ppl:.2f}, top1={res.val_top1 * 100:.2f}%, "
            f"top5={res.val_top5 * 100:.2f}%, net={res.net_rescued_tokens:+d}"
        )

    # Free GPU memory cleanly before loading the next model
    del model, train_ds, val_ds, base_head
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "d_model": d_model,
        "n_heads": n_heads,
        "fitted_temp": init_temp,
        "elapsed_sec": round(time.time() - t0, 2),
        "oracle": {
            "layer_indices": oracle.layer_indices,
            "per_layer_nll": oracle.per_layer_nll,
            "per_layer_top1": oracle.per_layer_top1,
            "oracle_nll": oracle.oracle_nll,
            "oracle_top1": oracle.oracle_top1,
            "early_right_last_wrong_rate": oracle.early_right_last_wrong_rate,
        },
        "results": [asdict(r) for r in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-family Phase A generalization test.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--n-heads", type=int, default=32)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args()

    files = discover_text_files(args.data_path)
    all_reports: list[dict[str, Any]] = []

    for model_name in args.models:
        report = run_for_model(
            model_name,
            files=files,
            n_train=args.n_train,
            n_val=args.n_val,
            seq_len=args.seq_len,
            window_sizes=args.window_sizes,
            target_heads=args.n_heads,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        all_reports.append(report)

    out_dir = repo_root() / "runs" / "002_last_n_layer_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"cross_family_{stamp}.json"
    out_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(f"\nSaved cross-family report to {out_path}")


if __name__ == "__main__":
    main()

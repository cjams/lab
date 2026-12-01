"""Multi-model Phase A n_heads ablation (constant qk_dim, cached residuals)."""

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

from eval_utils import evaluate_head, fit_optimal_temperature, run_oracle_diagnostic
from heads import build_head
from lab_core import load_engine_model, repo_root
from run import train_readout_head

from data import ResidualDataset


def load_cached_residuals(
    model_name: str,
    *,
    n_layers: int,
    seq_len: int,
    n_train: int,
    n_val: int,
) -> tuple[ResidualDataset, ResidualDataset]:
    """Load pre-extracted residuals directly from disk without needing raw Dolmino shards."""
    cache_dir = repo_root() / "data" / "002_last_n_layer_attention"
    safe = model_name.replace("/", "__")
    matches = sorted(cache_dir.glob(f"{safe}_L{n_layers}_T{seq_len}_N{n_train}+{n_val}_*.pt"))

    if not matches:
        raise FileNotFoundError(f"No residual cache found for {model_name!r} in {cache_dir}.")

    print(f"Loading cached residuals from {matches[-1]}")
    blob = torch.load(matches[-1], map_location="cpu", weights_only=False)

    train_ds = ResidualDataset(
        residuals=blob["train_residuals"],
        input_ids=blob["train_input_ids"],
        targets=blob["train_targets"],
        layer_indices=blob["layer_indices"],
    )
    val_ds = ResidualDataset(
        residuals=blob["val_residuals"],
        input_ids=blob["val_input_ids"],
        targets=blob["val_targets"],
        layer_indices=blob["layer_indices"],
    )

    return train_ds, val_ds


def run_model_sweep(
    model_name: str,
    *,
    heads_list: list[int],
    qk_dim: int,
    n_layers: int,
    seq_len: int,
    n_train: int,
    n_val: int,
    steps: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    """Run calibrated n_heads ablation for a single frozen model."""
    t0 = time.time()
    print(f"\n==================== {model_name} (n_heads sweep) ====================")
    model = load_engine_model(model_name, backend="eager", device="cuda")
    assert torch.device(model.device).type == "cuda", f"Expected CUDA, got {model.device}"

    for p in model.arch.final_norm.parameters():
        p.requires_grad_(False)

    for p in model.arch.lm_head.parameters():
        p.requires_grad_(False)

    d_model = int(model.arch.lm_head.weight.shape[1])
    train_ds, val_ds = load_cached_residuals(
        model_name,
        n_layers=n_layers,
        seq_len=seq_len,
        n_train=n_train,
        n_val=n_val,
    )

    oracle = run_oracle_diagnostic(model, val_ds, batch_size=eval_batch_size)
    init_temp = fit_optimal_temperature(model, train_ds, batch_size=eval_batch_size)
    print(f"  d_model={d_model}, tau*={init_temp:.2f}, oracle_nll={oracle.oracle_nll:.4f}")

    base = build_head("last_layer", d_model, 1, init_temp=init_temp).to(model.device)
    base_res = evaluate_head(
        model, base, val_ds, oracle, kind="base", n_layers=1, batch_size=eval_batch_size
    )
    base_res.delta_nll_vs_last = 0.0
    print(
        f"  base    : val_nll={base_res.val_nll:.4f} | ppl={base_res.val_ppl:6.2f} | "
        f"top1={base_res.val_top1 * 100:5.2f}%"
    )

    points: list[dict[str, Any]] = [
        {
            "label": "base",
            "n_heads": 0,
            "d_head": 0,
            "d_qk": 0,
            "val_nll": round(base_res.val_nll, 4),
            "ppl": round(base_res.val_ppl, 2),
            "top1": round(base_res.val_top1, 4),
            "top5": round(base_res.val_top5, 4),
            "net": 0,
            "n_params": 1,
        }
    ]

    for nh in heads_list:
        if d_model % nh != 0 or qk_dim % nh != 0:
            print(f"  skipping n_heads={nh} (does not divide d_model={d_model} or qk_dim={qk_dim})")
            continue

        d_qk = qk_dim // nh
        torch.manual_seed(seed)
        head = build_head(
            "dynamic_depth_route",
            d_model,
            n_layers,
            n_heads=nh,
            d_qk=d_qk,
            init_temp=init_temp,
        ).to(model.device)

        train_readout_head(
            model,
            head,
            train_ds,
            n_layers=n_layers,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=1e-1,
            seed=seed,
        )

        res = evaluate_head(
            model,
            head,
            val_ds,
            oracle,
            kind=f"h{nh}",
            n_layers=n_layers,
            baseline_nll=base_res.val_nll,
            batch_size=eval_batch_size,
        )
        print(
            f"  h={nh:<4d} (d_head={d_model // nh:<4d}, d_qk={d_qk:<3d}): "
            f"val_nll={res.val_nll:.4f} ({res.delta_nll_vs_last:+.4f}) | "
            f"ppl={res.val_ppl:6.2f} | top1={res.val_top1 * 100:5.2f}% | "
            f"net={res.net_rescued_tokens:+4d}"
        )
        points.append(
            {
                "label": str(nh),
                "n_heads": nh,
                "d_head": d_model // nh,
                "d_qk": d_qk,
                "val_nll": round(res.val_nll, 4),
                "ppl": round(res.val_ppl, 2),
                "top1": round(res.val_top1, 4),
                "top5": round(res.val_top5, 4),
                "net": res.net_rescued_tokens,
                "n_params": res.n_params,
                "full_result": asdict(res),
            }
        )

    del model, train_ds, val_ds, base
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "d_model": d_model,
        "qk_dim": qk_dim,
        "fitted_temp": init_temp,
        "elapsed_sec": round(time.time() - t0, 2),
        "points": points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-model Phase A n_heads ablation.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--heads", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--qk-dim", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="sweep")
    args = parser.parse_args()

    reports = [
        run_model_sweep(
            m,
            heads_list=args.heads,
            qk_dim=args.qk_dim,
            n_layers=args.n_layers,
            seq_len=args.seq_len,
            n_train=args.n_train,
            n_val=args.n_val,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        for m in args.models
    ]

    out_dir = repo_root() / "runs" / "002_last_n_layer_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"n_heads_{args.tag}_{stamp}.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nSaved n_heads ablation report to {out_path}")


if __name__ == "__main__":
    main()

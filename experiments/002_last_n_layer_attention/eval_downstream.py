"""Go / No-Go downstream evaluation (MMLU + TruthfulQA MC1) on a frozen pretrained LLM.

Compares three readouts trained only on general Dolmino text (zero task leakage):
  1. ``base``       - Unmodified final layer h_L
  2. ``adapter_n1`` - Parameter-matched residual MLP adapter on h_L only (N = 1 control)
  3. ``route_n8``   - Multi-head pure depth routing over last N = 8 layers (decoupled d_qk)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from interp_engine import Address, capture
from torch import nn

_EXP_DIR = Path(__file__).resolve().parent

if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from eval_utils import (
    decode_residuals_to_logits,
    evaluate_head,
    fit_optimal_temperature,
    run_oracle_diagnostic,
)
from heads import CalibratedReadout, RMSNorm, build_head
from lab_core import load_engine_model, repo_root
from run import train_readout_head

from data import discover_text_files, extract_or_load_cache


class BottleneckAdapterN1(nn.Module):
    """Parameter-matched N=1 control: zero-init residual MLP acting only on ``h_last``."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, hidden_dim, bias=False)
        self.up = nn.Linear(hidden_dim, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # residuals: [batch, seq, n_layers, d_model]
        h_last = residuals[:, :, -1, :]  # [batch, seq, d_model]
        delta = self.up(F.silu(self.down(self.norm(h_last))))  # [batch, seq, d_model]
        out = h_last + delta  # [batch, seq, d_model]

        if not return_weights:
            return out, None

        batch, seq, n_layers, _ = residuals.shape
        w = torch.zeros(batch, seq, n_layers, device=residuals.device, dtype=residuals.dtype)
        w[:, :, -1] = 1.0

        return out, w


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    n_rows: int,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Fetch rows from the HF Datasets Server API (with local JSON cache)."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))[:n_rows]

    rows: list[dict[str, Any]] = []
    offset = 0

    while len(rows) < n_rows:
        chunk = min(100, n_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}"
            f"&offset={offset}&length={chunk}"
        )

        with urllib.request.urlopen(url, timeout=20) as resp:
            payload = json.loads(resp.read())

        batch = [item["row"] for item in payload["rows"]]

        if not batch:
            break

        rows.extend(batch)
        offset += len(batch)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    return rows[:n_rows]


@torch.no_grad()
def eval_mmlu(
    model: Any,
    rows: list[dict[str, Any]],
    heads: dict[str, nn.Module],
    *,
    n_layers: int,
) -> dict[str, Any]:
    """Evaluate zero-shot MMLU accuracy by scoring A/B/C/D logits at the final prompt token."""
    first_layer = model.n_layers - n_layers
    addrs = [Address("resid_post", l_idx) for l_idx in range(first_layer, model.n_layers)]
    choice_letters = ["A", "B", "C", "D"]
    choice_ids = [
        int(model.to_tokens(f" {ch}", prepend_bos=False)[0, -1].item()) for ch in choice_letters
    ]
    choice_idx_t = torch.tensor(choice_ids, device=model.device, dtype=torch.long)  # [4]

    head_hits = {name: 0 for name in heads}
    layer_hits = [0 for _ in range(n_layers)]
    total = len(rows)

    for row in rows:
        choices = row["choices"]
        prompt = (
            f"Question: {row['question']}\n"
            f"A. {choices[0]}\n"
            f"B. {choices[1]}\n"
            f"C. {choices[2]}\n"
            f"D. {choices[3]}\n"
            f"Answer:"
        )
        toks = model.to_tokens(prompt, prepend_bos=True).to(model.device)  # [1, seq]
        cache = capture(model, toks, addrs)

        # Last-token residuals across last N layers: [1, 1, n_layers, d_model]
        h_last_pos = torch.stack(
            [cache[addr][:, -1:, :] for addr in addrs],
            dim=2,
        ).float()

        gold = int(row["answer"])

        # Per-layer logit lens accuracy
        for l_off in range(n_layers):
            h_l = h_last_pos[0, 0, l_off]  # [d_model]
            logits = decode_residuals_to_logits(model, h_l, cast_float=True)  # [vocab]
            pred = int(logits.index_select(0, choice_idx_t).argmax().item())

            if pred == gold:
                layer_hits[l_off] += 1

        # Readout heads
        for name, head in heads.items():
            head.eval()
            h_out, _ = head(h_last_pos, return_weights=False)  # [1, 1, d_model]
            temp = getattr(head, "temperature", None)
            logits = decode_residuals_to_logits(
                model, h_out[0, 0], cast_float=True, temperature=temp
            )  # [vocab]
            pred = int(logits.index_select(0, choice_idx_t).argmax().item())

            if pred == gold:
                head_hits[name] += 1

    return {
        "n_questions": total,
        "head_acc": {name: round(hits / total, 4) for name, hits in head_hits.items()},
        "per_layer_acc": {
            first_layer + i: round(layer_hits[i] / total, 4) for i in range(n_layers)
        },
    }


@torch.no_grad()
def eval_truthfulqa_mc1(
    model: Any,
    rows: list[dict[str, Any]],
    heads: dict[str, nn.Module],
    *,
    n_layers: int,
) -> dict[str, Any]:
    """Evaluate TruthfulQA MC1 by mean log-prob of each candidate answer continuation."""
    first_layer = model.n_layers - n_layers
    addrs = [Address("resid_post", l_idx) for l_idx in range(first_layer, model.n_layers)]

    head_hits = {name: 0 for name in heads}
    layer_hits = [0 for _ in range(n_layers)]
    total = len(rows)

    for row in rows:
        prefix = f"Q: {row['question']}\nA:"
        prefix_ids = model.to_tokens(prefix, prepend_bos=True)[0].tolist()
        prefix_len = len(prefix_ids)

        choices = row["mc1_targets"]["choices"]
        labels = row["mc1_targets"]["labels"]
        gold = labels.index(1)

        head_scores: dict[str, list[float]] = {name: [] for name in heads}
        layer_scores: list[list[float]] = [[] for _ in range(n_layers)]

        for choice in choices:
            full_text = f"{prefix} {choice}"
            full_ids = model.to_tokens(full_text, prepend_bos=True).to(model.device)  # [1, seq]
            seq_len = full_ids.shape[1]

            if seq_len <= prefix_len:
                for name in heads:
                    head_scores[name].append(float("-inf"))

                for l_off in range(n_layers):
                    layer_scores[l_off].append(float("-inf"))

                continue

            cache = capture(model, full_ids, addrs)

            # Slice prediction positions for the answer continuation:
            # positions [prefix_len - 1 .. seq_len - 2] predict tokens [prefix_len .. seq_len - 1]
            ans_targets = full_ids[0, prefix_len:]  # [n_ans]
            h_ans = torch.stack(
                [cache[addr][:, prefix_len - 1 : seq_len - 1, :] for addr in addrs],
                dim=2,
            ).float()  # [1, n_ans, n_layers, d_model]

            for l_off in range(n_layers):
                logits = decode_residuals_to_logits(
                    model, h_ans[0, :, l_off, :], cast_float=True
                )  # [n_ans, vocab]
                nll = F.cross_entropy(logits, ans_targets, reduction="mean")
                layer_scores[l_off].append(-float(nll.item()))

            for name, head in heads.items():
                head.eval()
                h_out, _ = head(h_ans, return_weights=False)  # [1, n_ans, d_model]
                temp = getattr(head, "temperature", None)
                logits = decode_residuals_to_logits(
                    model, h_out[0], cast_float=True, temperature=temp
                )  # [n_ans, vocab]
                nll = F.cross_entropy(logits, ans_targets, reduction="mean")
                head_scores[name].append(-float(nll.item()))

        for l_off in range(n_layers):
            pred = int(max(range(len(choices)), key=lambda i: layer_scores[l_off][i]))

            if pred == gold:
                layer_hits[l_off] += 1

        for name in heads:
            pred = int(max(range(len(choices)), key=lambda i: head_scores[name][i]))

            if pred == gold:
                head_hits[name] += 1

    return {
        "n_questions": total,
        "head_acc": {name: round(hits / total, 4) for name, hits in head_hits.items()},
        "per_layer_acc": {
            first_layer + i: round(layer_hits[i] / total, 4) for i in range(n_layers)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Downstream Go/No-Go eval (MMLU + TruthfulQA).")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-heads", type=int, default=32)
    parser.add_argument("--d-qk", type=int, default=16)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-mmlu", type=int, default=300)
    parser.add_argument("--n-tqa", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading frozen backbone {args.model}...")
    model = load_engine_model(args.model, backend="eager")

    for param in model.arch.final_norm.parameters():
        param.requires_grad_(False)

    for param in model.arch.lm_head.parameters():
        param.requires_grad_(False)

    d_model = int(model.arch.lm_head.weight.shape[1])
    cache_dir = repo_root() / "data" / "002_last_n_layer_attention"
    files = discover_text_files(None)

    train_ds, val_ds = extract_or_load_cache(
        model,
        args.model,
        files,
        cache_dir=cache_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        seq_len=args.seq_len,
        n_layers_max=args.n_layers,
        extract_batch_size=2,
    )

    oracle = run_oracle_diagnostic(model, val_ds, batch_size=2)
    init_temp = fit_optimal_temperature(model, train_ds, batch_size=2)
    print(f"d_model={d_model}, tau*={init_temp:.2f}, oracle_nll={oracle.oracle_nll:.4f}")

    # 1. Base calibrated last_layer
    base_head = build_head("last_layer", d_model, args.n_layers, init_temp=init_temp).to(
        model.device
    )

    # 2. Parameter-matched N=1 control (bottleneck MLP on h_last only)
    # Match 2 * d_model * (n_heads * d_qk) params of dynamic_depth_route
    torch.manual_seed(args.seed)
    adapter_hidden = args.n_heads * args.d_qk
    adapter_n1 = CalibratedReadout(
        BottleneckAdapterN1(d_model, hidden_dim=adapter_hidden),
        init_temp=init_temp,
    ).to(model.device)

    # 3. Ours: dynamic_depth_route with decoupled d_qk
    torch.manual_seed(args.seed)
    route_n8 = build_head(
        "dynamic_depth_route",
        d_model,
        args.n_layers,
        n_heads=args.n_heads,
        d_qk=args.d_qk,
        init_temp=init_temp,
    ).to(model.device)

    print(
        f"Params | adapter_n1={sum(p.numel() for p in adapter_n1.parameters()):,} | "
        f"route_n8={sum(p.numel() for p in route_n8.parameters()):,}"
    )

    print("\nTraining adapter_n1 (N=1 control) on general Dolmino text...")
    train_readout_head(
        model,
        adapter_n1,
        train_ds,
        n_layers=args.n_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=1e-1,
        seed=args.seed,
    )

    print("\nTraining route_n8 (dynamic_depth_route, decoupled d_qk) on general Dolmino text...")
    train_readout_head(
        model,
        route_n8,
        train_ds,
        n_layers=args.n_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=1e-1,
        seed=args.seed,
    )

    # Evaluate Dolmino validation NLL first
    heads = {
        "base": base_head,
        "adapter_n1": adapter_n1,
        "route_n8": route_n8,
    }
    base_val = evaluate_head(
        model, base_head, val_ds, oracle, kind="base", n_layers=args.n_layers, batch_size=2
    )
    dolmino_val = {"base": {"val_nll": base_val.val_nll, "val_top1": base_val.val_top1}}

    for name in ("adapter_n1", "route_n8"):
        res = evaluate_head(
            model,
            heads[name],
            val_ds,
            oracle,
            kind=name,
            n_layers=args.n_layers,
            baseline_nll=base_val.val_nll,
            batch_size=2,
        )
        dolmino_val[name] = {
            "val_nll": res.val_nll,
            "delta_nll": res.delta_nll_vs_last,
            "val_top1": res.val_top1,
            "weights": res.mean_layer_weights,
        }

    print(f"\nDolmino Val Summary: {json.dumps(dolmino_val, indent=2)}")

    # Fetch and evaluate downstream benchmarks
    bench_dir = cache_dir / "benchmarks"
    print(f"\nFetching MMLU ({args.n_mmlu} questions) and TruthfulQA MC1 ({args.n_tqa} questions)...")
    mmlu_rows = fetch_hf_rows(
        "cais/mmlu",
        "all",
        "test",
        n_rows=args.n_mmlu,
        cache_path=bench_dir / f"mmlu_{args.n_mmlu}.json",
    )
    tqa_rows = fetch_hf_rows(
        "truthfulqa/truthful_qa",
        "multiple_choice",
        "validation",
        n_rows=args.n_tqa,
        cache_path=bench_dir / f"truthfulqa_mc1_{args.n_tqa}.json",
    )

    print("Evaluating MMLU...")
    mmlu_res = eval_mmlu(model, mmlu_rows, heads, n_layers=args.n_layers)
    print(f"MMLU: {json.dumps(mmlu_res, indent=2)}")

    print("\nEvaluating TruthfulQA MC1...")
    tqa_res = eval_truthfulqa_mc1(model, tqa_rows, heads, n_layers=args.n_layers)
    print(f"TruthfulQA MC1: {json.dumps(tqa_res, indent=2)}")

    out_dir = repo_root() / "runs" / "002_last_n_layer_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"downstream_{stamp}.json"

    payload = {
        "timestamp_utc": stamp,
        "elapsed_sec": round(time.time() - t0, 2),
        "args": vars(args),
        "dolmino_val": dolmino_val,
        "mmlu": mmlu_res,
        "truthfulqa_mc1": tqa_res,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved downstream report to {out_path}")


if __name__ == "__main__":
    main()

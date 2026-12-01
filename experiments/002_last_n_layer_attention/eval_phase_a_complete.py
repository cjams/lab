"""Complete Phase A comparison on frozen Qwen3-8B:
  1. base         - Calibrated last_layer (1 param: temp)
  2. route_n8     - Multi-head pure depth routing (N=8, h=32, d_qk=16; ~4.21M params)
  3. route_n8_rot - Same with Householder orthogonal rotation R (K=32; ~4.34M params)
  4. adapter_n1   - Parameter-matched N=1 bottleneck residual MLP on h_L (~4.20M params)
  5. lora         - Real multi-layer LoRA (rank=32 on q_proj & o_proj, layers 28..35; ~4.19M params)

Evaluates Dolmino val NLL/top1 + zero-shot MMLU (300 Qs) + ARC-Challenge (300 Qs),
and captures real validation routing examples (actual tokens + learned head x layer weights).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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

from eval_downstream import BottleneckAdapterN1, fetch_hf_rows
from eval_utils import (
    decode_residuals_to_logits,
    evaluate_head,
    fit_optimal_temperature,
    run_oracle_diagnostic,
)
from heads import CalibratedReadout, build_head
from lab_core import load_engine_model, repo_root
from run import train_readout_head

from data import ResidualDataset, discover_text_files, extract_or_load_cache


class LoRALinear(nn.Module):
    """Minimal zero-dependency LoRA wrapper around a frozen ``nn.Linear``."""

    def __init__(self, base: nn.Linear, *, rank: int = 32, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.scale = alpha / rank

        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device

        self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features]
        base_out = self.base(x)  # [..., out_features]
        x_f32 = x.float()
        delta = F.linear(F.linear(x_f32, self.lora_a), self.lora_b) * self.scale

        return base_out + delta.to(base_out.dtype)


def attach_lora(
    model: Any,
    *,
    layer_indices: list[int],
    rank: int = 32,
) -> tuple[list[nn.Parameter], list[tuple[Any, str, nn.Linear]]]:
    """Wrap ``q_proj`` and ``o_proj`` in the requested layers with ``LoRALinear``."""
    hf_model = model.hf_model if hasattr(model, "hf_model") else model._model
    layers = hf_model.model.layers

    # Freeze all backbone parameters
    for p in hf_model.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    originals: list[tuple[Any, str, nn.Linear]] = []

    for l_idx in layer_indices:
        attn = layers[l_idx].self_attn

        for attr in ("q_proj", "o_proj"):
            orig = getattr(attn, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=float(rank))
            setattr(attn, attr, wrapped)
            originals.append((attn, attr, orig))
            lora_params.extend([wrapped.lora_a, wrapped.lora_b])

    return lora_params, originals


def detach_lora(originals: list[tuple[Any, str, nn.Linear]]) -> None:
    """Restore original frozen linear layers after LoRA evaluation."""
    for parent, attr, orig in originals:
        setattr(parent, attr, orig)


def _format_mc_prompt(question: str, choices: list[str]) -> str:
    letters = ["A", "B", "C", "D", "E"]
    lines = [f"Question: {question}"]

    for ch, txt in zip(letters, choices):
        lines.append(f"{ch}. {txt}")

    lines.append("Answer:")

    return "\n".join(lines)


def _prepare_arc_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize ARC-Challenge rows into standard {question, choices, answer_idx} format."""
    letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
    cleaned: list[dict[str, Any]] = []

    for r in raw_rows:
        texts = r["choices"]["text"]
        labels = r["choices"]["label"]
        key = str(r["answerKey"]).strip()

        if len(texts) != 4 or key not in labels:
            continue

        ans_idx = labels.index(key)

        if ans_idx not in range(4):
            ans_idx = letter_to_idx.get(key, -1)

        if 0 <= ans_idx < 4:
            cleaned.append({"question": r["question"], "choices": texts, "answer": ans_idx})

    return cleaned


@torch.no_grad()
def eval_mc_heads(
    model: Any,
    rows: list[dict[str, Any]],
    heads: dict[str, nn.Module],
    *,
    n_layers: int,
) -> dict[str, Any]:
    """Evaluate 4-choice A/B/C/D benchmarks across all readout heads in one pass per question."""
    first_layer = model.n_layers - n_layers
    addrs = [Address("resid_post", l_idx) for l_idx in range(first_layer, model.n_layers)]
    choice_ids = [
        int(model.to_tokens(f" {ch}", prepend_bos=False)[0, -1].item())
        for ch in ("A", "B", "C", "D")
    ]
    choice_idx_t = torch.tensor(choice_ids, device=model.device, dtype=torch.long)  # [4]

    head_hits = {name: 0 for name in heads}
    total = len(rows)

    for row in rows:
        prompt = _format_mc_prompt(row["question"], row["choices"])
        toks = model.to_tokens(prompt, prepend_bos=True).to(model.device)  # [1, seq]
        cache = capture(model, toks, addrs)

        h_last_pos = torch.stack(
            [cache[addr][:, -1:, :] for addr in addrs],
            dim=2,
        ).float()  # [1, 1, n_layers, d_model]

        gold = int(row["answer"])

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
    }


@torch.no_grad()
def eval_mc_lora(
    model: Any,
    rows: list[dict[str, Any]],
    *,
    temperature: float,
) -> float:
    """Evaluate 4-choice A/B/C/D accuracy directly on the active LoRA-wrapped model."""
    hf_model = model.hf_model if hasattr(model, "hf_model") else model._model
    hf_model.eval()

    choice_ids = [
        int(model.to_tokens(f" {ch}", prepend_bos=False)[0, -1].item())
        for ch in ("A", "B", "C", "D")
    ]
    choice_idx_t = torch.tensor(choice_ids, device=model.device, dtype=torch.long)

    hits = 0

    for row in rows:
        prompt = _format_mc_prompt(row["question"], row["choices"])
        toks = model.to_tokens(prompt, prepend_bos=True).to(model.device)  # [1, seq]
        out = hf_model(input_ids=toks)
        logits = out.logits[0, -1].float() / temperature  # [vocab]
        pred = int(logits.index_select(0, choice_idx_t).argmax().item())

        if pred == int(row["answer"]):
            hits += 1

    return round(hits / len(rows), 4)


@torch.no_grad()
def capture_phase_a_examples(
    model: Any,
    head: CalibratedReadout,
    val_ds: Any,
    *,
    n_examples: int = 6,
) -> list[dict[str, Any]]:
    """Capture real Dolmino validation tokens & learned [n_heads, n_layers] routing matrices."""
    head.eval()
    device = model.device
    inner = head.head
    temp = head.temperature

    res_batch = val_ds.residuals[:8].to(device=device, dtype=torch.float32)
    # res_batch: [8, seq, n_layers, d_model]
    ids_batch = val_ds.input_ids[:8]  # [8, seq]
    t_batch = val_ds.targets[:8].to(device)  # [8, seq]

    h_out, weights = inner(res_batch, return_per_head_weights=True)
    # h_out: [8, seq, d_model], weights: [8, seq, n_heads, n_layers]
    assert weights is not None

    out_preds = torch.empty_like(t_batch)
    last_preds = torch.empty_like(t_batch)

    for b in range(res_batch.shape[0]):
        out_logits = decode_residuals_to_logits(model, h_out[b], cast_float=True, temperature=temp)
        last_logits = decode_residuals_to_logits(
            model, res_batch[b, :, -1, :], cast_float=True, temperature=temp
        )
        out_preds[b] = out_logits.argmax(dim=-1)
        last_preds[b] = last_logits.argmax(dim=-1)

    rescued = (out_preds == t_batch) & (last_preds != t_batch)
    agreed = (out_preds == t_batch) & (last_preds == t_batch)

    chosen: list[tuple[int, int, str]] = []

    for b_idx, t_idx in rescued.nonzero(as_tuple=False).tolist():
        if t_idx >= 10 and len(chosen) < n_examples // 2:
            chosen.append((b_idx, t_idx, "rescued"))

    for b_idx, t_idx in agreed.nonzero(as_tuple=False).tolist():
        if t_idx >= 10 and len(chosen) < n_examples:
            chosen.append((b_idx, t_idx, "agreed"))

    examples: list[dict[str, Any]] = []

    for b_idx, t_idx, kind in chosen:
        ctx_ids = ids_batch[b_idx, max(0, t_idx - 10) : t_idx + 1].tolist()
        ctx_str = model.to_string(ctx_ids)
        focus_tok = model.to_string([ctx_ids[-1]])
        target_tok = model.to_string([int(t_batch[b_idx, t_idx].item())])
        out_tok = model.to_string([int(out_preds[b_idx, t_idx].item())])

        per_layer_toks: list[str] = []

        for l_off in range(res_batch.shape[2]):
            l_logits = decode_residuals_to_logits(
                model, res_batch[b_idx, t_idx, l_off], cast_float=True, temperature=temp
            )
            per_layer_toks.append(model.to_string([int(l_logits.argmax().item())]))

        w_mat = weights[b_idx, t_idx].float().cpu().tolist()  # [n_heads, n_layers]
        examples.append(
            {
                "kind": kind,
                "context": ctx_str,
                "focus_token": focus_tok,
                "target_token": target_tok,
                "routed_pred": out_tok,
                "per_layer_preds": per_layer_toks,
                "layer_indices": val_ds.layer_indices,
                "weights": [[round(v, 4) for v in row] for row in w_mat],
            }
        )

    return examples


def train_and_eval_lora(
    model: Any,
    train_ds: Any,
    val_ds: Any,
    mmlu_rows: list[dict[str, Any]],
    arc_rows: list[dict[str, Any]],
    *,
    n_layers: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    init_temp: float,
) -> dict[str, Any]:
    """Train real multi-layer LoRA on layers [L-N..L-1] on the exact same Dolmino batches."""
    hf_model = model.hf_model if hasattr(model, "hf_model") else model._model
    layer_indices = list(range(model.n_layers - n_layers, model.n_layers))
    lora_params, originals = attach_lora(model, layer_indices=layer_indices, rank=32)

    log_temp = nn.Parameter(torch.tensor(math.log(init_temp), device=model.device))
    all_params = [*lora_params, log_temp]
    n_params = sum(p.numel() for p in all_params)
    print(f"\nTraining real LoRA (rank=32 on q_proj & o_proj, layers {layer_indices[0]}..{layer_indices[-1]}, params={n_params:,})...")

    optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(seed)
    n_seqs = train_ds.input_ids.shape[0]
    hf_model.train()

    for step in range(1, steps + 1):
        warmup = max(1, steps // 10)
        lr_mult = (
            step / warmup
            if step <= warmup
            else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        )

        for group in optimizer.param_groups:
            group["lr"] = lr * lr_mult

        idx = torch.randint(0, n_seqs, (batch_size,), generator=gen)
        x_batch = train_ds.input_ids[idx].to(model.device)  # [batch, seq]
        y_batch = train_ds.targets[idx].to(model.device)  # [batch, seq]

        optimizer.zero_grad(set_to_none=True)
        out = hf_model(input_ids=x_batch, output_hidden_states=False)
        logits = out.logits / log_temp.exp().to(out.logits.dtype)  # [batch, seq, vocab]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_batch.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()

        if step == 1 or step % max(1, steps // 4) == 0 or step == steps:
            print(f"    lora step {step:4d}/{steps} | train_nll={float(loss.detach().cpu()):.4f}")

    # Evaluate Dolmino validation NLL & top-1
    hf_model.eval()
    temp_val = float(log_temp.exp().detach().cpu())
    val_nll_sum = 0.0
    val_top1_hits = 0
    val_tokens = 0

    with torch.no_grad():
        for start in range(0, val_ds.input_ids.shape[0], 2):
            end = min(start + 2, val_ds.input_ids.shape[0])
            x_b = val_ds.input_ids[start:end].to(model.device)
            y_b = val_ds.targets[start:end].to(model.device)
            out = hf_model(input_ids=x_b)
            logits = out.logits.float() / temp_val  # [batch, seq, vocab]
            flat_l = logits.reshape(-1, logits.shape[-1])
            flat_y = y_b.reshape(-1)
            val_nll_sum += float(F.cross_entropy(flat_l, flat_y, reduction="sum").item())
            val_top1_hits += int((flat_l.argmax(dim=-1) == flat_y).sum().item())
            val_tokens += int(flat_y.shape[0])

    mmlu_acc = eval_mc_lora(model, mmlu_rows, temperature=temp_val)
    arc_acc = eval_mc_lora(model, arc_rows, temperature=temp_val)

    detach_lora(originals)

    return {
        "n_params": n_params,
        "temperature": round(temp_val, 4),
        "dolmino_nll": round(val_nll_sum / val_tokens, 5),
        "dolmino_top1": round(val_top1_hits / val_tokens, 5),
        "mmlu_acc": mmlu_acc,
        "arc_acc": arc_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete Phase A comparison on Qwen3-8B.")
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
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--n-mmlu", type=int, default=300)
    parser.add_argument("--n-arc", type=int, default=300)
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
    safe_model = args.model.replace("/", "__")
    existing = sorted(
        cache_dir.glob(
            f"{safe_model}_L{args.n_layers}_T{args.seq_len}_N{args.n_train}+{args.n_val}_*.pt"
        )
    )

    if existing:
        print(f"Loading cached residuals directly from {existing[-1]}")
        blob = torch.load(existing[-1], map_location="cpu", weights_only=False)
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
    else:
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

    base_head = build_head("last_layer", d_model, args.n_layers, init_temp=init_temp).to(
        model.device
    )

    torch.manual_seed(args.seed)
    route_n8 = build_head(
        "dynamic_depth_route",
        d_model,
        args.n_layers,
        n_heads=args.n_heads,
        d_qk=args.d_qk,
        init_temp=init_temp,
    ).to(model.device)

    torch.manual_seed(args.seed)
    route_n8_rot = build_head(
        "dynamic_depth_route_rot",
        d_model,
        args.n_layers,
        n_heads=args.n_heads,
        d_qk=args.d_qk,
        init_temp=init_temp,
    ).to(model.device)

    torch.manual_seed(args.seed)
    adapter_n1 = CalibratedReadout(
        BottleneckAdapterN1(d_model, hidden_dim=args.n_heads * args.d_qk),
        init_temp=init_temp,
    ).to(model.device)

    heads: dict[str, nn.Module] = {
        "base": base_head,
        "route_n8": route_n8,
        "route_n8_rot": route_n8_rot,
        "adapter_n1": adapter_n1,
    }

    for name in ("route_n8", "route_n8_rot", "adapter_n1"):
        n_p = sum(p.numel() for p in heads[name].parameters())
        print(f"\nTraining {name} (params={n_p:,})...")
        train_readout_head(
            model,
            heads[name],
            train_ds,
            n_layers=args.n_layers,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=1e-1,
            seed=args.seed,
        )

    # Evaluate Dolmino val across readout heads
    base_val = evaluate_head(
        model, base_head, val_ds, oracle, kind="base", n_layers=args.n_layers, batch_size=2
    )
    summary: dict[str, dict[str, Any]] = {
        "base": {
            "n_params": 1,
            "dolmino_nll": round(base_val.val_nll, 5),
            "delta_nll": 0.0,
            "dolmino_top1": round(base_val.val_top1, 5),
        }
    }

    for name in ("route_n8", "route_n8_rot", "adapter_n1"):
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
        summary[name] = {
            "n_params": res.n_params,
            "dolmino_nll": round(res.val_nll, 5),
            "delta_nll": round(res.delta_nll_vs_last, 5),
            "dolmino_top1": round(res.val_top1, 5),
            "weights": res.mean_layer_weights,
        }

    # Capture real routing examples from route_n8 and route_n8_rot
    assert isinstance(route_n8, CalibratedReadout)
    assert isinstance(route_n8_rot, CalibratedReadout)
    real_examples = {
        "route_n8": capture_phase_a_examples(model, route_n8, val_ds, n_examples=6),
        "route_n8_rot": capture_phase_a_examples(model, route_n8_rot, val_ds, n_examples=6),
    }

    # Fetch MMLU (300) and ARC-Challenge (300)
    bench_dir = cache_dir / "benchmarks"
    mmlu_rows = fetch_hf_rows(
        "cais/mmlu",
        "all",
        "test",
        n_rows=args.n_mmlu,
        cache_path=bench_dir / f"mmlu_{args.n_mmlu}.json",
    )
    arc_raw = fetch_hf_rows(
        "allenai/ai2_arc",
        "ARC-Challenge",
        "test",
        n_rows=args.n_arc + 40,
        cache_path=bench_dir / f"arc_challenge_{args.n_arc + 40}.json",
    )
    arc_rows = _prepare_arc_rows(arc_raw)[: args.n_arc]

    print(f"\nEvaluating MMLU ({len(mmlu_rows)} Qs) and ARC-Challenge ({len(arc_rows)} Qs)...")
    mmlu_res = eval_mc_heads(model, mmlu_rows, heads, n_layers=args.n_layers)
    arc_res = eval_mc_heads(model, arc_rows, heads, n_layers=args.n_layers)

    for name in heads:
        summary[name]["mmlu_acc"] = mmlu_res["head_acc"][name]
        summary[name]["arc_acc"] = arc_res["head_acc"][name]

    # Train and evaluate real multi-layer LoRA on exact same data & benchmarks
    lora_res = train_and_eval_lora(
        model,
        train_ds,
        val_ds,
        mmlu_rows,
        arc_rows,
        n_layers=args.n_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lora_lr,
        seed=args.seed,
        init_temp=init_temp,
    )
    lora_res["delta_nll"] = round(lora_res["dolmino_nll"] - base_val.val_nll, 5)
    summary["lora"] = lora_res

    print("\n=== Complete Phase A Comparison (Qwen3-8B, ~4.2M matched params) ===")

    for name, row in summary.items():
        print(
            f"  {name:14s} | params={row['n_params']:>9,} | "
            f"nll={row['dolmino_nll']:.4f} ({row['delta_nll']:+.4f}) | "
            f"top1={row['dolmino_top1'] * 100:5.2f}% | "
            f"MMLU={row['mmlu_acc'] * 100:5.2f}% | ARC={row['arc_acc'] * 100:5.2f}%"
        )

    out_dir = repo_root() / "runs" / "002_last_n_layer_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"phase_a_complete_{stamp}.json"

    payload = {
        "timestamp_utc": stamp,
        "elapsed_sec": round(time.time() - t0, 2),
        "args": vars(args),
        "summary": summary,
        "real_examples": real_examples,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase A report to {out_path}")


if __name__ == "__main__":
    main()

"""Evaluation, logit-lens oracle diagnostic, and rescue/regression analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from interp_engine import apply_logit_transform
from torch import nn

from data import ResidualDataset


@dataclass
class OracleDiagnostic:
    """Validation baseline comparing each of the last N layers and the per-token oracle."""

    layer_indices: list[int]
    per_layer_nll: dict[int, float]
    per_layer_top1: dict[int, float]
    oracle_nll: float
    oracle_top1: float
    early_beats_last_nll_rate: float
    early_right_last_wrong_rate: float
    last_right_all_early_wrong_rate: float
    # Per-token arrays retained on CPU for rescue/regression scoring of trained heads
    last_layer_correct: torch.Tensor  # [n_seqs, seq] (bool)
    any_early_correct: torch.Tensor  # [n_seqs, seq] (bool)
    last_layer_nll: torch.Tensor  # [n_seqs, seq] (float32)


@dataclass
class HeadEvalResult:
    """Evaluation summary for a single readout head configuration."""

    kind: str
    n_layers: int
    n_params: int
    val_nll: float
    val_ppl: float
    val_top1: float
    val_top5: float
    delta_nll_vs_last: float
    rescue_rate: float
    regression_rate: float
    net_rescued_tokens: int
    temperature: float
    mean_layer_weights: list[float] | None
    mean_weight_entropy: float | None


def decode_residuals_to_logits(
    model: Any,
    h: torch.Tensor,
    *,
    cast_float: bool = True,
    temperature: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Apply frozen ``final_norm``, ``lm_head``, family logit transform, and optional temperature.

    Args:
        model: Loaded ``interp-engine`` eager model.
        h: Residual tensor of shape ``[..., d_model]``.
        cast_float: If True, cast logits to float32 (used for exact evaluation).
            Setting False keeps native ``lm_head`` dtype (e.g. bfloat16) for faster
            training on large vocabularies.
        temperature: Optional positive scalar divisor applied to logits.

    Returns:
        Logits of shape ``[..., vocab]``.
    """
    w_dtype = model.arch.lm_head.weight.dtype
    x = h.to(dtype=w_dtype)  # [..., d_model]
    x = model.arch.final_norm(x)  # [..., d_model]
    logits = model.arch.lm_head(x)  # [..., vocab]

    logits = apply_logit_transform(
        logits,
        multiplier=getattr(model, "logit_multiplier", None),
        softcap=getattr(model, "final_logit_softcapping", None),
    )

    if cast_float:
        logits = logits.float()

    if temperature is not None:
        temp = (
            temperature.to(dtype=logits.dtype)
            if isinstance(temperature, torch.Tensor)
            else temperature
        )
        logits = logits / temp

    return logits


def chunked_cross_entropy(
    model: Any,
    h: torch.Tensor,
    targets: torch.Tensor,
    *,
    token_chunk_size: int = 1024,
    cast_float: bool = False,
    temperature: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Differentiable mean cross-entropy computed in token chunks to bound vocab memory.

    Args:
        model: Frozen ``interp-engine`` model providing ``final_norm`` and ``lm_head``.
        h: Readout hidden states of shape ``[batch, seq, d_model]``.
        targets: Target token IDs of shape ``[batch, seq]``.
    """
    flat_h = h.reshape(-1, h.shape[-1])  # [n_tokens, d_model]
    flat_t = targets.reshape(-1)  # [n_tokens]
    n_tokens = flat_t.shape[0]

    if n_tokens <= token_chunk_size:
        logits = decode_residuals_to_logits(
            model, flat_h, cast_float=cast_float, temperature=temperature
        )  # [n_tokens, vocab]

        return F.cross_entropy(logits, flat_t)

    total_loss = torch.zeros((), device=h.device, dtype=torch.float32)

    for start in range(0, n_tokens, token_chunk_size):
        end = min(start + token_chunk_size, n_tokens)
        chunk_logits = decode_residuals_to_logits(
            model, flat_h[start:end], cast_float=cast_float, temperature=temperature
        )  # [chunk, vocab]
        chunk_loss = F.cross_entropy(chunk_logits, flat_t[start:end], reduction="sum")
        total_loss = total_loss + chunk_loss.float()

    return total_loss / n_tokens


@torch.no_grad()
def fit_optimal_temperature(
    model: Any,
    train_ds: ResidualDataset,
    *,
    max_seqs: int = 64,
    batch_size: int = 4,
    token_chunk_size: int = 512,
) -> float:
    """Fit a 1-parameter logit temperature on the training split's final-layer residuals."""
    device = model.device
    n_seqs = min(max_seqs, train_ds.residuals.shape[0])
    temps = [round(0.80 + 0.05 * i, 2) for i in range(17)]  # 0.80 .. 1.60
    nll_sums = {tau: 0.0 for tau in temps}
    n_tokens = 0

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        h = train_ds.residuals[start:end, :, -1, :].to(device)  # [batch, seq, d_model]
        t = train_ds.targets[start:end].to(device)  # [batch, seq]

        flat_h = h.reshape(-1, h.shape[-1])  # [n_tokens, d_model]
        flat_t = t.reshape(-1)  # [n_tokens]

        for c_start in range(0, flat_t.shape[0], token_chunk_size):
            c_end = min(c_start + token_chunk_size, flat_t.shape[0])
            logits = decode_residuals_to_logits(model, flat_h[c_start:c_end], cast_float=True)
            targets = flat_t[c_start:c_end]

            for tau in temps:
                nll_sums[tau] += float(
                    F.cross_entropy(logits / tau, targets, reduction="sum").item()
                )

            n_tokens += int(targets.shape[0])

    best_tau = min(temps, key=lambda tau: nll_sums[tau])

    return best_tau


@torch.no_grad()
def run_oracle_diagnostic(
    model: Any,
    val_ds: ResidualDataset,
    *,
    batch_size: int = 4,
    token_chunk_size: int = 512,
) -> OracleDiagnostic:
    """Measure per-layer logit-lens NLL/top-1 and the per-token oracle over the last N layers."""
    n_seqs, seq, n_layers, _ = val_ds.residuals.shape
    device = model.device

    # Store per-token NLL and top-1 correctness for every layer in the window
    all_nll = torch.empty(n_layers, n_seqs, seq, dtype=torch.float32)
    all_correct = torch.empty(n_layers, n_seqs, seq, dtype=torch.bool)

    for layer_offset in range(n_layers):
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            h = val_ds.residuals[start:end, :, layer_offset, :].to(device)  # [batch, seq, d_model]
            t = val_ds.targets[start:end].to(device)  # [batch, seq]

            flat_h = h.reshape(-1, h.shape[-1])  # [n_tokens, d_model]
            flat_t = t.reshape(-1)  # [n_tokens]
            n_tokens = flat_t.shape[0]

            nll_buf = torch.empty(n_tokens, device=device, dtype=torch.float32)
            corr_buf = torch.empty(n_tokens, device=device, dtype=torch.bool)

            for c_start in range(0, n_tokens, token_chunk_size):
                c_end = min(c_start + token_chunk_size, n_tokens)
                logits = decode_residuals_to_logits(model, flat_h[c_start:c_end])  # [chunk, vocab]
                nll_buf[c_start:c_end] = F.cross_entropy(
                    logits, flat_t[c_start:c_end], reduction="none"
                )
                corr_buf[c_start:c_end] = logits.argmax(dim=-1) == flat_t[c_start:c_end]

            all_nll[layer_offset, start:end] = nll_buf.view(end - start, seq).cpu()
            all_correct[layer_offset, start:end] = corr_buf.view(end - start, seq).cpu()

    per_layer_nll: dict[int, float] = {}
    per_layer_top1: dict[int, float] = {}

    for offset, layer_idx in enumerate(val_ds.layer_indices):
        per_layer_nll[layer_idx] = float(all_nll[offset].mean())
        per_layer_top1[layer_idx] = float(all_correct[offset].float().mean())

    oracle_nll = float(all_nll.min(dim=0).values.mean())
    oracle_top1 = float(all_correct.any(dim=0).float().mean())

    last_nll = all_nll[-1]  # [n_seqs, seq]
    last_correct = all_correct[-1]  # [n_seqs, seq]

    if n_layers > 1:
        best_early_nll = all_nll[:-1].min(dim=0).values  # [n_seqs, seq]
        any_early_correct = all_correct[:-1].any(dim=0)  # [n_seqs, seq]
        early_beats_nll = float((best_early_nll < last_nll).float().mean())
        early_right_last_wrong = float((any_early_correct & ~last_correct).float().mean())
        last_right_all_early_wrong = float((last_correct & ~any_early_correct).float().mean())
    else:
        any_early_correct = torch.zeros_like(last_correct)
        early_beats_nll = 0.0
        early_right_last_wrong = 0.0
        last_right_all_early_wrong = 0.0

    return OracleDiagnostic(
        layer_indices=val_ds.layer_indices,
        per_layer_nll=per_layer_nll,
        per_layer_top1=per_layer_top1,
        oracle_nll=oracle_nll,
        oracle_top1=oracle_top1,
        early_beats_last_nll_rate=early_beats_nll,
        early_right_last_wrong_rate=early_right_last_wrong,
        last_right_all_early_wrong_rate=last_right_all_early_wrong,
        last_layer_correct=last_correct,
        any_early_correct=any_early_correct,
        last_layer_nll=last_nll,
    )


@torch.no_grad()
def evaluate_head(
    model: Any,
    head: nn.Module,
    val_ds: ResidualDataset,
    oracle: OracleDiagnostic,
    *,
    kind: str,
    n_layers: int,
    baseline_nll: float | None = None,
    batch_size: int = 4,
    token_chunk_size: int = 512,
) -> HeadEvalResult:
    """Evaluate a trained readout head on validation NLL, top-1/top-5, rescue/regr, and depth."""
    head.eval()
    device = model.device
    sliced = val_ds.slice_last_n(n_layers)  # [n_seqs, seq, n_layers, d_model]
    n_seqs, seq, _, _ = sliced.shape

    temp_attr = getattr(head, "temperature", None)
    temp_val = float(temp_attr.detach().cpu()) if isinstance(temp_attr, torch.Tensor) else 1.0

    head_nll = torch.empty(n_seqs, seq, dtype=torch.float32)
    head_correct = torch.empty(n_seqs, seq, dtype=torch.bool)
    head_top5 = torch.empty(n_seqs, seq, dtype=torch.bool)

    weight_sum = torch.zeros(n_layers, dtype=torch.float64)
    entropy_sum = 0.0
    weight_tokens = 0

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        res_batch = sliced[start:end].to(device=device, dtype=torch.float32)
        # res_batch: [batch, seq, n_layers, d_model]
        t_batch = val_ds.targets[start:end].to(device)  # [batch, seq]

        h_out, weights = head(res_batch, return_weights=True)
        # h_out: [batch, seq, d_model], weights: [batch, seq, n_layers] | None

        if weights is not None:
            w_f32 = weights.float().clamp(min=1e-8)  # [batch, seq, n_layers]
            weight_sum += w_f32.sum(dim=(0, 1)).double().cpu()
            ent = -(w_f32 * w_f32.log()).sum(dim=-1)  # [batch, seq]
            entropy_sum += float(ent.sum().cpu())
            weight_tokens += w_f32.shape[0] * w_f32.shape[1]

        flat_h = h_out.reshape(-1, h_out.shape[-1])  # [n_tokens, d_model]
        flat_t = t_batch.reshape(-1)  # [n_tokens]
        n_tokens = flat_t.shape[0]

        nll_buf = torch.empty(n_tokens, device=device, dtype=torch.float32)
        corr_buf = torch.empty(n_tokens, device=device, dtype=torch.bool)
        top5_buf = torch.empty(n_tokens, device=device, dtype=torch.bool)

        for c_start in range(0, n_tokens, token_chunk_size):
            c_end = min(c_start + token_chunk_size, n_tokens)
            logits = decode_residuals_to_logits(
                model, flat_h[c_start:c_end], cast_float=True, temperature=temp_attr
            )  # [chunk, vocab]
            targets = flat_t[c_start:c_end]  # [chunk]
            nll_buf[c_start:c_end] = F.cross_entropy(logits, targets, reduction="none")
            top5_ids = logits.topk(5, dim=-1).indices  # [chunk, 5]
            corr_buf[c_start:c_end] = top5_ids[:, 0] == targets
            top5_buf[c_start:c_end] = (top5_ids == targets.unsqueeze(-1)).any(dim=-1)

        head_nll[start:end] = nll_buf.view(end - start, seq).cpu()
        head_correct[start:end] = corr_buf.view(end - start, seq).cpu()
        head_top5[start:end] = top5_buf.view(end - start, seq).cpu()

    val_nll = float(head_nll.mean())
    val_ppl = float(math.exp(min(val_nll, 20.0)))
    val_top1 = float(head_correct.float().mean())
    val_top5 = float(head_top5.float().mean())

    ref_nll = baseline_nll if baseline_nll is not None else float(oracle.last_layer_nll.mean())
    delta_nll = val_nll - ref_nll

    # Rescue rate: among tokens where an earlier layer was right and layer L was wrong,
    # what fraction does this head now get right?
    rescuable_mask = oracle.any_early_correct & ~oracle.last_layer_correct
    n_rescuable = int(rescuable_mask.sum())

    if n_rescuable > 0:
        rescue_rate = float((head_correct & rescuable_mask).sum().item() / n_rescuable)
    else:
        rescue_rate = 0.0

    # Regression rate: among tokens where layer L was right, what fraction does this head break?
    n_last_right = int(oracle.last_layer_correct.sum())

    if n_last_right > 0:
        regression_rate = float(
            (~head_correct & oracle.last_layer_correct).sum().item() / n_last_right
        )
    else:
        regression_rate = 0.0

    net_rescued = int(head_correct.sum().item() - oracle.last_layer_correct.sum().item())
    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    mean_weights = (
        [round(float(x / weight_tokens), 4) for x in weight_sum] if weight_tokens > 0 else None
    )
    mean_entropy = (entropy_sum / weight_tokens) if weight_tokens > 0 else None

    return HeadEvalResult(
        kind=kind,
        n_layers=n_layers,
        n_params=n_params,
        val_nll=val_nll,
        val_ppl=val_ppl,
        val_top1=val_top1,
        val_top5=val_top5,
        delta_nll_vs_last=delta_nll,
        rescue_rate=rescue_rate,
        regression_rate=regression_rate,
        net_rescued_tokens=net_rescued,
        temperature=round(temp_val, 4),
        mean_layer_weights=mean_weights,
        mean_weight_entropy=mean_entropy,
    )

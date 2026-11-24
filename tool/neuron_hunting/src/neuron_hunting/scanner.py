"""MLP neuron activation scanning built on interp-engine and lab-core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from lab_core.engine import capture_activations, mlp_address


@dataclass
class NeuronExample:
    """A single token context where a neuron fired strongly."""

    prompt_idx: int
    token_idx: int
    token: str
    context: str
    activation: float


@dataclass
class NeuronSummary:
    """Summary statistics and top-activating contexts for a single MLP neuron."""

    layer: int
    neuron_idx: int
    mean_act: float
    max_act: float
    firing_rate: float
    top_examples: list[NeuronExample] = field(default_factory=list)


def _decode_token(model: Any, token_id: int) -> str:
    if hasattr(model, "to_string"):
        return str(model.to_string([token_id]))
    if hasattr(model, "tokenizer") and model.tokenizer is not None:
        return str(model.tokenizer.decode([token_id]))
    return str(token_id)


def _context_window(
    model: Any,
    token_ids: list[int],
    center_idx: int,
    radius: int = 8,
) -> str:
    start = max(0, center_idx - radius)
    end = min(len(token_ids), center_idx + radius + 1)
    window_ids = token_ids[start:end]
    if hasattr(model, "to_string"):
        return str(model.to_string(window_ids))
    if hasattr(model, "tokenizer") and model.tokenizer is not None:
        return str(model.tokenizer.decode(window_ids))
    return " ".join(str(t) for t in window_ids)


def scan_mlp_neurons(
    model: Any,
    prompts: Sequence[str],
    layer: int,
    *,
    hook: str = "mlp_act",
    top_n_neurons: int = 25,
    top_k_examples: int = 6,
    firing_threshold: float = 0.0,
    neuron_indices: Sequence[int] | None = None,
) -> list[NeuronSummary]:
    """Scan MLP neuron activations across ``prompts`` and rank active/selective neurons.

    Args:
        model: Loaded interp-engine model.
        prompts: Text prompts to scan.
        layer: Transformer layer index.
        hook: Standardized interp-engine MLP hook name (default: ``"mlp_act"``).
        top_n_neurons: Number of highest-max-activation neurons to summarize if
            ``neuron_indices`` is not provided.
        top_k_examples: Number of top-activating token contexts to keep per neuron.
        firing_threshold: Threshold above which a neuron is counted as firing.
        neuron_indices: Optional explicit list of neuron indices to inspect.
    """
    addr = mlp_address(layer, hook=hook)
    tokens, cache = capture_activations(model, list(prompts), [addr])
    acts: torch.Tensor = cache[addr].detach().float().cpu()  # [batch, seq, d_mlp]

    batch_size, seq_len, d_mlp = acts.shape
    flat_acts = acts.reshape(-1, d_mlp)  # [batch * seq, d_mlp]

    mean_acts = flat_acts.mean(dim=0)
    max_acts = flat_acts.max(dim=0).values
    firing_rates = (flat_acts > firing_threshold).float().mean(dim=0)

    if neuron_indices is None:
        k = min(top_n_neurons, d_mlp)
        selected = torch.topk(max_acts, k=k).indices.tolist()
    else:
        selected = list(neuron_indices)

    token_lists = tokens.tolist() if hasattr(tokens, "tolist") else [list(row) for row in tokens]

    summaries: list[NeuronSummary] = []
    for n_idx in selected:
        col = flat_acts[:, n_idx]
        k_ex = min(top_k_examples, col.numel())
        top_vals, top_flat_idx = torch.topk(col, k=k_ex)

        examples: list[NeuronExample] = []
        for val, flat_i in zip(top_vals.tolist(), top_flat_idx.tolist()):
            p_idx = flat_i // seq_len
            t_idx = flat_i % seq_len
            row_ids = token_lists[p_idx] if p_idx < batch_size else []
            tok_id = row_ids[t_idx] if t_idx < len(row_ids) else -1
            examples.append(
                NeuronExample(
                    prompt_idx=p_idx,
                    token_idx=t_idx,
                    token=_decode_token(model, tok_id) if tok_id >= 0 else "",
                    context=_context_window(model, row_ids, t_idx) if row_ids else "",
                    activation=round(float(val), 4),
                )
            )

        summaries.append(
            NeuronSummary(
                layer=layer,
                neuron_idx=int(n_idx),
                mean_act=round(float(mean_acts[n_idx]), 4),
                max_act=round(float(max_acts[n_idx]), 4),
                firing_rate=round(float(firing_rates[n_idx]), 4),
                top_examples=examples,
            )
        )

    return summaries

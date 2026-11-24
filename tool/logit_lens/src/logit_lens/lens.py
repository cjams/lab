"""Efficient Logit Lens implementation built on interp-engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from interp_engine import Address, apply_logit_transform, capture, sync_model


@dataclass
class LogitLensResult:
    """Compact, memory-efficient output of a logit lens pass.

    By default stores only top-k predictions, entropy, KL-divergence to the final
    layer, and optional tracked-token probabilities so large-vocab / long-context
    runs stay lightweight. Set ``return_full_probs=True`` in :func:`logit_lens`
    to also retain the full ``[n_layers, batch, n_pos, vocab]`` tensor.
    """

    addresses: list[Address] # these are the hook points in the model
    str_tokens: list[list[str]]
    positions: list[int]
    top_ids: torch.Tensor  # [n_layers, batch, n_pos, top_k]
    top_probs: torch.Tensor  # [n_layers, batch, n_pos, top_k]
    entropy: torch.Tensor  # [n_layers, batch, n_pos]
    kl_to_final: torch.Tensor  # [n_layers, batch, n_pos]
    tracked_probs: dict[str, torch.Tensor] = field(default_factory=dict)
    probs: torch.Tensor | None = None

    def top_tokens(
        self,
        model: Any,
        layer_idx: int,
        *,
        batch_idx: int = 0,
        pos_idx: int = 0,
    ) -> list[tuple[str, float]]:
        """Return ``[(token_str, prob), ...]`` for a given layer, batch item, and position."""
        ids = self.top_ids[layer_idx, batch_idx, pos_idx].tolist()
        ps = self.top_probs[layer_idx, batch_idx, pos_idx].tolist()

        return [(model.to_string([int(tid)]), float(p)) for tid, p in zip(ids, ps)]

    def to_dict(self, model: Any, *, batch_idx: int = 0) -> dict[str, Any]:
        """Serialize a single batch item to a JSON-friendly dict (e.g. for website viz)."""
        layers_out: list[dict[str, Any]] = []

        for l_idx, addr in enumerate(self.addresses):
            pos_out: list[dict[str, Any]] = []

            for p_idx, orig_pos in enumerate(self.positions):
                entry: dict[str, Any] = {
                    "pos": orig_pos,
                    "input_token": self.str_tokens[batch_idx][orig_pos],
                    "entropy": round(float(self.entropy[l_idx, batch_idx, p_idx]), 4),
                    "kl_to_final": round(float(self.kl_to_final[l_idx, batch_idx, p_idx]), 4),
                    "top_k": [
                        {"token": tok, "prob": round(prob, 5)}
                        for tok, prob in self.top_tokens(
                            model, l_idx, batch_idx=batch_idx, pos_idx=p_idx
                        )
                    ],
                }

                if self.tracked_probs:
                    entry["tracked"] = {
                        label: round(float(t[l_idx, batch_idx, p_idx]), 5)
                        for label, t in self.tracked_probs.items()
                    }
                pos_out.append(entry)

            layers_out.append(
                {
                    "layer": addr.layer,
                    "point": addr.name,
                    "positions": pos_out,
                }
            )

        return {
            "tokens": self.str_tokens[batch_idx],
            "positions": self.positions,
            "layers": layers_out,
        }


def _resolve_tracked_tokens(
    model: Any,
    track_tokens: Sequence[str | int] | None,
) -> tuple[list[str], list[int]]:
    if not track_tokens:
        return [], []

    labels: list[str] = []
    ids: list[int] = []

    for item in track_tokens:
        if isinstance(item, int):
            ids.append(item)
            labels.append(model.to_string([item]))
        else:
            tok_ids = model.to_tokens(item, prepend_bos=False)[0].tolist()

            if not tok_ids:
                raise ValueError(f"Token string {item!r} tokenized to empty sequence.")

            ids.append(int(tok_ids[0]))
            labels.append(item)

    return labels, ids


def _decode_chunk(
    model: Any,
    h: torch.Tensor,
    *,
    apply_final_norm: bool,
    apply_transform: bool,
) -> torch.Tensor:
    """Project ``[N, d_model]`` residuals to ``[N, vocab]`` float32 logits."""
    if hasattr(model, "arch"):
        w_u = model.arch.lm_head.weight
        x = h.to(device=model.device, dtype=w_u.dtype)

        if apply_final_norm:
            x = model.arch.final_norm(x)

        logits = model.arch.lm_head(x)

        if apply_transform:
            logits = apply_logit_transform(
                logits,
                multiplier=getattr(model, "logit_multiplier", None),
                softcap=getattr(model, "final_logit_softcapping", None),
            )

        return logits.float()

    # Backend-agnostic fallback (e.g. vLLM)
    if not apply_final_norm:
        raise ValueError("apply_final_norm=False is only supported on the eager backend.")

    return sync_model(model).decode_residuals(h).float()


def logit_lens(
    model: Any,
    prompts: str | Sequence[str],
    *,
    layers: Sequence[int] | None = None,
    point: str = "resid_post",
    include_embed: bool = False,
    positions: Sequence[int] | None = None,
    apply_final_norm: bool = True,
    apply_transform: bool = True,
    top_k: int = 5,
    track_tokens: Sequence[str | int] | None = None,
    chunk_size: int = 8,
    return_full_probs: bool = False,
) -> LogitLensResult:
    """Run the logit lens across layers efficiently.

    Args:
        model: Loaded ``interp-engine`` model (eager or vLLM).
        prompts: Single prompt string or sequence of prompts.
        layers: Layer indices to inspect (default: all layers).
        point: Residual point name (``"resid_post"``, ``"resid_mid"``, or ``"resid_pre"``).
        include_embed: If True and ``point != "resid_pre"``, prepend ``Address("resid_pre", 0)``.
        positions: Token positions to decode (supports negative indices). Slicing before
            the unembed avoids wasted compute on large vocabularies. ``None`` decodes all.
        apply_final_norm: Apply ``model.arch.final_norm`` before ``lm_head`` (standard).
        apply_transform: Apply family-specific logit softcap / multiplier if present.
        top_k: Number of top predicted tokens to retain per layer/position.
        track_tokens: Optional token strings or IDs whose exact probability is tracked at
            every layer.
        chunk_size: Number of layers to unembed together in one batched matmul.
        return_full_probs: If True, also return the full ``[n_layers, batch, n_pos, vocab]``
            probability tensor on CPU (can be large for big vocabs).
    """
    prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
    layer_indices = list(range(model.n_layers)) if layers is None else list(layers)

    addrs: list[Address] = []

    if include_embed and point != "resid_pre":
        addrs.append(Address("resid_pre", 0))

    addrs.extend(Address(point, l) for l in layer_indices)

    tokens = model.to_tokens(prompt_list)
    cache = capture(model, tokens, addrs)

    str_tokens = [model.to_str_tokens(p) for p in prompt_list]
    sample = cache[addrs[0]]
    batch_size, seq_len, d_model = sample.shape

    if positions is None:
        resolved_positions = list(range(seq_len))
    else:
        resolved_positions = [p if p >= 0 else seq_len + p for p in positions]

    n_pos = len(resolved_positions)
    tracked_labels, tracked_ids = _resolve_tracked_tokens(model, track_tokens)

    # Slice requested positions across all layers before projecting through lm_head
    stacked = torch.stack(
        [cache[addr][:, resolved_positions, :] for addr in addrs],
        dim=0,
    )  # [n_layers, batch, n_pos, d_model]
    n_layers = stacked.shape[0]

    # Compute final-layer reference log-probs first so we can compute KL(p_final || p_l)
    # on the fly without retaining all layer logits in memory.
    with torch.no_grad():
        final_flat = stacked[-1].reshape(-1, d_model)

        final_logits = _decode_chunk(
            model,
            final_flat,
            apply_final_norm=apply_final_norm,
            apply_transform=apply_transform,
        )

        final_log_probs = F.log_softmax(final_logits, dim=-1)
        final_probs = final_log_probs.exp()  # [batch * n_pos, vocab]

        top_ids_chunks: list[torch.Tensor] = []
        top_probs_chunks: list[torch.Tensor] = []
        entropy_chunks: list[torch.Tensor] = []
        kl_chunks: list[torch.Tensor] = []
        tracked_chunks: list[torch.Tensor] = []
        full_probs_chunks: list[torch.Tensor] = []

        for start in range(0, n_layers, chunk_size):
            end = min(start + chunk_size, n_layers)
            c = end - start
            chunk_h = stacked[start:end].reshape(c * batch_size * n_pos, d_model)

            logits = _decode_chunk(
                model,
                chunk_h,
                apply_final_norm=apply_final_norm,
                apply_transform=apply_transform,
            )

            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()

            # Reshape to [c, batch * n_pos, vocab] for vectorized stats
            probs_v = probs.reshape(c, batch_size * n_pos, -1)
            log_probs_v = log_probs.reshape(c, batch_size * n_pos, -1)

            k = min(top_k, probs_v.shape[-1])
            t_probs, t_ids = torch.topk(probs_v, k=k, dim=-1)
            ent = -(probs_v * log_probs_v).sum(dim=-1)

            # KL(p_final || p_l) = sum(p_final * (log p_final - log p_l))
            kl = (final_probs.unsqueeze(0) * (final_log_probs.unsqueeze(0) - log_probs_v)).sum(
                dim=-1
            )

            top_ids_chunks.append(t_ids.reshape(c, batch_size, n_pos, k).cpu())
            top_probs_chunks.append(t_probs.reshape(c, batch_size, n_pos, k).cpu())
            entropy_chunks.append(ent.reshape(c, batch_size, n_pos).cpu())
            kl_chunks.append(kl.reshape(c, batch_size, n_pos).cpu())

            if tracked_ids:
                t_idx = torch.tensor(tracked_ids, device=probs_v.device, dtype=torch.long)
                tracked_chunks.append(
                    probs_v.index_select(-1, t_idx)
                    .reshape(c, batch_size, n_pos, len(tracked_ids))
                    .cpu()
                )

            if return_full_probs:
                full_probs_chunks.append(probs_v.reshape(c, batch_size, n_pos, -1).cpu())

    tracked_out: dict[str, torch.Tensor] = {}

    if tracked_labels:
        tracked_all = torch.cat(tracked_chunks, dim=0)  # [n_layers, batch, n_pos, n_tracked]
        for i, label in enumerate(tracked_labels):
            tracked_out[label] = tracked_all[..., i]

    return LogitLensResult(
        addresses=addrs,
        str_tokens=str_tokens,
        positions=resolved_positions,
        top_ids=torch.cat(top_ids_chunks, dim=0),
        top_probs=torch.cat(top_probs_chunks, dim=0),
        entropy=torch.cat(entropy_chunks, dim=0),
        kl_to_final=torch.cat(kl_chunks, dim=0),
        tracked_probs=tracked_out,
        probs=torch.cat(full_probs_chunks, dim=0) if return_full_probs else None,
    )

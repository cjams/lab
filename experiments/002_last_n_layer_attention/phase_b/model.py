"""Phase B: From-scratch LLaMA-style Transformer with depth-attention variants."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    """Configuration for ~38M-param from-scratch perf/FLOP comparison."""

    vocab_size: int = 50257  # GPT-2 BPE
    n_layers: int = 12
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1408  # SwiGLU hidden dim (~2.75 * d_model, multiple of 64)
    seq_len: int = 512
    qk_norm: bool = True
    # Architecture variant:
    #   "standard"           - Pre-Norm Transformer baseline
    #   "last_n_readout"     - Standard backbone + multi-head pure depth routing at final readout
    #   "last_n_readout_rot" - Same as last_n_readout with learned orthogonal basis rotation R
    #   "block_attnres"      - Kimi Block AttnRes (static pseudo-query over block summaries)
    #   "dca"                - DeepCrossAttention (Heddes et al. 2025, separate Q/K/V/MLP routing)
    #   "sliding_mh_attnres" - Multi-head pure depth routing at every layer over last N states
    arch: str = "standard"
    depth_window: int = 4  # Last N layers for last_n_readout / sliding_mh_attnres
    depth_heads: int = 16  # Channel heads for multi-head depth routing (d_model % depth_heads == 0)
    n_blocks: int = 4  # Number of blocks for block_attnres (n_layers % n_blocks == 0)


class RMSNorm(nn.Module):
    """Fused RMSNorm across the trailing ``d_model`` dimension."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim]
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _build_rope_tables(
    seq_len: int,
    d_head: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute ``(cos, sin)`` tables of shape ``[seq, d_head // 2]``."""
    half = d_head // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)  # [seq]
    angles = torch.outer(pos, inv_freq)  # [seq, d_head // 2]

    return angles.cos(), angles.sin()


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to ``x`` of shape ``[batch, n_heads, seq, d_head]``."""
    x1 = x[..., ::2]  # [batch, n_heads, seq, d_head // 2]
    x2 = x[..., 1::2]  # [batch, n_heads, seq, d_head // 2]

    rot1 = x1 * cos - x2 * sin  # [batch, n_heads, seq, d_head // 2]
    rot2 = x1 * sin + x2 * cos  # [batch, n_heads, seq, d_head // 2]

    return torch.stack((rot1, rot2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Causal multi-head self-attention with RoPE and optional QK-Norm."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0

        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model

        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.d_head) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.d_head) if cfg.qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x: [batch, seq, d_model]
        return self.forward_qkv(x, x, x, cos, sin)

    def forward_qkv(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x_q, x_k, x_v: [batch, seq, d_model]
        batch, seq, _ = x_q.shape

        if x_q is x_k and x_k is x_v:
            qkv = self.qkv_proj(x_q)  # [batch, seq, 3 * d_model]
            q, k, v = qkv.chunk(3, dim=-1)  # each: [batch, seq, d_model]
        else:
            w_q, w_k, w_v = self.qkv_proj.weight.chunk(3, dim=0)  # each: [d_model, d_model]
            q = F.linear(x_q, w_q)  # [batch, seq, d_model]
            k = F.linear(x_k, w_k)  # [batch, seq, d_model]
            v = F.linear(x_v, w_v)  # [batch, seq, d_model]

        q = q.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)
        # q, k, v: [batch, n_heads, seq, d_head]

        q = _apply_rope(self.q_norm(q), cos, sin)  # [batch, n_heads, seq, d_head]
        k = _apply_rope(self.k_norm(k), cos, sin)  # [batch, n_heads, seq, d_head]

        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # context: [batch, n_heads, seq, d_head]
        context = context.transpose(1, 2).reshape(batch, seq, self.d_model)

        return self.out_proj(context)  # [batch, seq, d_model]


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network without biases."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, d_model]
        hidden = F.silu(self.w_gate(x)) * self.w_up(x)  # [batch, seq, d_ff]

        return self.w_down(hidden)  # [batch, seq, d_model]


class TransformerBlock(nn.Module):
    """Standard Pre-Norm Transformer block exposing separate attn and mlp sublayers."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg)

    def attn_delta(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, d_model] -> delta: [batch, seq, d_model]
        return self.attn(self.attn_norm(x), cos, sin)

    def attn_delta_qkv(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x_q, x_k, x_v: [batch, seq, d_model] -> delta: [batch, seq, d_model]
        return self.attn.forward_qkv(
            self.attn_norm(x_q),
            self.attn_norm(x_k),
            self.attn_norm(x_v),
            cos,
            sin,
        )

    def mlp_delta(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, d_model] -> delta: [batch, seq, d_model]
        return self.mlp(self.mlp_norm(x))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq, d_model]
        x = x + self.attn_delta(x, cos, sin)
        x = x + self.mlp_delta(x)

        return x


class MultiHeadDepthRouter(nn.Module):
    """Per-token, multi-head pure-routing depth attention over the last N residual states.

    When ``use_orthogonal_rotation=True``, applies a learned orthogonal basis rotation
    ``R`` (``R^T R = I``) before slicing into ``n_heads`` chunks and applies ``R^T``
    afterward, letting heads route along learned feature subspaces instead of raw
    coordinate chunks while preserving exact identity when all weight sits on layer L.
    """

    def __init__(
        self,
        d_model: int,
        max_window: int,
        *,
        n_heads: int = 16,
        init_last_bias: float = 2.0,
        use_orthogonal_rotation: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.max_window = max_window
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_orthogonal_rotation = use_orthogonal_rotation

        self.query_norm = RMSNorm(d_model)
        self.key_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)

        # Indexed from newest (slot -1) backward so variable window <= max_window works cleanly
        self.depth_emb = nn.Parameter(torch.zeros(max_window, n_heads, self.d_head))
        nn.init.normal_(self.depth_emb, std=0.02)

        init_bias = torch.zeros(n_heads, max_window)
        init_bias[:, -1] = init_last_bias
        self.depth_bias = nn.Parameter(init_bias)

        if use_orthogonal_rotation:
            rot_lin = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(rot_lin.weight)
            self.rot: nn.Module | None = nn.utils.parametrizations.orthogonal(
                rot_lin,
                orthogonal_map="cayley",
            )
        else:
            self.rot = None

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # residuals: [batch, seq, n_layers, d_model] (ordered oldest -> newest)
        batch, seq, n_layers, _ = residuals.shape
        h_last = residuals[:, :, -1, :]  # [batch, seq, d_model]

        q = self.q_proj(self.query_norm(h_last)).view(batch, seq, self.n_heads, self.d_head)
        # q: [batch, seq, n_heads, d_head]

        k = self.k_proj(self.key_norm(residuals)).view(
            batch, seq, n_layers, self.n_heads, self.d_head
        )
        emb = self.depth_emb[-n_layers:].view(1, 1, n_layers, self.n_heads, self.d_head)
        k = k + emb  # [batch, seq, n_layers, n_heads, d_head]

        scale = 1.0 / math.sqrt(self.d_head)
        # Dot q [batch, seq, n_heads, 1, d_head] with k [batch, seq, n_heads, n_layers, d_head]
        k_t = k.transpose(2, 3)  # [batch, seq, n_heads, n_layers, d_head]
        scores = (q.unsqueeze(3) * k_t).sum(dim=-1) * scale  # [batch, seq, n_heads, n_layers]
        scores = scores + self.depth_bias[:, -n_layers:].view(1, 1, self.n_heads, n_layers)

        weights = F.softmax(scores.float(), dim=-1).to(residuals.dtype)
        # weights: [batch, seq, n_heads, n_layers]

        if self.rot is not None:
            # Rotate into learned orthogonal feature basis R before head slicing
            rot_w = self.rot.weight.to(residuals.dtype)  # [d_model, d_model]
            v_src = F.linear(residuals, rot_w)  # [batch, seq, n_layers, d_model]
            v = v_src.view(batch, seq, n_layers, self.n_heads, self.d_head).transpose(2, 3)
            # v: [batch, seq, n_heads, n_layers, d_head]
            mixed_rot = (weights.unsqueeze(-1) * v).sum(dim=3).reshape(batch, seq, self.d_model)
            # Un-rotate back via R^T so R^T (R h_L) == h_L when alpha_L == 1
            out = F.linear(mixed_rot, rot_w.transpose(0, 1))  # [batch, seq, d_model]
        else:
            # Identity values: slice raw residual states per head without rotation
            v = residuals.view(batch, seq, n_layers, self.n_heads, self.d_head).transpose(2, 3)
            # v: [batch, seq, n_heads, n_layers, d_head]
            out = (weights.unsqueeze(-1) * v).sum(dim=3).reshape(batch, seq, self.d_model)

        if return_weights:
            return out, weights

        return out


class GRNv3Router(nn.Module):
    """DeepCrossAttention GRN-v3 (Heddes et al., ICML 2025, Fig. 3 & Sec. 3.1).

    Computes dimension-dependent + input-dependent ReLU-gated weights over the stack
    of prior block outputs ``G_t = [f_0(x), f_1, ..., f_{t-1}]``:

        weights = ReLU((RMSNorm(G_t) @ w_t).unsqueeze(-1) + b_t)
        out     = sum_i weights[i] * G_t[i]

    With ``w_t = 0`` and ``b_t = 1`` at initialization, ``ReLU(0 + 1) = 1``,
    recovering the exact standard Transformer residual sum at step 0.
    """

    def __init__(self, d_model: int, n_sources: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.w = nn.Parameter(torch.zeros(d_model))  # [d_model]
        self.b = nn.Parameter(torch.ones(n_sources, d_model))  # [n_sources, d_model]

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [n_sources, batch, seq, d_model]
        normed = self.norm(states)  # [n_sources, batch, seq, d_model]
        dyn = torch.matmul(normed, self.w.to(normed.dtype))  # [n_sources, batch, seq]
        bias = self.b.to(normed.dtype).unsqueeze(1).unsqueeze(1)  # [n_sources, 1, 1, d_model]
        weights = F.relu(dyn.unsqueeze(-1) + bias)  # [n_sources, batch, seq, d_model]

        return (weights.to(states.dtype) * states).sum(dim=0)  # [batch, seq, d_model]


class StaticPseudoQueryAttnRes(nn.Module):
    """Kimi Block AttnRes aggregation: single fixed learned pseudo-query over block states."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.key_norm = RMSNorm(d_model)
        # Zero-init pseudo-query as in the AttnRes paper (uniform weights at step 0)
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [n_sources, batch, seq, d_model]
        normed = self.key_norm(states)  # [n_sources, batch, seq, d_model]
        scores = torch.matmul(normed, self.query)  # [n_sources, batch, seq]
        weights = F.softmax(scores.float(), dim=0).to(states.dtype)  # [n_sources, batch, seq]

        return (weights.unsqueeze(-1) * states).sum(dim=0)  # [batch, seq, d_model]


class MiniGPT(nn.Module):
    """Minimal LLaMA-style GPT supporting standard, last_n_readout, block_attnres, sliding_mh."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Tie input embedding and output unembedding weights
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = _build_rope_tables(cfg.seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)  # [seq, d_head // 2]
        self.register_buffer("rope_sin", sin, persistent=False)  # [seq, d_head // 2]

        # Architecture-specific depth-attention modules
        if cfg.arch in ("last_n_readout", "last_n_readout_rot"):
            self.readout_router = MultiHeadDepthRouter(
                cfg.d_model,
                cfg.depth_window,
                n_heads=cfg.depth_heads,
                use_orthogonal_rotation=(cfg.arch == "last_n_readout_rot"),
            )
        else:
            self.readout_router = None

        if cfg.arch == "dca":
            # Exact Heddes et al. (ICML 2025) Fig. 4: 3 independent GRN-v3 instances (Q, K, V)
            # per decoder block over prior block outputs, plus 1 final readout GRN-v3.
            self.dca_q = nn.ModuleList(
                [GRNv3Router(cfg.d_model, l_idx + 1) for l_idx in range(cfg.n_layers)]
            )
            self.dca_k = nn.ModuleList(
                [GRNv3Router(cfg.d_model, l_idx + 1) for l_idx in range(cfg.n_layers)]
            )
            self.dca_v = nn.ModuleList(
                [GRNv3Router(cfg.d_model, l_idx + 1) for l_idx in range(cfg.n_layers)]
            )
            self.dca_out = GRNv3Router(cfg.d_model, cfg.n_layers + 1)
        else:
            self.dca_q = None
            self.dca_k = None
            self.dca_v = None
            self.dca_out = None

        if cfg.arch == "block_attnres":
            assert cfg.n_layers % cfg.n_blocks == 0
            self.block_size = cfg.n_layers // cfg.n_blocks
            # One pseudo-query before each attn sublayer, each mlp sublayer, and final readout
            self.attn_res_attn = nn.ModuleList(
                [StaticPseudoQueryAttnRes(cfg.d_model) for _ in range(cfg.n_layers)]
            )
            self.attn_res_mlp = nn.ModuleList(
                [StaticPseudoQueryAttnRes(cfg.d_model) for _ in range(cfg.n_layers)]
            )
            self.attn_res_out = StaticPseudoQueryAttnRes(cfg.d_model)
        else:
            self.block_size = 0
            self.attn_res_attn = None
            self.attn_res_mlp = None
            self.attn_res_out = None

        if cfg.arch == "sliding_mh_attnres":
            # One multi-head router before layers 1..L-1 and one at final readout
            self.layer_routers = nn.ModuleList(
                [
                    MultiHeadDepthRouter(
                        cfg.d_model,
                        cfg.depth_window,
                        n_heads=cfg.depth_heads,
                    )
                    for _ in range(cfg.n_layers)
                ]
            )
        else:
            self.layer_routers = None

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.cfg.n_layers)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                # Preserve exact zero-init on DCARouter dynamic projections and eye-init on rot
                if hasattr(module, "parametrizations"):
                    continue

                nn.init.normal_(module.weight, mean=0.0, std=std)

        # Residual output projections scaled by 1 / sqrt(2 * n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        return_layer_states: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Run the Transformer stack and return final readout state ``[batch, seq, d_model]``."""
        # input_ids: [batch, seq]
        _, seq = input_ids.shape
        x = self.tok_emb(input_ids)  # [batch, seq, d_model]

        cos = self.rope_cos[:seq].view(1, 1, seq, -1).to(x.dtype)
        sin = self.rope_sin[:seq].view(1, 1, seq, -1).to(x.dtype)

        layer_states: list[torch.Tensor] = []

        if self.cfg.arch == "standard":
            for block in self.blocks:
                x = block(x, cos, sin)  # [batch, seq, d_model]

                if return_layer_states:
                    layer_states.append(x)

            return x, (layer_states if return_layer_states else None)

        if self.cfg.arch in ("last_n_readout", "last_n_readout_rot"):
            assert self.readout_router is not None
            keep_from = self.cfg.n_layers - self.cfg.depth_window
            recent: list[torch.Tensor] = []

            for idx, block in enumerate(self.blocks):
                x = block(x, cos, sin)  # [batch, seq, d_model]

                if idx >= keep_from:
                    recent.append(x)

                if return_layer_states:
                    layer_states.append(x)

            stacked = torch.stack(recent, dim=2)  # [batch, seq, n_layers_win, d_model]
            out = self.readout_router(stacked)  # [batch, seq, d_model]
            assert isinstance(out, torch.Tensor)

            return out, (layer_states if return_layer_states else None)

        if self.cfg.arch == "dca":
            assert self.dca_q is not None and self.dca_k is not None and self.dca_v is not None
            assert self.dca_out is not None

            # Stack of individual prior block outputs [f_0(x) = embed, f_1, ..., f_{t-1}]
            outputs: list[torch.Tensor] = [x]

            for idx, block in enumerate(self.blocks):
                stacked = torch.stack(outputs, dim=0)  # [idx + 1, batch, seq, d_model]
                x_q = self.dca_q[idx](stacked)  # [batch, seq, d_model]
                x_k = self.dca_k[idx](stacked)  # [batch, seq, d_model]
                x_v = self.dca_v[idx](stacked)  # [batch, seq, d_model]

                attn_out = block.attn_delta_qkv(x_q, x_k, x_v, cos, sin)  # [batch, seq, d_model]
                # Fig. 4: v skips into FFN input; block output is pure delta (attn_out + mlp_out)
                mlp_out = block.mlp_delta(x_v + attn_out)  # [batch, seq, d_model]
                block_out = attn_out + mlp_out  # [batch, seq, d_model]
                outputs.append(block_out)

                if return_layer_states:
                    layer_states.append(torch.stack(outputs, dim=0).sum(dim=0))

            out = self.dca_out(torch.stack(outputs, dim=0))  # [batch, seq, d_model]

            return out, (layer_states if return_layer_states else None)

        if self.cfg.arch == "block_attnres":
            assert self.attn_res_attn is not None
            assert self.attn_res_mlp is not None
            assert self.attn_res_out is not None

            # Completed block summaries start with token embedding b_0
            completed: list[torch.Tensor] = [x]
            partial: torch.Tensor | None = None

            for idx, block in enumerate(self.blocks):
                # Start a new block boundary every block_size layers
                if idx > 0 and idx % self.block_size == 0 and partial is not None:
                    completed.append(partial)
                    partial = None

                # Attention sublayer input via depth attention over completed blocks + partial
                sources_attn = completed if partial is None else [*completed, partial]
                h_attn = self.attn_res_attn[idx](torch.stack(sources_attn, dim=0))
                delta_attn = block.attn_delta(h_attn, cos, sin)  # [batch, seq, d_model]
                partial = delta_attn if partial is None else (partial + delta_attn)

                # MLP sublayer input via depth attention over completed blocks + updated partial
                sources_mlp = [*completed, partial]
                h_mlp = self.attn_res_mlp[idx](torch.stack(sources_mlp, dim=0))
                delta_mlp = block.mlp_delta(h_mlp)  # [batch, seq, d_model]
                partial = partial + delta_mlp

                if return_layer_states:
                    layer_states.append(partial)

            if partial is not None:
                completed.append(partial)

            out = self.attn_res_out(torch.stack(completed, dim=0))  # [batch, seq, d_model]

            return out, (layer_states if return_layer_states else None)

        if self.cfg.arch == "sliding_mh_attnres":
            assert self.layer_routers is not None
            history: list[torch.Tensor] = [x]

            for idx, block in enumerate(self.blocks):
                if idx == 0:
                    h_in = x
                else:
                    win = history[-self.cfg.depth_window :]
                    h_in = self.layer_routers[idx - 1](torch.stack(win, dim=2))

                x = block(h_in, cos, sin)  # [batch, seq, d_model]
                history.append(x)

                if return_layer_states:
                    layer_states.append(x)

            win_out = history[-self.cfg.depth_window :]
            out = self.layer_routers[-1](torch.stack(win_out, dim=2))  # [batch, seq, d_model]

            return out, (layer_states if return_layer_states else None)

        raise ValueError(f"Unknown arch: {self.cfg.arch!r}")

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # input_ids: [batch, seq], targets: [batch, seq] | None
        h, _ = self.forward_hidden(input_ids, return_layer_states=False)  # [batch, seq, d_model]
        logits = self.lm_head(self.final_norm(h))  # [batch, seq, vocab]

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        return logits, loss


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_params, non_embedding_params)``."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = model.tok_emb.weight.numel() if hasattr(model, "tok_emb") else 0

    return total, total - emb


def estimate_train_flops_per_token(cfg: ModelConfig, model: MiniGPT) -> float:
    """Estimate forward+backward FLOPs per token (standard 6*N + attention + depth-routing).

    Uses 6 FLOPs/param/token for linear matmuls (2 fwd + 4 bwd) plus exact causal
    self-attention FLOPs (6 * 2 * n_layers * seq_len * d_model / 2 for causal) and
    depth-attention QK/V FLOPs.
    """
    _, non_embed = count_parameters(model)

    # Linear projections (excluding tied embedding lookup, including lm_head)
    lm_head_params = cfg.d_model * cfg.vocab_size
    linear_flops = 6.0 * (non_embed + lm_head_params)

    # Causal self-attention QK^T and AV (half of full seq*seq due to causal mask)
    attn_flops = 6.0 * cfg.n_layers * (2.0 * cfg.seq_len * cfg.d_model)

    # Depth-attention dot products + weighted sums (linear Q/K projections are already in non_embed)
    depth_flops = 0.0

    if cfg.arch in ("last_n_readout", "last_n_readout_rot"):
        # Q.K + weighted V over depth_window (plus R^T un-rotation matmul if rot enabled)
        depth_flops = 6.0 * (2.0 * cfg.depth_window * cfg.d_model)

        if cfg.arch == "last_n_readout_rot":
            # Forward applies R to depth_window states and R^T to 1 state
            depth_flops += 6.0 * cfg.depth_window * cfg.d_model * cfg.d_model
    elif cfg.arch == "dca":
        # 3 GRN-v3 branches (Q, K, V) per layer + 1 final readout averaging ~(L+1)/2 sources
        avg_sources = (cfg.n_layers + 1) / 2.0
        n_calls = 3 * cfg.n_layers + 1
        depth_flops = 6.0 * n_calls * (2.0 * avg_sources * cfg.d_model)
    elif cfg.arch == "block_attnres":
        avg_sources = (cfg.n_blocks + 1) / 2.0
        n_calls = 2 * cfg.n_layers + 1
        depth_flops = 6.0 * n_calls * (2.0 * avg_sources * cfg.d_model)
    elif cfg.arch == "sliding_mh_attnres":
        depth_flops = 6.0 * cfg.n_layers * (2.0 * cfg.depth_window * cfg.d_model)

    return linear_flops + attn_flops + depth_flops

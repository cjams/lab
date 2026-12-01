"""Readout heads that attend over the last N residual states of a Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """Simple RMSNorm used inside readout heads to equalize norm growth across depth."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., d_model]
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f32 * rms * self.weight.float()

        return out.to(orig_dtype)


def _build_rope_cache(
    seq_len: int,
    d_head: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)`` tables of shape ``[seq, d_head // 2]``."""
    half = d_head // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )  # [d_head // 2]
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)  # [seq]
    angles = torch.outer(positions, inv_freq)  # [seq, d_head // 2]

    return angles.cos().to(dtype), angles.sin().to(dtype)


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to ``x`` of shape ``[..., seq, d_head]``."""
    # Split along last dim into even/odd halves
    x1 = x[..., ::2]  # [..., seq, d_head // 2]
    x2 = x[..., 1::2]  # [..., seq, d_head // 2]

    rot1 = x1 * cos - x2 * sin  # [..., seq, d_head // 2]
    rot2 = x1 * sin + x2 * cos  # [..., seq, d_head // 2]

    # Interleave back to [..., seq, d_head]
    out = torch.stack((rot1, rot2), dim=-1).flatten(-2)

    return out


class LastLayerHead(nn.Module):
    """Baseline (N=1): passes through the final layer residual state unchanged."""

    def __init__(self, d_model: int, n_layers: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # residuals: [batch, seq, n_layers, d_model]
        out = residuals[:, :, -1, :]  # [batch, seq, d_model]

        if not return_weights:
            return out, None

        batch, seq, n_layers, _ = residuals.shape
        weights = torch.zeros(
            batch, seq, n_layers, device=residuals.device, dtype=residuals.dtype
        )
        weights[:, :, -1] = 1.0

        return out, weights


class StaticMixHead(nn.Module):
    """Control: learned static softmax weights over the last N residual states."""

    def __init__(self, d_model: int, n_layers: int, init_last_bias: float = 4.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        init_logits = torch.zeros(n_layers)  # [n_layers]
        init_logits[-1] = init_last_bias
        self.layer_logits = nn.Parameter(init_logits)

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # residuals: [batch, seq, n_layers, d_model]
        weights = F.softmax(self.layer_logits.float(), dim=0).to(residuals.dtype)  # [n_layers]
        out = torch.einsum("n,bsnd->bsd", weights, residuals)  # [batch, seq, d_model]

        if not return_weights:
            return out, None

        batch, seq, _, _ = residuals.shape
        expanded = weights.view(1, 1, -1).expand(batch, seq, -1)  # [batch, seq, n_layers]

        return out, expanded


class PseudoQueryHead(nn.Module):
    """Control (AttnRes-style): fixed learned query attending over RMSNorm'd last-N states."""

    def __init__(self, d_model: int, n_layers: int, init_last_bias: float = 4.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        self.key_norm = RMSNorm(d_model)
        self.query = nn.Parameter(torch.zeros(d_model))  # [d_model]

        init_bias = torch.zeros(n_layers)  # [n_layers]
        init_bias[-1] = init_last_bias
        self.depth_bias = nn.Parameter(init_bias)

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # residuals: [batch, seq, n_layers, d_model]
        normed = self.key_norm(residuals)  # [batch, seq, n_layers, d_model]
        scale = 1.0 / math.sqrt(self.d_model)

        scores = torch.einsum("d,bsnd->bsn", self.query, normed) * scale  # [batch, seq, n_layers]
        scores = scores + self.depth_bias.view(1, 1, -1)  # [batch, seq, n_layers]
        weights = F.softmax(scores.float(), dim=-1).to(residuals.dtype)  # [batch, seq, n_layers]

        out = torch.einsum("bsn,bsnd->bsd", weights, residuals)  # [batch, seq, d_model]

        return out, (weights if return_weights else None)


class HouseholderOrthogonal(nn.Module):
    """Exact orthogonal linear map ``R = H_K ... H_1`` parameterized by K Householder vectors.

    Initialized in identical adjacent pairs so ``H_{2i} H_{2i-1} = I`` at step 0
    (exact identity initialization with non-zero gradients) while guaranteeing
    ``R^T R = I`` at every step in ``O(K * d_model)`` time and parameters.
    """

    def __init__(self, d_model: int, n_reflections: int = 32) -> None:
        super().__init__()

        if n_reflections % 2 != 0:
            raise ValueError(f"n_reflections ({n_reflections}) must be even for paired eye-init.")

        self.d_model = d_model
        self.n_reflections = n_reflections

        half = n_reflections // 2
        base = torch.randn(half, d_model)  # [half, d_model]
        paired = torch.repeat_interleave(base, repeats=2, dim=0)  # [n_reflections, d_model]
        self.vectors = nn.Parameter(paired)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``R x`` to tensor of shape ``[..., d_model]``."""
        y = x
        vecs = self.vectors.to(dtype=x.dtype)  # [n_reflections, d_model]

        for idx in range(self.n_reflections):
            u = vecs[idx]  # [d_model]
            denom = u.dot(u).clamp(min=1e-8)
            proj = torch.matmul(y, u)  # [...]
            y = y - (2.0 / denom) * proj.unsqueeze(-1) * u

        return y

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``R^T x`` (exact inverse, reflections in reverse order)."""
        y = x
        vecs = self.vectors.to(dtype=x.dtype)  # [n_reflections, d_model]

        for idx in range(self.n_reflections - 1, -1, -1):
            u = vecs[idx]  # [d_model]
            denom = u.dot(u).clamp(min=1e-8)
            proj = torch.matmul(y, u)  # [...]
            y = y - (2.0 / denom) * proj.unsqueeze(-1) * u

        return y


class DynamicDepthHead(nn.Module):
    """Dynamic-query attention over the last N residual states at each token position.

    Supports two value modes:
        - ``"route"``: pure routing (identity values); each head forms a convex combination of its
          channel slice across the last N residual states without rotating the representation
          (or inside a learned orthogonal basis ``R`` when ``use_orthogonal_rotation=True``).
        - ``"gated"``: learned subspace read via ``v_proj`` written back with a zero-initialized
          residual projection ``h_last + out_proj(context)``.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        *,
        n_heads: int = 8,
        d_qk: int | None = None,
        mode: str = "route",
        init_last_bias: float = 4.0,
        use_orthogonal_rotation: bool = False,
        n_reflections: int = 32,
    ) -> None:
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        if mode not in ("route", "gated"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'route' or 'gated'.")

        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        # Decoupled Q/K head dim allows low-param routing on large d_model backbones
        self.d_qk = self.d_head if d_qk is None else d_qk
        self.qk_dim = self.n_heads * self.d_qk
        self.mode = mode
        self.use_orthogonal_rotation = use_orthogonal_rotation

        self.query_norm = RMSNorm(d_model)
        self.key_norm = RMSNorm(d_model)

        self.q_proj = nn.Linear(d_model, self.qk_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.qk_dim, bias=False)

        # Relative depth key embedding so each head knows which prior layer it is inspecting
        self.depth_emb = nn.Parameter(torch.zeros(n_layers, n_heads, self.d_qk))
        nn.init.normal_(self.depth_emb, std=0.02)

        # Bias toward final layer at init so pure-routing starts near pretrained baseline
        init_bias = torch.zeros(n_heads, n_layers)  # [n_heads, n_layers]
        init_bias[:, -1] = init_last_bias
        self.depth_bias = nn.Parameter(init_bias)

        if mode == "route" and use_orthogonal_rotation:
            self.rot: HouseholderOrthogonal | None = HouseholderOrthogonal(
                d_model, n_reflections=n_reflections
            )
        else:
            self.rot = None

        if mode == "gated":
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            # Zero-init output projection so training begins at exact pretrained parity
            nn.init.zeros_(self.out_proj.weight)
        else:
            self.v_proj = None
            self.out_proj = None

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
        return_per_head_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # residuals: [batch, seq, n_layers, d_model]
        batch, seq, n_layers, _ = residuals.shape
        h_last = residuals[:, :, -1, :]  # [batch, seq, d_model]

        q_in = self.query_norm(h_last)  # [batch, seq, d_model]
        k_in = self.key_norm(residuals)  # [batch, seq, n_layers, d_model]

        q = self.q_proj(q_in).view(batch, seq, self.n_heads, self.d_qk)
        # q: [batch, seq, n_heads, d_qk]

        k = self.k_proj(k_in).view(batch, seq, n_layers, self.n_heads, self.d_qk)
        k = k + self.depth_emb.view(1, 1, n_layers, self.n_heads, self.d_qk)
        # k: [batch, seq, n_layers, n_heads, d_qk]

        scale = 1.0 / math.sqrt(self.d_qk)
        k_t = k.transpose(2, 3)  # [batch, seq, n_heads, n_layers, d_qk]
        scores = (q.unsqueeze(3) * k_t).sum(dim=-1) * scale  # [batch, seq, n_heads, n_layers]
        scores = scores + self.depth_bias.view(1, 1, self.n_heads, n_layers)
        weights = F.softmax(scores.float(), dim=-1).to(residuals.dtype)
        # weights: [batch, seq, n_heads, n_layers]

        if self.mode == "route":
            v_src = self.rot(residuals) if self.rot is not None else residuals
            # v_src: [batch, seq, n_layers, d_model]
            v = v_src.view(batch, seq, n_layers, self.n_heads, self.d_head).transpose(2, 3)
            # v: [batch, seq, n_heads, n_layers, d_head]
            mixed = (weights.unsqueeze(-1) * v).sum(dim=3).reshape(batch, seq, self.d_model)
            out = self.rot.inverse(mixed) if self.rot is not None else mixed
            # out: [batch, seq, d_model]
        else:
            assert self.v_proj is not None and self.out_proj is not None
            v = self.v_proj(k_in).view(batch, seq, n_layers, self.n_heads, self.d_head)
            v_t = v.transpose(2, 3)  # [batch, seq, n_heads, n_layers, d_head]
            mixed = (weights.unsqueeze(-1) * v_t).sum(dim=3).reshape(batch, seq, self.d_model)
            delta = self.out_proj(mixed)  # [batch, seq, d_model]
            out = h_last + delta  # [batch, seq, d_model]

        if return_per_head_weights:
            return out, weights

        if not return_weights:
            return out, None

        # Average depth weights across heads for reporting
        mean_weights = weights.mean(dim=2)  # [batch, seq, n_layers]

        return out, mean_weights


class SeqDepthHead(nn.Module):
    """2D Causal Sequence x Depth attention over past tokens (s <= t) and the last N layers.

    Queries at token ``t`` come from ``h_last[:, t]``; keys and values span the 2D grid of
    ``(past token s <= t, relative layer n in last N)`` with RoPE on token positions and learned
    depth embeddings on the layer axis.

    Supports two value modes:
        - ``"route"``: pure routing (identity values); each head forms a convex combination of
          raw residual slices across causal ``(s <= t, layer)`` slots without rotating them.
        - ``"gated"``: learned subspace read via ``v_proj`` written back with a zero-initialized
          residual projection ``h_last + out_proj(context)``.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        *,
        n_heads: int = 8,
        mode: str = "gated",
        init_self_last_bias: float = 10.0,
    ) -> None:
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        if mode not in ("route", "gated"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'route' or 'gated'.")

        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.mode = mode

        self.query_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)

        # Learned relative-depth embeddings added to keys
        self.depth_emb = nn.Parameter(torch.zeros(n_layers, n_heads, self.d_head))
        nn.init.normal_(self.depth_emb, std=0.02)

        if mode == "gated":
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            # Zero-init output projection so training starts at exact pretrained parity
            nn.init.zeros_(self.out_proj.weight)
            self.depth_bias = None
            self.self_last_bias = None
        else:
            self.v_proj = None
            self.out_proj = None
            # Per-head depth bias and strong diagonal bias on (s == t, final layer) so
            # pure routing starts near identity h_last even over seq * n_layers keys
            self.depth_bias = nn.Parameter(torch.zeros(n_heads, n_layers))
            self.self_last_bias = nn.Parameter(torch.full((n_heads,), init_self_last_bias))

    def _causal_2d_mask(self, seq: int, n_layers: int, device: torch.device) -> torch.Tensor:
        """Boolean mask of shape ``[seq, seq * n_layers]`` where True means allowed."""
        base = torch.tril(torch.ones(seq, seq, device=device, dtype=torch.bool))  # [seq, seq]
        # Each token position s expands to n_layers consecutive key slots
        mask = base.unsqueeze(-1).expand(seq, seq, n_layers).reshape(seq, seq * n_layers)

        return mask

    def _route_additive_bias(
        self,
        seq: int,
        n_layers: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Additive attention bias of shape ``[1, n_heads, seq, seq * n_layers]`` for routing."""
        assert self.depth_bias is not None and self.self_last_bias is not None

        mask = self._causal_2d_mask(seq, n_layers, device)  # [seq, seq * n_layers]

        # Broadcast depth_bias [n_heads, n_layers] across [n_heads, seq, seq, n_layers]
        bias = self.depth_bias.view(self.n_heads, 1, 1, n_layers).expand(
            self.n_heads, seq, seq, n_layers
        ).clone()

        # Add learned self_last_bias on the (s == t, final layer) diagonal
        diag = torch.arange(seq, device=device)  # [seq]
        bias[:, diag, diag, -1] = bias[:, diag, diag, -1] + self.self_last_bias.view(
            self.n_heads, 1
        )

        bias = bias.reshape(1, self.n_heads, seq, seq * n_layers)
        bias = bias.masked_fill(~mask.view(1, 1, seq, seq * n_layers), float("-inf"))

        return bias.to(dtype)

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # residuals: [batch, seq, n_layers, d_model]
        batch, seq, n_layers, _ = residuals.shape
        h_last = residuals[:, :, -1, :]  # [batch, seq, d_model]

        q_in = self.query_norm(h_last)  # [batch, seq, d_model]
        kv_in = self.kv_norm(residuals)  # [batch, seq, n_layers, d_model]

        cos, sin = _build_rope_cache(seq, self.d_head, residuals.device, residuals.dtype)
        # cos, sin: [seq, d_head // 2]

        q = self.q_proj(q_in).view(batch, seq, self.n_heads, self.d_head)
        q = q.transpose(1, 2)  # [batch, n_heads, seq, d_head]
        q = _apply_rope(q, cos.view(1, 1, seq, -1), sin.view(1, 1, seq, -1))
        # q: [batch, n_heads, seq, d_head]

        k = self.k_proj(kv_in).view(batch, seq, n_layers, self.n_heads, self.d_head)
        k = k + self.depth_emb.view(1, 1, n_layers, self.n_heads, self.d_head)
        k = k.permute(0, 3, 2, 1, 4)  # [batch, n_heads, n_layers, seq, d_head]
        k = _apply_rope(k, cos.view(1, 1, 1, seq, -1), sin.view(1, 1, 1, seq, -1))
        # Flatten (seq, n_layers) so every token's n_layers sit adjacent
        k = k.permute(0, 1, 3, 2, 4).reshape(batch, self.n_heads, seq * n_layers, self.d_head)
        # k: [batch, n_heads, seq * n_layers, d_head]

        if self.mode == "route":
            # Identity values: slice raw residual states per head without rotation
            v = residuals.view(batch, seq, n_layers, self.n_heads, self.d_head)
            v = v.permute(0, 3, 1, 2, 4).reshape(batch, self.n_heads, seq * n_layers, self.d_head)
            # v: [batch, n_heads, seq * n_layers, d_head]
            attn_bias = self._route_additive_bias(seq, n_layers, residuals.device, residuals.dtype)
            # attn_bias: [1, n_heads, seq, seq * n_layers]
        else:
            assert self.v_proj is not None
            v = self.v_proj(kv_in).view(batch, seq, n_layers, self.n_heads, self.d_head)
            v = v.permute(0, 3, 1, 2, 4).reshape(batch, self.n_heads, seq * n_layers, self.d_head)
            # v: [batch, n_heads, seq * n_layers, d_head]
            attn_bias = None

        if not return_weights:
            if attn_bias is not None:
                context = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            else:
                mask = self._causal_2d_mask(seq, n_layers, residuals.device)
                context = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask.view(1, 1, seq, seq * n_layers)
                )
            # context: [batch, n_heads, seq, d_head]
            context = context.transpose(1, 2).reshape(batch, seq, self.d_model)

            if self.mode == "route":
                return context, None

            assert self.out_proj is not None
            out = h_last + self.out_proj(context)  # [batch, seq, d_model]

            return out, None

        # Explicit attention weights for diagnostics (eval only)
        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        # scores: [batch, n_heads, seq, seq * n_layers]

        if attn_bias is not None:
            scores = scores + attn_bias
        else:
            mask = self._causal_2d_mask(seq, n_layers, residuals.device)
            scores = scores.masked_fill(~mask.view(1, 1, seq, seq * n_layers), float("-inf"))

        attn = F.softmax(scores.float(), dim=-1).to(residuals.dtype)
        # attn: [batch, n_heads, seq, seq * n_layers]

        context = torch.matmul(attn, v)  # [batch, n_heads, seq, d_head]
        context = context.transpose(1, 2).reshape(batch, seq, self.d_model)

        if self.mode == "route":
            out = context  # [batch, seq, d_model]
        else:
            assert self.out_proj is not None
            out = h_last + self.out_proj(context)  # [batch, seq, d_model]

        # Marginalize attention mass over past tokens s <= t to get per-layer depth mass
        attn_by_layer = attn.view(batch, self.n_heads, seq, seq, n_layers)
        depth_mass = attn_by_layer.sum(dim=3).mean(dim=1)  # [batch, seq, n_layers]

        return out, depth_mass


class CalibratedReadout(nn.Module):
    """Wraps any readout head with a learnable scalar logit temperature ``tau``."""

    def __init__(self, head: nn.Module, *, init_temp: float = 1.0) -> None:
        super().__init__()
        self.head = head
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        """Positive scalar temperature ``tau = exp(log_temp)``."""
        return self.log_temp.exp()

    def forward(
        self,
        residuals: torch.Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.head(residuals, return_weights=return_weights)


def build_head(
    kind: str,
    d_model: int,
    n_layers: int,
    *,
    n_heads: int = 8,
    d_qk: int | None = None,
    init_temp: float | None = None,
) -> nn.Module:
    """Factory for readout head variants."""
    head: nn.Module

    if kind == "last_layer":
        head = LastLayerHead(d_model, n_layers)
    elif kind == "static_mix":
        head = StaticMixHead(d_model, n_layers)
    elif kind == "pseudo_query":
        head = PseudoQueryHead(d_model, n_layers)
    elif kind == "dynamic_depth_route":
        head = DynamicDepthHead(d_model, n_layers, n_heads=n_heads, d_qk=d_qk, mode="route")
    elif kind == "dynamic_depth_route_rot":
        head = DynamicDepthHead(
            d_model,
            n_layers,
            n_heads=n_heads,
            d_qk=d_qk,
            mode="route",
            use_orthogonal_rotation=True,
        )
    elif kind == "dynamic_depth_gated":
        head = DynamicDepthHead(d_model, n_layers, n_heads=n_heads, d_qk=d_qk, mode="gated")
    elif kind == "seq_depth_route":
        head = SeqDepthHead(d_model, n_layers, n_heads=n_heads, mode="route")
    elif kind in ("seq_depth", "seq_depth_gated"):
        head = SeqDepthHead(d_model, n_layers, n_heads=n_heads, mode="gated")
    else:
        raise ValueError(f"Unknown head kind: {kind!r}")

    if init_temp is not None:
        return CalibratedReadout(head, init_temp=init_temp)

    return head

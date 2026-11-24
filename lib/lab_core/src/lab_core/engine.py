"""Thin wrappers around interp-engine for standardized model loading & capture."""

from __future__ import annotations
from typing import Any, Sequence
from interp_engine import Address, capture, load_model


def load_engine_model(model_name: str, **kwargs: Any) -> Any:
    """Load a model via interp-engine."""
    return load_model(model_name, **kwargs)


def mlp_address(layer: int, hook: str = "mlp_act") -> Address:
    """Return a standardized interp-engine Address for an MLP layer hook.

    Common hooks include ``mlp_act`` (post-activation / neuron basis) and
    ``mlp_post`` (MLP output projected back to residual stream).
    """
    return Address(hook, layer)


def capture_activations(
    model: Any,
    prompts: str | Sequence[str],
    addresses: Sequence[Address | str],
) -> tuple[Any, dict[Any, Any]]:
    """Tokenize prompts and capture activations at the given interp-engine addresses."""
    tokens = model.to_tokens(prompts)
    resolved = [Address.parse(a) if isinstance(a, str) else a for a in addresses]
    cache = capture(model, tokens, resolved)

    return tokens, cache

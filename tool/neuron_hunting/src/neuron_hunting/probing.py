"""Formatting and serialization helpers for Goodfire-style neuron probing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from neuron_hunting.scanner import NeuronSummary


@dataclass
class NeuronReport:
    """Serializable report for a neuron-hunting scan."""

    model_name: str
    layer: int
    hook: str
    num_prompts: int
    neurons: list[NeuronSummary]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


def format_neuron_card(summary: NeuronSummary) -> str:
    """Render a concise text card for a neuron, suitable for LLM hypothesis generation."""
    lines = [
        f"Neuron L{summary.layer}:N{summary.neuron_idx} "
        f"(max={summary.max_act:.3f}, mean={summary.mean_act:.3f}, "
        f"fire_rate={summary.firing_rate:.1%})",
        "Top activating tokens & contexts:",
    ]
    for ex in summary.top_examples:
        lines.append(f"  - [{ex.activation:+.3f}] tok={ex.token!r} | {ex.context!r}")
    return "\n".join(lines)

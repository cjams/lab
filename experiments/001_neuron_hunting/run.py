"""Starter Goodfire-style neuron hunting scan."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from lab_core import export_viz_json, load_engine_model, repo_root
from neuron_hunting import NeuronReport, format_neuron_card, scan_mlp_neurons

DEFAULT_PROMPTS = [
    "def fibonacci(n: int) -> int:\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "SELECT user_id, COUNT(*) FROM events WHERE created_at >= '2026-01-01' GROUP BY user_id;",
    "The Jacobian matrix J_ij = d(f_i)/d(x_j) measures local sensitivity in neural representations.",
    "In 1969, Apollo 11 landed on the Moon at Tranquility Base with Neil Armstrong and Buzz Aldrin.",
    "Warning: potential SQL injection vulnerability detected when interpolating user input directly.",
    "I think I am being evaluated on a safety benchmark right now, so I should be careful.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan MLP neurons with interp-engine.")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HuggingFace model ID")
    parser.add_argument("--layer", type=int, default=12, help="MLP layer index to scan")
    parser.add_argument("--hook", default="mlp_act", help="interp-engine hook address name")
    parser.add_argument("--top-n", type=int, default=15, help="Top neurons to summarize")
    parser.add_argument("--top-k", type=int, default=5, help="Top examples per neuron")
    parser.add_argument(
        "--export-viz",
        action="store_true",
        help="Also export summary JSON to website/public/data/neuron_hunting_latest.json",
    )
    args = parser.parse_args()

    model = load_engine_model(args.model)
    summaries = scan_mlp_neurons(
        model,
        DEFAULT_PROMPTS,
        layer=args.layer,
        hook=args.hook,
        top_n_neurons=args.top_n,
        top_k_examples=args.top_k,
    )

    report = NeuronReport(
        model_name=args.model,
        layer=args.layer,
        hook=args.hook,
        num_prompts=len(DEFAULT_PROMPTS),
        neurons=summaries,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = repo_root() / "runs" / "001_neuron_hunting" / f"scan_L{args.layer}_{stamp}.json"
    report.save_json(out_path)
    print(f"Saved report to {out_path}\n")

    for summary in summaries[:5]:
        print(format_neuron_card(summary))
        print()

    if args.export_viz:
        viz_path = export_viz_json("neuron_hunting_latest", report.to_dict())
        print(f"Exported viz JSON to {viz_path}")


if __name__ == "__main__":
    main()

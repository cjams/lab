"""Smoke-test / CLI demo for libs/logit_lens."""

from __future__ import annotations

import argparse

from interp_engine import load_model

from logit_lens import logit_lens


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a logit_lens smoke test / demo.")
    parser.add_argument("--model", default="gpt2", help="HuggingFace model ID (default: gpt2)")
    parser.add_argument(
        "--prompt",
        default="The Eiffel Tower is located in the city of",
        help="Input prompt",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k tokens to display per layer")
    parser.add_argument(
        "--pos",
        type=int,
        default=-1,
        help="Token position to inspect (default: -1, last token)",
    )
    parser.add_argument(
        "--track",
        nargs="*",
        default=None,
        help="Optional target tokens to track across layers (e.g. --track ' Paris' ' London')",
    )
    parser.add_argument(
        "--include-embed",
        action="store_true",
        help="Include post-embedding baseline (resid_pre.0)",
    )
    parser.add_argument(
        "--no-final-norm",
        action="store_true",
        help="Skip final_norm before lm_head (for comparison)",
    )
    args = parser.parse_args()

    model = load_model(args.model, backend="eager")
    result = logit_lens(
        model,
        args.prompt,
        positions=[args.pos],
        top_k=args.top_k,
        track_tokens=args.track,
        include_embed=args.include_embed,
        apply_final_norm=not args.no_final_norm,
    )

    pos = result.positions[0]
    toks = result.str_tokens[0]
    print(f"Model:  {args.model} ({model.n_layers} layers)")
    print(f"Prompt: {args.prompt!r}")
    print(f"Tokens: {toks}")
    print(f"Inspecting next-token prediction after pos={pos} ({toks[pos]!r}):\n")

    for l_idx, addr in enumerate(result.addresses):
        ent = float(result.entropy[l_idx, 0, 0])
        kl = float(result.kl_to_final[l_idx, 0, 0])
        preds = "  ".join(
            f"{tok!r} ({p:.1%})" for tok, p in result.top_tokens(model, l_idx, batch_idx=0, pos_idx=0)
        )
        tracked_str = ""
        if result.tracked_probs:
            parts = [
                f"{lbl!r}={float(t[l_idx, 0, 0]):.2%}"
                for lbl, t in result.tracked_probs.items()
            ]
            tracked_str = " | track: " + ", ".join(parts)
        print(f"L{addr.layer:02d} ({addr.name:<10}) H={ent:4.2f} KL={kl:5.2f} | {preds}{tracked_str}")


if __name__ == "__main__":
    main()

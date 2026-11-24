# 001 — Neuron Hunting (Goodfire-Style)

Starter experiment for scanning MLP neurons with `interp-engine` and `neuron-hunting`, inspired by Goodfire's *"Neural Networks Are Already Clean"* and *"Neurons as an Interpretable Basis"*.

## Usage

```sh
uv run python experiments/001_neuron_hunting/run.py \
  --model Qwen/Qwen3-0.6B \
  --layer 12 \
  --top-n 20
```

Outputs a structured JSON report to `runs/001_neuron_hunting/` and optionally exports visualization data to `website/public/data/` with `--export-viz`.

# lab.connorjdavis.com

Mechanistic interpretability & AI alignment research lab, paired with an interactive writeup site (`website/`).

## Structure

```
.
├── lib/                    # Shared core libraries (uv workspace)
│   └── lab_core/           # Engine helpers, model loading, activation capture, website export
├── tool/                   # Interpretability tools built on interp-engine & lab_core
│   ├── logit_lens/         # Efficient batched logit lens (top-k, entropy, KL-to-final, tracking)
│   ├── neuron_hunting/     # Goodfire-style neuron scanning, mode probing & causal interventions
│   ├── j_lens/             # Jacobian Lens (J-space decoding & causal testing)
│   ├── nla/                # Natural Language Autoencoders (Activation Verbalizer / Reconstructor)
│   └── saes/               # Sparse Autoencoder loading, feature extraction & steering
├── demos/                  # Quick smoke tests & interactive CLI demos for tools
├── experiments/            # Real, self-contained research experiments
│   └── 001_neuron_hunting/ # Starter Goodfire-style neuron hunting pipeline
├── data/                   # Local datasets & activation caches (gitignored)
├── runs/                   # Experiment outputs, reports & logs (gitignored)
└── website/                # Astro + MDX + React interactive writeups (lab.connorjdavis.com)
```

## Setup

### Research Environment (`uv`)

```sh
# Install core workspace + interp-engine
uv sync

# Or include vLLM backend (recommended on NVIDIA GB10 nodes for high-throughput scans)
uv sync --extra vllm

# Include dev tools (pytest, ruff)
uv sync --extra dev
```

### Run Starter Experiment (Neuron Hunting)

```sh
uv run python experiments/001_neuron_hunting/run.py --model Qwen/Qwen3-0.6B --layer 12
```

### Interactive Website (`website/`)

```sh
cd website
npm install
npm run dev        # http://localhost:4321
npm run check      # type-check
npm run build      # -> dist/
```

See [website/README.md](website/README.md) for authoring interactive writeups and exporting data from experiments into `website/public/data/`.

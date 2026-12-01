"""Text loading and frozen hidden-state caching for Experiment 002."""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from interp_engine import Address, capture

DEFAULT_DOLMINO_GLOB = (
    "~/.cache/huggingface/hub/datasets--allenai--dolma3_dolmino_mix-100B-1125/"
    "snapshots/*/data/*/*.jsonl.zst"
)


@dataclass
class ResidualDataset:
    """Cached last-N residual states and next-token targets for a split.

    For sequence length ``seq`` (number of prediction positions), ``residuals`` holds
    the last ``n_layers`` post-layer residual states at positions ``0 .. seq - 1``,
    and ``targets`` holds the ground-truth next token IDs at positions ``1 .. seq``.
    """

    residuals: torch.Tensor  # [n_seqs, seq, n_layers, d_model] (bfloat16, CPU)
    input_ids: torch.Tensor  # [n_seqs, seq] (int64, CPU)
    targets: torch.Tensor  # [n_seqs, seq] (int64, CPU)
    layer_indices: list[int]

    def slice_last_n(self, n_layers: int) -> torch.Tensor:
        """Return the last ``n_layers`` slice of shape ``[n_seqs, seq, n_layers, d_model]``."""
        if n_layers > self.residuals.shape[2]:
            raise ValueError(
                f"Requested n_layers={n_layers}, but cache only stores {self.residuals.shape[2]}."
            )

        return self.residuals[:, :, -n_layers:, :]


def _iter_zst_jsonl(path: Path) -> Iterator[str]:
    """Stream text documents from a ``.jsonl.zst`` shard via the system ``zstd`` CLI."""
    # Resolve symlinks because `zstd` ignores symlink paths by default (HF cache uses symlinks)
    proc = subprocess.Popen(
        ["zstd", "-dc", str(path.resolve())],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert proc.stdout is not None

    try:
        for line in proc.stdout:
            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = obj.get("text")

            if isinstance(text, str) and len(text) >= 128:
                yield text
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()


def _iter_plain_or_gz(path: Path) -> Iterator[str]:
    """Stream text documents from ``.jsonl``, ``.jsonl.gz``, or ``.txt`` files."""
    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        if ".jsonl" in path.suffixes:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                obj = json.loads(line)
                text = obj.get("text")

                if isinstance(text, str) and len(text) >= 128:
                    yield text
        else:
            buf: list[str] = []

            for line in f:
                if line.strip():
                    buf.append(line)
                elif buf:
                    doc = "".join(buf)

                    if len(doc) >= 128:
                        yield doc

                    buf = []

            if buf:
                yield "".join(buf)


def discover_text_files(data_path: str | None) -> list[Path]:
    """Resolve input data files from an explicit path/glob or the local HF cache."""
    if data_path is not None:
        p = Path(data_path).expanduser()

        if p.is_file():
            return [p]

        if p.is_dir():
            files = sorted(
                list(p.rglob("*.jsonl.zst"))
                + list(p.rglob("*.jsonl.gz"))
                + list(p.rglob("*.jsonl"))
                + list(p.rglob("*.txt"))
            )

            if files:
                return files

        raise FileNotFoundError(f"No readable text/jsonl files found at {data_path!r}.")

    # Default: discover cached dolmino shards across diverse subdirectories
    base = Path(
        "~/.cache/huggingface/hub/datasets--allenai--dolma3_dolmino_mix-100B-1125/snapshots"
    ).expanduser()

    if base.exists():
        # Sample up to 2 shards per ingredient dir to avoid globbing 100k+ files
        ingredient_dirs = sorted(base.glob("*/data/*"))
        by_dir: list[list[Path]] = []

        for d in ingredient_dirs:
            if not d.is_dir():
                continue

            dir_shards: list[Path] = []

            for p in d.iterdir():
                if p.name.endswith(".jsonl.zst"):
                    dir_shards.append(p)

                    if len(dir_shards) >= 2:
                        break

            if dir_shards:
                by_dir.append(sorted(dir_shards))

        if by_dir:
            interleaved: list[Path] = []
            max_len = max(len(v) for v in by_dir)

            for idx in range(max_len):
                for group in by_dir:
                    if idx < len(group):
                        interleaved.append(group[idx])

            return interleaved

    raise FileNotFoundError(
        "Could not find cached dolmino shards. Pass --data-path pointing to a .txt/.jsonl/.jsonl.zst file."
    )


def _iter_documents(files: list[Path], max_docs_per_shard: int = 256) -> Iterator[str]:
    """Round-robin across files so train/val see a diverse mix of topics."""
    for path in files:
        reader = _iter_zst_jsonl(path) if path.suffix == ".zst" else _iter_plain_or_gz(path)

        for count, doc in enumerate(reader, start=1):
            yield doc

            if count >= max_docs_per_shard:
                break


def collect_token_chunks(
    model: Any,
    files: list[Path],
    *,
    n_seqs: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack tokenized documents into fixed-length ``(input_ids, targets)`` chunks.

    Returns:
        ``input_ids`` of shape ``[n_seqs, seq_len]`` and ``targets`` of shape
        ``[n_seqs, seq_len]`` (shifted by 1 token).
    """
    chunk_size = seq_len + 1
    chunks: list[list[int]] = []
    buffer: list[int] = []

    for doc in _iter_documents(files):
        toks = model.to_tokens(doc, prepend_bos=True)[0].tolist()
        buffer.extend(toks)

        while len(buffer) >= chunk_size and len(chunks) < n_seqs:
            chunks.append(buffer[:chunk_size])
            buffer = buffer[chunk_size:]

        if len(chunks) >= n_seqs:
            break

    if len(chunks) < n_seqs:
        raise RuntimeError(
            f"Only collected {len(chunks)} chunks of length {chunk_size}, needed {n_seqs}."
        )

    packed = torch.tensor(chunks, dtype=torch.long)  # [n_seqs, seq_len + 1]
    input_ids = packed[:, :-1].contiguous()  # [n_seqs, seq_len]
    targets = packed[:, 1:].contiguous()  # [n_seqs, seq_len]

    return input_ids, targets


def extract_or_load_cache(
    model: Any,
    model_name: str,
    files: list[Path],
    *,
    cache_dir: Path,
    n_train: int,
    n_val: int,
    seq_len: int,
    n_layers_max: int,
    extract_batch_size: int = 8,
) -> tuple[ResidualDataset, ResidualDataset]:
    """Extract (or load cached) last-N residual states for train and val splits."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Fingerprint cache key by model, dataset shards, sizes, and layer count
    sig_str = f"{model_name}|{files[0].name}|{len(files)}|{n_train}|{n_val}|{seq_len}|{n_layers_max}"
    sig = hashlib.sha1(sig_str.encode("utf-8")).hexdigest()[:10]
    safe_model = model_name.replace("/", "__")
    cache_file = cache_dir / f"{safe_model}_L{n_layers_max}_T{seq_len}_N{n_train}+{n_val}_{sig}.pt"

    if cache_file.exists():
        print(f"Loading cached residuals from {cache_file}")
        blob = torch.load(cache_file, map_location="cpu", weights_only=False)

        train_ds = ResidualDataset(
            residuals=blob["train_residuals"],
            input_ids=blob["train_input_ids"],
            targets=blob["train_targets"],
            layer_indices=blob["layer_indices"],
        )
        val_ds = ResidualDataset(
            residuals=blob["val_residuals"],
            input_ids=blob["val_input_ids"],
            targets=blob["val_targets"],
            layer_indices=blob["layer_indices"],
        )

        return train_ds, val_ds

    total_seqs = n_train + n_val
    print(f"Tokenizing {total_seqs} chunks of length {seq_len} from {len(files)} shard(s)...")
    input_ids, targets = collect_token_chunks(
        model,
        files,
        n_seqs=total_seqs,
        seq_len=seq_len,
    )

    first_layer = model.n_layers - n_layers_max
    layer_indices = list(range(first_layer, model.n_layers))
    addrs = [Address("resid_post", layer_idx) for layer_idx in layer_indices]

    print(
        f"Extracting resid_post for layers {layer_indices[0]}..{layer_indices[-1]} "
        f"({total_seqs} seqs, batch={extract_batch_size})..."
    )

    all_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, total_seqs, extract_batch_size):
            end = min(start + extract_batch_size, total_seqs)
            batch_ids = input_ids[start:end].to(model.device)  # [batch, seq]
            act_cache = capture(model, batch_ids, addrs)

            # Stack along depth axis: [batch, seq, n_layers, d_model]
            stacked = torch.stack(
                [act_cache[addr] for addr in addrs],
                dim=2,
            ).to(device="cpu", dtype=torch.bfloat16)

            all_chunks.append(stacked)

            if (end % (extract_batch_size * 16) == 0) or end == total_seqs:
                print(f"  extracted {end}/{total_seqs} sequences")

    all_residuals = torch.cat(all_chunks, dim=0)  # [total_seqs, seq, n_layers, d_model]

    # Deterministic split: first n_val for validation, remainder for train
    val_ds = ResidualDataset(
        residuals=all_residuals[:n_val].contiguous(),
        input_ids=input_ids[:n_val].contiguous(),
        targets=targets[:n_val].contiguous(),
        layer_indices=layer_indices,
    )
    train_ds = ResidualDataset(
        residuals=all_residuals[n_val:].contiguous(),
        input_ids=input_ids[n_val:].contiguous(),
        targets=targets[n_val:].contiguous(),
        layer_indices=layer_indices,
    )

    torch.save(
        {
            "train_residuals": train_ds.residuals,
            "train_input_ids": train_ds.input_ids,
            "train_targets": train_ds.targets,
            "val_residuals": val_ds.residuals,
            "val_input_ids": val_ds.input_ids,
            "val_targets": val_ds.targets,
            "layer_indices": layer_indices,
        },
        cache_file,
    )
    print(f"Saved residual cache to {cache_file}")

    return train_ds, val_ds

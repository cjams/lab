"""Fast GPT-2 token packing & binary caching for Phase B from-scratch pretraining."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch


def _load_phase_a_data_module():
    """Load the parent Experiment 002 data module without name shadowing."""
    parent_data = Path(__file__).resolve().parent.parent / "data.py"
    spec = importlib.util.spec_from_file_location("exp002_phase_a_data", parent_data)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    return mod


def prepare_or_load_tokens(
    *,
    cache_dir: Path,
    n_train_tokens: int,
    n_val_tokens: int,
    data_path: str | None = None,
    tokenizer_name: str = "gpt2",
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize Dolmino shards into cached uint16 train/val token arrays.

    If pre-tokenized ``train_{n_train_tokens}.bin`` and ``val_{n_val_tokens}.bin``
    files already exist in ``cache_dir``, loads them directly via ``np.memmap``
    without needing ``transformers`` or the raw shards (ideal for remote worker nodes).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    direct_train = cache_dir / f"train_{n_train_tokens}.bin"
    direct_val = cache_dir / f"val_{n_val_tokens}.bin"

    if direct_train.exists() and direct_val.exists():
        print(f"Loading cached token arrays from {cache_dir}")
        train_arr = np.memmap(direct_train, dtype=np.uint16, mode="r")
        val_arr = np.memmap(direct_val, dtype=np.uint16, mode="r")

        return train_arr, val_arr

    from transformers import AutoTokenizer

    phase_a_data = _load_phase_a_data_module()
    files = phase_a_data.discover_text_files(data_path)

    sig_str = f"{tokenizer_name}|{files[0].name}|{len(files)}|{n_train_tokens}|{n_val_tokens}"
    _ = hashlib.sha1(sig_str.encode("utf-8")).hexdigest()[:10]

    print(
        f"Tokenizing {(n_train_tokens + n_val_tokens) / 1e6:.1f}M tokens with {tokenizer_name} "
        f"from {len(files)} shard(s)..."
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    eot_id = int(tokenizer.eos_token_id)

    total_needed = n_train_tokens + n_val_tokens
    buf = np.empty(total_needed, dtype=np.uint16)
    pos = 0
    batch_docs: list[str] = []

    for doc in phase_a_data._iter_documents(files, max_docs_per_shard=2000):
        batch_docs.append(doc)

        if len(batch_docs) < 64:
            continue

        encoded = tokenizer(batch_docs, add_special_tokens=False)["input_ids"]
        batch_docs.clear()

        for ids in encoded:
            ids.append(eot_id)
            n_take = min(len(ids), total_needed - pos)
            buf[pos : pos + n_take] = ids[:n_take]
            pos += n_take

            if pos >= total_needed:
                break

        if pos % 5_000_000 < 100_000:
            print(f"  tokenized {pos / 1e6:.1f}M / {total_needed / 1e6:.1f}M tokens")

        if pos >= total_needed:
            break

    if pos < total_needed:
        raise RuntimeError(f"Only tokenized {pos:,} tokens, needed {total_needed:,}.")

    # First n_val_tokens -> validation, remainder -> train
    buf[:n_val_tokens].tofile(direct_val)
    buf[n_val_tokens:].tofile(direct_train)
    print(f"Saved token cache to {direct_train} and {direct_val}")

    train_arr = np.memmap(direct_train, dtype=np.uint16, mode="r")
    val_arr = np.memmap(direct_val, dtype=np.uint16, mode="r")

    return train_arr, val_arr


def sample_batch(
    tokens: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    step_idx: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sample a ``(input_ids, targets)`` batch for a given step.

    Deterministic per ``(seed, step_idx)`` so every architecture sees the exact same
    batches in the exact same order across nodes.
    """
    max_start = len(tokens) - seq_len - 1
    rng = np.random.default_rng(seed + step_idx * 1009)
    starts = rng.integers(0, max_start, size=batch_size)

    x_np = np.stack([tokens[s : s + seq_len] for s in starts]).astype(np.int64)
    y_np = np.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)

    x = torch.from_numpy(x_np).to(device, non_blocking=True)  # [batch, seq]
    y = torch.from_numpy(y_np).to(device, non_blocking=True)  # [batch, seq]

    return x, y


def get_val_chunks(
    val_tokens: np.ndarray,
    *,
    n_seqs: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice contiguous non-overlapping validation sequences ``[n_seqs, seq_len]``."""
    stride = seq_len + 1
    max_seqs = len(val_tokens) // stride
    n_use = min(n_seqs, max_seqs)

    trimmed = val_tokens[: n_use * stride].reshape(n_use, stride).astype(np.int64)
    x = torch.from_numpy(trimmed[:, :-1].copy())  # [n_seqs, seq]
    y = torch.from_numpy(trimmed[:, 1:].copy())  # [n_seqs, seq]

    return x, y

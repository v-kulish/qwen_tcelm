"""Vocabulary statistics for the stream a model was trained on (swe integration §1.4).

TCELM's analyses read data/unigram_counts.npz (the SmolLM2-tokenized TCELM stream). A swe_llm stream ships its own
counts next to its shards (<train_dir>/unigram_counts.npz, key `all` plus one key per source), so an analysis of a swe
model must take those: the token ids, the vocabulary size and the frequencies all belong to the stream's tokenizer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

TCELM_COUNTS = "data/unigram_counts.npz"


def counts_path(train_dir: str | Path | None = None, tokenizer: str = "") -> Path:
    """The stream's own counts if it has them (every swe_llm stream), else TCELM's data/unigram_counts.npz. A swe run
    (tokenizer set) without its own counts is an error, never a silent fall back to SmolLM2 frequencies."""
    if train_dir and (Path(train_dir) / "unigram_counts.npz").exists():
        return Path(train_dir) / "unigram_counts.npz"
    if tokenizer:
        raise FileNotFoundError(f"swe run (tokenizer {tokenizer}) but no unigram_counts.npz in {train_dir}")
    return Path(TCELM_COUNTS)


def unigram_counts(train_dir: str | Path | None = None, tokenizer: str = "", key: str = "all") -> np.ndarray:
    return np.load(counts_path(train_dir, tokenizer))[key]


def counts_for_config(cfg) -> Path:
    """counts_path for a resolved run config (tcelm.config.Config)."""
    return counts_path(cfg.data.train_dir, cfg.data.tokenizer)

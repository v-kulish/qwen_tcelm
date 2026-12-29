"""Deterministic packed-sequence loader (TASK 3.4, 7.2).

Global sequence i  = stream tokens [i*T, (i+1)*T + 1)  (T inputs + 1 extra token for the last target)
Step s consumes logical sequences [s*G, (s+1)*G) (G = global_batch_seqs), optionally remapped around
`skip_ranges` (instability handling). Rank r of W gets the contiguous slice [r*G/W, (r+1)*G/W) of the
step's sequences, split into micro-batches of m sequences. Hence the set of tokens seen at a step
depends only on (s, G, skip_ranges), never on world size or micro-batch size.

cu_seqlens for a sequence come from doc_index (document start offsets in the stream): every document
start strictly inside the sequence opens a new segment. A document cut at a sequence boundary
continues in the next sequence as a new segment (positions restart at 0).
"""
from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tcelm.utils import stream_dtype


class TokenStream:
    """Concatenation of uint16 (or uint32, see utils.stream_dtype) shard files, memory-mapped (no in-RAM copy)."""

    def __init__(self, data_dir: str | Path, bin_glob: str = "shard_*.bin", metadata: bool = False):
        self.dir = Path(data_dir)
        files = sorted(self.dir.glob(bin_glob))
        if not files:
            raise FileNotFoundError(f"no shards in {self.dir}")
        self.dtype = stream_dtype(self.dir)
        self.mms = [np.memmap(f, dtype=self.dtype, mode="r") for f in files]
        sizes = np.array([len(m) for m in self.mms], dtype=np.int64)
        self.bounds = np.concatenate([[0], np.cumsum(sizes)])
        self.n_tokens = int(self.bounds[-1])
        di = self.dir / "doc_index.npy"
        self.doc_starts = np.load(di, mmap_mode="r") if di.exists() else np.zeros(1, np.int64)
        self.files = [f.name for f in files]
        gap_files = [self.dir / f"gap_{f.name}" for f in files]
        self.gap_mms = (
            [np.memmap(gf, dtype=np.int8, mode="r") for gf in gap_files]
            if all(gf.exists() for gf in gap_files)
            else None
        )
        if self.gap_mms is not None:
            for m, gm in zip(self.mms, self.gap_mms):
                if len(m) != len(gm):
                    raise ValueError(f"gap shard length mismatch: {len(gm)} != {len(m)}")
        self.meta = None  # swellm R4: per-document (genre, era) ids, 0 = none
        if metadata:
            m = np.load(self.dir / "doc_meta.npz")
            self.meta = np.stack([m["genre"], m["era"]], 1).astype(np.int64)

    def read(self, start: int, length: int) -> np.ndarray:
        end = start + length
        if start < 0 or end > self.n_tokens:
            raise IndexError(f"read [{start}, {end}) outside stream of {self.n_tokens}")
        out = np.empty(length, dtype=self.dtype)
        s = int(np.searchsorted(self.bounds, start, side="right")) - 1
        pos, o = start, 0
        while pos < end:
            lo = pos - self.bounds[s]
            k = min(end - pos, self.bounds[s + 1] - pos)
            out[o:o + k] = self.mms[s][lo:lo + k]
            pos += k
            o += k
            s += 1
        return out

    def read_gaps(self, start: int, length: int) -> np.ndarray | None:
        if self.gap_mms is None:
            return None
        end = start + length
        if start < 0 or end > self.n_tokens:
            raise IndexError(f"read_gaps [{start}, {end}) outside stream of {self.n_tokens}")
        out = np.empty(length, dtype=np.int8)
        s = int(np.searchsorted(self.bounds, start, side="right")) - 1
        pos, o = start, 0
        while pos < end:
            lo = pos - self.bounds[s]
            k = min(end - pos, self.bounds[s + 1] - pos)
            out[o:o + k] = self.gap_mms[s][lo:lo + k]
            pos += k
            o += k
            s += 1
        return out

    def doc_boundaries_in(self, start: int, end: int) -> np.ndarray:
        """Document starts d with start < d < end."""
        ds = self.doc_starts
        a = int(np.searchsorted(ds, start, side="right"))
        b = int(np.searchsorted(ds, end, side="left"))
        return np.asarray(ds[a:b], dtype=np.int64)

    def meta_ids(self, start: int, cu: np.ndarray) -> np.ndarray:
        """swellm R4: (genre, era) of every position of a sequence starting at `start` with segments `cu` [cu[-1], 2].
        Segment k is document j0 + k, where j0 holds `start`."""
        j0 = int(np.searchsorted(self.doc_starts, start, side="right")) - 1
        return np.repeat(self.meta[j0 + np.arange(len(cu) - 1)], np.diff(cu), axis=0)


class ValStream(TokenStream):
    """A single validation .bin + .idx.npz (doc_starts includes the final end)."""

    def __init__(self, val_dir: str | Path, name: str, metadata: bool = False):
        self.dir = Path(val_dir)
        self.dtype = stream_dtype(self.dir)
        mm = np.memmap(self.dir / f"{name}.bin", dtype=self.dtype, mode="r")
        self.mms = [mm]
        self.bounds = np.array([0, len(mm)], dtype=np.int64)
        self.n_tokens = len(mm)
        idx = np.load(self.dir / f"{name}.idx.npz")
        self.doc_starts = idx["doc_starts"][:-1]
        self.doc_nbytes = idx["doc_nbytes"]
        self.files = [f"{name}.bin"]
        gf = self.dir / f"{name}.gaps.bin"
        self.gap_mms = [np.memmap(gf, dtype=np.int8, mode="r")] if gf.exists() else None
        if self.gap_mms is not None and len(self.gap_mms[0]) != len(mm):
            raise ValueError(f"val gap length mismatch for {name}: {len(self.gap_mms[0])} != {len(mm)}")
        # swellm R4: true per-document labels, if the set carries them
        self.meta = np.stack([idx["genre"], idx["era"]], 1).astype(np.int64) if metadata and "genre" in idx else None


@dataclass
class MicroBatch:
    input_ids: torch.Tensor       # [m*T] int64
    labels: torch.Tensor          # [m*T] int64
    cu_seqlens: torch.Tensor      # [S+1] int32
    max_seqlen: int
    seq_ids: list                 # global (physical) sequence indices
    n_tokens: int
    meta_ids: torch.Tensor | None = None     # swellm R4: [m*T, 2] int64 (genre, era), None without metadata
    input_gaps: torch.Tensor | None = None   # Track 3C NL2b: [m*T] int64 (-1 for arity-0, 0..W for arity-1)
    target_gaps: torch.Tensor | None = None  # Track 3C NL2b: [m*T] int64 (-1 for arity-0, 0..W for arity-1)

    def to(self, device, non_blocking=True):
        return MicroBatch(self.input_ids.to(device, non_blocking=non_blocking),
                          self.labels.to(device, non_blocking=non_blocking),
                          self.cu_seqlens.to(device, non_blocking=non_blocking), self.max_seqlen, self.seq_ids,
                          self.n_tokens,
                          None if self.meta_ids is None else self.meta_ids.to(device, non_blocking=non_blocking),
                          None if self.input_gaps is None else self.input_gaps.to(device, non_blocking=non_blocking),
                          None if self.target_gaps is None else self.target_gaps.to(device, non_blocking=non_blocking))


class SequenceSource:
    def __init__(self, stream: TokenStream, seq_len: int):
        self.stream, self.T = stream, seq_len

    @property
    def n_sequences(self) -> int:
        return (self.stream.n_tokens - 1) // self.T

    def sequence(self, i: int, length: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        T = self.T if length is None else length
        start = i * self.T
        toks = self.stream.read(start, T + 1)
        b = self.stream.doc_boundaries_in(start, start + T) - start
        cu = np.concatenate([[0], b, [T]]).astype(np.int32)
        return toks, cu

    def collate(self, seq_ids: list[int], lengths: list[int] | None = None) -> MicroBatch:
        toks, gaps, cus, metas, off = [], [], [], [], 0
        has_meta = getattr(self.stream, "meta", None) is not None
        has_gaps = getattr(self.stream, "gap_mms", None) is not None
        for j, i in enumerate(seq_ids):
            L = self.T if lengths is None else lengths[j]
            t, cu = self.sequence(i, L)
            toks.append(t)
            if has_gaps:
                gaps.append(self.stream.read_gaps(i * self.T, L + 1))
            if has_meta:
                metas.append(self.stream.meta_ids(i * self.T, cu))
            last = j == len(seq_ids) - 1
            cus.append(cu + off if last else cu[:-1] + off)  # sequence end == next sequence's start
            off += len(t) - 1
        ids = np.concatenate([t[:-1] for t in toks]).astype(np.int64)
        lab = np.concatenate([t[1:] for t in toks]).astype(np.int64)
        cu = np.concatenate(cus).astype(np.int32)
        max_len = int(np.diff(cu).max())
        ig = torch.from_numpy(np.concatenate([g[:-1] for g in gaps]).astype(np.int64)) if has_gaps else None
        tg = torch.from_numpy(np.concatenate([g[1:] for g in gaps]).astype(np.int64)) if has_gaps else None
        return MicroBatch(torch.from_numpy(ids), torch.from_numpy(lab), torch.from_numpy(cu), max_len,
                          list(seq_ids), len(ids), torch.from_numpy(np.concatenate(metas)) if has_meta else None,
                          ig, tg)


class BatchPlan:
    def __init__(self, global_batch_seqs: int, skip_ranges: list | None = None):
        self.G = global_batch_seqs
        self.skips = sorted((int(a), int(b)) for a, b in (skip_ranges or []))

    def physical(self, logical: int) -> int:
        p = logical
        for a, b in self.skips:
            if p >= a:
                p += b - a
            else:
                break
        return p

    def step_sequences(self, step: int) -> list[int]:
        """Physical sequence indices for optimizer step `step` (0-based: the step-th update)."""
        return [self.physical(step * self.G + j) for j in range(self.G)]

    def rank_micro_batches(self, step: int, rank: int, world: int, micro: int) -> list[list[int]]:
        if self.G % (world * micro):
            raise ValueError(f"global batch {self.G} not divisible by world {world} x micro {micro}")
        seqs = self.step_sequences(step)
        per = self.G // world
        mine = seqs[rank * per:(rank + 1) * per]
        return [mine[i:i + micro] for i in range(0, per, micro)]


class TrainLoader:
    """Yields (step, [MicroBatch, ...]) for this rank, starting at `start_step`, with a prefetch thread."""

    def __init__(self, source: SequenceSource, plan: BatchPlan, rank: int, world: int, micro: int,
                 start_step: int, end_step: int, prefetch: int = 2):
        self.source, self.plan = source, plan
        self.rank, self.world, self.micro = rank, world, micro
        self.step, self.end = start_step, end_step
        last_needed = plan.physical((end_step) * plan.G - 1)
        if last_needed >= source.n_sequences:
            raise ValueError(f"stream has {source.n_sequences} sequences; run needs up to {last_needed}")
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self._stop = False
        self.th = threading.Thread(target=self._work, daemon=True)
        self.th.start()

    def batch_for(self, step: int) -> list[MicroBatch]:
        mbs = self.plan.rank_micro_batches(step, self.rank, self.world, self.micro)
        out = []
        for ids in mbs:
            mb = self.source.collate(ids)
            mb.input_ids = mb.input_ids.pin_memory() if torch.cuda.is_available() else mb.input_ids
            mb.labels = mb.labels.pin_memory() if torch.cuda.is_available() else mb.labels
            out.append(mb)
        return out

    def _work(self):
        s = self.step
        while not self._stop and s < self.end:
            self.q.put((s, self.batch_for(s)))
            s += 1
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            yield item

    def close(self):
        self._stop = True


def val_micro_batches(stream: ValStream, seq_len: int, micro: int, max_tokens: int = 0):
    """Packs a validation stream into T-token sequences (+ a shorter tail); yields MicroBatches.
    Every token except the first of the stream is a prediction target exactly once."""
    src = SequenceSource(stream, seq_len)
    n = stream.n_tokens - 1 if not max_tokens else min(stream.n_tokens - 1, max_tokens)
    n_full = n // seq_len
    lengths = [seq_len] * n_full + ([n - n_full * seq_len] if n % seq_len else [])
    for i in range(0, len(lengths), micro):
        ids = list(range(i, min(i + micro, len(lengths))))
        yield src.collate(ids, [lengths[j] for j in ids])


def manifest_hash(manifest_path: str | Path) -> str | None:
    p = Path(manifest_path)
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("train", {}).get("stream_sha256")

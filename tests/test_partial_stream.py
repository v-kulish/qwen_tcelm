"""A partial training stream (the first shards plus the full document index), as Stage 2 would upload for A-cap and
B-cap's screen regions (D-084): every batch inside the region is identical to the full stream's, and a run that
needs more than the region fails at start (the loader's length check), not in the middle."""
import json
from pathlib import Path

import numpy as np
import pytest

from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream, TrainLoader
from tcelm.train.trainer import batch_sha256

ROOT = Path(__file__).resolve().parents[1]


def _partial(full: Path, dst: Path, n_shards: int) -> Path:
    dst.mkdir()
    for f in sorted(full.glob("shard_*.bin"))[:n_shards]:
        (dst / f.name).symlink_to(f.resolve())
    for f in ("doc_index.npy", "stream_meta.json", "doc_meta.npz"):
        if (full / f).exists():
            (dst / f).symlink_to((full / f).resolve())
    return dst


def test_partial_stream_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    full = tmp_path / "full"
    full.mkdir()
    sizes = [3000, 2500, 4000, 3500]
    for k, n in enumerate(sizes):
        rng.integers(1, 60000, n).astype(np.uint16).tofile(full / f"shard_{k:05d}.bin")
    starts = np.concatenate([[0], np.sort(rng.choice(np.arange(1, sum(sizes)), 150, replace=False))]).astype(np.int64)
    np.save(full / "doc_index.npy", starts)
    part = _partial(full, tmp_path / "part", 2)
    T, G = 64, 4
    sf, sp = SequenceSource(TokenStream(full), T), SequenceSource(TokenStream(part), T)
    assert sp.n_sequences == (sizes[0] + sizes[1] - 1) // T
    for i in range(sp.n_sequences):
        (tf, cf), (tp, cp) = sf.sequence(i), sp.sequence(i)
        assert np.array_equal(tf, tp) and np.array_equal(cf, cp)
    plan = BatchPlan(G)
    last = sp.n_sequences // G  # steps fully inside the region
    for st in range(last):
        assert batch_sha256(sf, plan, st) == batch_sha256(sp, plan, st)
    TrainLoader(sp, plan, 0, 1, 2, 0, last)._stop = True
    with pytest.raises(ValueError):
        TrainLoader(sp, plan, 0, 1, 2, 0, last + 1)


@pytest.mark.parametrize("stream,n_shards,steps", [("Acap_128k", 27, (0, 2035, 2543)), ("Bcap_128k", 30, (0, 2252, 2815))])
def test_partial_stream_real_screen_region(tmp_path, stream, n_shards, steps):
    full = ROOT / f"data/swe/data/tokenized/{stream}/10B/train"
    if not full.exists():
        pytest.skip(f"{stream} not on this machine")
    part = _partial(full, tmp_path / "part", n_shards)
    T, G = 4096, 256
    sf, sp = SequenceSource(TokenStream(full), T), SequenceSource(TokenStream(part), T)
    plan = BatchPlan(G)
    for st in steps:  # the trunk's first step, its milestone, and the decay branch's last step
        assert batch_sha256(sf, plan, st) == batch_sha256(sp, plan, st)
    s25 = steps[-1] + 1
    sched = json.loads((full.parent / "manifest.json").read_text())["train"]["schedule"]
    assert sched["screen_25"]["step"] == s25
    loader = TrainLoader(sp, plan, 0, 1, 8, steps[1], s25)  # the decay branch's whole range fits
    loader._stop = True
    with pytest.raises(ValueError):  # the 10B schedule does not: it fails at start
        TrainLoader(sp, plan, 0, 1, 8, 0, sched["total_steps"])

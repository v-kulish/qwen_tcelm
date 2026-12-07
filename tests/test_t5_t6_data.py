"""T5: data loader determinism (two instances; world size 1 vs 4 simulated; micro-batch splits).
T6: data mix within +-1 pp of target in every 100M-token window (requires prepared data)."""
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import record
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream

ROOT = Path(__file__).resolve().parents[1]


def make_synthetic_stream(d: Path, n_tokens=3_000_000, shard=700_001, seed=0, dtype="uint16"):
    """Random docs with EOS, split into shards of a size that is NOT a multiple of T (exercises
    cross-shard reads). dtype uint32 (swellm, vocab > 65,536) is declared in <dir>/stream_meta.json."""
    rng = np.random.default_rng(seed)
    lens = rng.integers(20, 9000, size=n_tokens // 100)
    starts = np.concatenate([[0], np.cumsum(lens)])
    starts = starts[starts < n_tokens]
    toks = rng.integers(1, 49152 if dtype == "uint16" else 128000, size=n_tokens).astype(dtype)
    toks[starts[1:] - 1] = 0
    d.mkdir(parents=True, exist_ok=True)
    if dtype != "uint16":
        (d / "stream_meta.json").write_text(json.dumps({"dtype": dtype}))
    for i, s in enumerate(range(0, n_tokens, shard)):
        toks[s:s + shard].tofile(d / f"shard_{i:05d}.bin")
    np.save(d / "doc_index.npy", starts.astype(np.int64))
    return toks, starts


def _flatten(mbs):
    ids = np.concatenate([mb.input_ids.numpy() for mb in mbs])
    lab = np.concatenate([mb.labels.numpy() for mb in mbs])
    # convert per-micro-batch cu_seqlens into global segment lengths
    seg = np.concatenate([np.diff(mb.cu_seqlens.numpy()) for mb in mbs])
    return ids, lab, seg


@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
def test_t5_loader_determinism(tmp_path, dtype):
    T, G = 4096, 32
    toks, starts = make_synthetic_stream(tmp_path / "train", dtype=dtype)
    src_a = SequenceSource(TokenStream(tmp_path / "train"), T)
    src_b = SequenceSource(TokenStream(tmp_path / "train"), T)
    plan = BatchPlan(G)
    results = {}
    for step in [0, 3, 7]:
        ref = _flatten([src_a.collate(m) for m in plan.rank_micro_batches(step, 0, 1, 4)])
        other = _flatten([src_b.collate(m) for m in plan.rank_micro_batches(step, 0, 1, 4)])
        assert all(np.array_equal(x, y) for x, y in zip(ref, other)), "two loader instances differ"
        for world, micro in [(4, 1), (4, 2), (2, 8), (1, 32), (8, 4)]:
            mbs = [src_b.collate(m) for r in range(world) for m in plan.rank_micro_batches(step, r, world, micro)]
            got = _flatten(mbs)
            assert all(np.array_equal(x, y) for x, y in zip(ref, got)), f"world={world} micro={micro} differs"
        # ground truth from the raw stream
        s0 = step * G * T
        assert np.array_equal(ref[0], toks[s0:s0 + G * T].astype(np.int64))
        assert np.array_equal(ref[1], toks[s0 + 1:s0 + G * T + 1].astype(np.int64))
        # segments: every document start inside a sequence opens a segment
        n_seg_expected = G + sum(int(((starts > s0 + i * T) & (starts < s0 + (i + 1) * T)).sum()) for i in range(G))
        assert len(ref[2]) == n_seg_expected
        results[step] = len(ref[2])
    # skip ranges remap logical -> physical sequences
    plan_skip = BatchPlan(G, skip_ranges=[[40, 50]])
    assert plan_skip.step_sequences(1) == list(range(32, 40)) + list(range(50, 74))
    record("T5", dtype=dtype, steps=list(results), segments=list(results.values()),
           configs="(4,1),(4,2),(2,8),(1,32),(8,4)", status="pass")


@pytest.mark.data
def test_t6_data_mix():
    man_p = ROOT / "data" / "manifest.json"
    if not man_p.exists():
        pytest.skip("data not prepared")
    man = json.loads(man_p.read_text())
    meta = np.load(ROOT / "data" / "train" / "doc_meta.npz")
    starts = np.load(ROOT / "data" / "train" / "doc_index.npy")
    n = man["train"]["n_tokens"]
    lens = np.diff(np.concatenate([starts, [n]]))
    src = meta["source"]
    names = list(meta["source_names"])
    target = man["mix"]
    W = 100_000_000
    # tokens of each source per window (docs split across windows are apportioned exactly)
    cum = {k: np.concatenate([[0], np.cumsum(np.where(src == i, lens, 0))]) for i, k in enumerate(names)}
    ends = np.concatenate([starts, [n]])
    worst = 0.0
    shares = []
    for w0 in range(0, n - W + 1, W):
        row = {}
        for k in names:
            c = cum[k]

            def tok_before(pos):
                j = int(np.searchsorted(ends, pos, side="right")) - 1  # doc containing pos
                j = min(j, len(starts) - 1)
                inside = pos - starts[j] if src[j] == names.index(k) else 0
                return c[j] + inside
            row[k] = (tok_before(w0 + W) - tok_before(w0)) / W
        shares.append(row)
        worst = max(worst, max(abs(row[k] - target[k]) for k in names))
    record("T6", n_windows=len(shares), worst_abs_dev_pp=100 * worst,
           min_fwe=min(r["fineweb_edu"] for r in shares), max_fwe=max(r["fineweb_edu"] for r in shares))
    assert worst <= 0.01, f"worst window deviation {100 * worst:.3f} pp"

"""External code audit, fixes behind flags that are off for every existing config (D-085; the planner's answers
2026-12-08 eve §5). Item 5 (minimal pairs) is in test_minimal_pairs.py, item 6 (R1 toolkit) in test_r1_toolkit.py."""
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- item 1: MFU accounting
def test_peak_flops_longest_prefix():
    from tcelm.hooks.flops import peak_flops

    assert peak_flops("NVIDIA H100 PCIe") == 756e12  # used to match "NVIDIA H100" (the SXM value)
    assert peak_flops("NVIDIA H100 80GB HBM3") == 989e12
    assert peak_flops("NVIDIA GB10") == 82e12  # the two devices every run so far used: unchanged
    assert math.isnan(peak_flops("Some Other GPU"))


def test_stream_mean_ctx_matches_hand_calculation_from_doc_index(tmp_path):
    from tcelm.data.loader import SequenceSource, TokenStream
    from tcelm.hooks.flops import stream_mean_ctx

    rng = np.random.default_rng(0)
    n, T = 5000, 64
    starts = np.sort(rng.choice(np.arange(1, n), 120, replace=False))
    starts = np.concatenate([[0], starts]).astype(np.int64)
    rng.integers(1, 1000, n).astype(np.uint16).tofile(tmp_path / "shard_00000.bin")
    np.save(tmp_path / "doc_index.npy", starts)
    src = SequenceSource(TokenStream(tmp_path), T)
    seqs = list(range(src.n_sequences))
    # by hand: each input position t of sequence i sees the keys from max(its document start, the sequence start)
    visits = 0
    for i in seqs:
        for t in range(i * T, i * T + T):
            d0 = starts[np.searchsorted(starts, t, side="right") - 1]
            visits += t - max(d0, i * T) + 1
    assert abs(stream_mean_ctx(src, seqs) - visits / (len(seqs) * T)) < 1e-9


# ---------------------------------------------------------------- item 2: auxiliary heads in clipping
def _params(scale_aux: float):
    torch.manual_seed(0)
    bb = [nn.Parameter(torch.randn(10)) for _ in range(2)]
    ax = [nn.Parameter(torch.randn(5))]
    for p in bb:
        p.grad = torch.ones_like(p) * 0.1
    ax[0].grad = torch.ones_like(ax[0]) * scale_aux
    return bb, ax


def test_clip_aux_flag():
    from tcelm.train.trainer import clip_gradients

    bb, ax = _params(100.0)
    gn, gna = clip_gradients(bb, ax, 1.0, clip_aux=False)
    assert abs(float(gn) - math.sqrt(20 * 0.01)) < 1e-6  # the existing field: the backbone norm, as before
    assert abs(float(gna) - math.sqrt(5) * 100.0) < 1e-3  # the new field
    assert torch.all(ax[0].grad == 100.0)  # off: the auxiliary gradient is not clipped (the audit's finding)
    bb, ax = _params(100.0)
    gn, gna = clip_gradients(bb, ax, 1.0, clip_aux=True)
    total = math.sqrt(20 * 0.01 + 5 * 100.0 ** 2)
    assert abs(float(gn) - total) < 1e-3
    s = 1.0 / (total + 1e-6)  # scaled together, by one factor
    assert torch.allclose(ax[0].grad, torch.full_like(ax[0].grad, 100.0 * s), rtol=1e-5)
    assert torch.allclose(bb[0].grad, torch.full_like(bb[0].grad, 0.1 * s), rtol=1e-5)
    assert clip_gradients(bb, [], 1.0)[1] is None  # no auxiliary heads: no new field


# ---------------------------------------------------------------- item 3: the residual-target scan in float32
def test_fp32_scan_under_autocast():
    from tcelm.e2.residual_target import doc_running_mean

    torch.manual_seed(0)
    y = torch.randn(1000, 32)
    cu = torch.tensor([0, 300, 310, 1000], dtype=torch.int32)
    ref = doc_running_mean(y.double(), cu, 0.95).double()  # float64 reference (no autocast)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        on = doc_running_mean(y, cu, 0.95, fp32_scan=True)
        off = doc_running_mean(y, cu, 0.95, fp32_scan=False)
        before = doc_running_mean(y, cu, 0.95)  # the call as it was
    rel = lambda a: float((a.double() - ref).norm() / ref.norm())  # noqa: E731
    assert rel(on) <= 1e-6
    assert torch.equal(off, before)  # flag off: bit-identical to before
    assert rel(off) > 1e-4  # the audit's finding: BF16 bmm under an outer autocast


# ---------------------------------------------------------------- item 4: H6's masked rows and weight decay
class _SlowDN(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj_a = nn.Linear(16, 8, bias=False)
        m = torch.zeros(8, dtype=torch.bool)
        m[[6, 7]] = True
        self.register_buffer("slow_mask", m, persistent=False)
        self.slow = (-math.log(2) / 256, 0.1)


def test_masked_rows_skip_weight_decay():
    from tcelm.train.optim import restore_rows, slow_head_rows, snapshot_rows

    for protect in (False, True):
        torch.manual_seed(0)
        m = nn.Sequential(_SlowDN())
        w = m[0].in_proj_a.weight
        w0 = w.detach().clone()
        opt = torch.optim.AdamW(m.parameters(), lr=0.1, weight_decay=0.1)
        g = torch.randn_like(w)
        g[[6, 7]] = 0.0  # H6: the masked heads' gate rows get no gradient
        w.grad = g
        snap = snapshot_rows(slow_head_rows(m)) if protect else None
        opt.step()
        if snap:
            restore_rows(snap)
        if protect:
            assert torch.equal(w[[6, 7]], w0[[6, 7]])  # bit-identical
        else:
            assert not torch.equal(w[[6, 7]], w0[[6, 7]])  # the audit's finding: decayed with no gradient
        assert not torch.equal(w[:6], w0[:6])  # the other rows train as usual


def test_slow_head_rows_on_the_model():
    from tcelm.config import ModelConfig
    from tcelm.model.model import TCELM
    from tcelm.train.optim import slow_head_rows

    base = ModelConfig()
    cfg = ModelConfig(**{**base.__dict__, "n_layers": 4, "d_model": 128, "vocab_size": 512})
    cfg.slow_heads.enabled = True
    rows = slow_head_rows(TCELM(cfg, init_seed=0))
    assert len(rows) >= 1 and all(idx.tolist() == list(cfg.slow_heads.heads) for _, idx in rows)
    cfg.slow_heads.enabled = False
    assert slow_head_rows(TCELM(cfg, init_seed=0)) == []


# ---------------------------------------------------------------- item 7: exact bytes for TCELM's docval
TCELM_VAL = ROOT / "data/val"


def _tcelm_val_dir():
    from tcelm.config import load_config

    try:
        return Path(load_config(str(ROOT / "configs/train/baseline.yaml")).data.val_dir)
    except Exception:
        return None


def test_exact_bytes_equal_doc_nbytes():
    vd = _tcelm_val_dir()
    if vd is None or not (ROOT / vd).exists() and not vd.exists():
        pytest.skip("TCELM val data not on this machine")
    from tcelm.analysis.doc_bpb import tok_bytes
    from tcelm.data.loader import ValStream

    vs = ValStream(str(vd if vd.is_absolute() else ROOT / vd), "val_fwe_clean")
    toks = vs.read(0, vs.n_tokens).astype(np.int64)
    exact = tok_bytes(exact=True)
    assert int(exact[toks].sum()) == int(np.asarray(vs.doc_nbytes).sum())  # the stream's own byte count
    legacy = tok_bytes()
    assert int(legacy[toks].sum()) > int(exact[toks].sum())  # the registered rule: U+FFFD's 3 bytes, +0.064%


# ---------------------------------------------------------------- item 8: the dirty-tree launch guard
def _repo(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", "src/a.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
    return git


def test_launch_guard(tmp_path):
    from types import SimpleNamespace

    from tcelm.train.trainer import launch_guard

    _repo(tmp_path)
    out = tmp_path / "runs"
    cfg = SimpleNamespace(run=SimpleNamespace(out_dir=str(out), name="r"))
    (tmp_path / "notes.md").write_text("untracked, not code\n")
    assert launch_guard(cfg, False, tmp_path)["dirty"] is False and not (out / "r").exists()  # clean: nothing written
    (tmp_path / "src" / "a.py").write_text("x = 2\n")  # a tracked change
    with pytest.raises(SystemExit):
        launch_guard(cfg, False, tmp_path)
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "src" / "new.py").write_text("y = 1\n")  # untracked code
    with pytest.raises(SystemExit):
        launch_guard(cfg, False, tmp_path)
    (tmp_path / "src" / "a.py").write_text("x = 3\n")
    r = launch_guard(cfg, True, tmp_path)  # allowed: the diff and the untracked list are recorded
    assert r["dirty"] and (out / "r" / "git_diff.patch").read_text().count("+x = 3") == 1
    assert set((out / "r" / "untracked.txt").read_text().split()) >= {"src/new.py", "notes.md"}

"""X1, reduced (D-062 Q4), CPU only: the SmolLM2-360M intermediate-checkpoint ids of tcelm.analysis.cross_model
resolve; the reduced N7 metrics (two_timescale.layer_metrics_x1) are layer_metrics' numbers; when the inputs are
present, the earliest checkpoint loads and runs through cross_model.Subject on CPU, and the reduced N7 path reproduces
N10's final SmolLM2-360M numbers from N10's stored coordinates."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tcelm.analysis import cross_model as CM
from tcelm.analysis import two_timescale as TT

ROOT = Path(__file__).resolve().parents[2]
N10_360M = ROOT / "analysis_cache/n10/smollm2_360m"
LOOK_KEYS = ("from_state", "from_running_mean", "from_state_and_mean", "increment_state_beyond_mean")


def test_x1_ids_resolve():
    steps = sorted(int(b.split("-")[1]) for b in CM.X1_BRANCHES)
    assert CM.X1_GRID[0] == f"step-{steps[0]}" and CM.X1_GRID[-1] == f"step-{steps[-1]}"  # earliest and last
    assert 4 <= len(CM.X1_GRID) <= 6
    toks = []
    for b in CM.X1_GRID:
        mid = f"smollm2_360m@{b}"
        spec = CM.MODELS[mid]
        assert CM.is_x1(mid) and spec["repo"] == CM.X1_REPO and spec["branch"] == b and spec["tok"] == "ours"
        assert re.fullmatch("[0-9a-f]{40}", spec["rev"])
        assert spec["train_tokens"] == int(b.split("-")[1]) * 1_572_864
        toks.append(spec["train_tokens"])
    assert toks == sorted(toks) and toks[0] < 3e11 and toks[-1] > 4e12
    fin = CM.MODELS["smollm2_360m@final"]
    assert CM.is_x1("smollm2_360m@final")
    assert (fin["repo"], fin["rev"], fin["tok"]) == tuple(CM.MODELS["smollm2_360m"][k] for k in ("repo", "rev", "tok"))
    for m in ("smollm2_135m", "smollm2_360m", "smollm2_1.7b", "qwen35_0.8b", "qwen35_2b", "ours_10B_d", "ours_2.5B_d"):
        assert not CM.is_x1(m)  # N10 ids keep the full stages


def _toy(D=30, Lq=72, k=12, seed=0):
    """Documents with a mean offset and AR(1) dynamics, so every R^2 is away from 0."""
    g = torch.Generator().manual_seed(seed)
    mu = 2 * torch.randn(D, 1, k, generator=g)
    z, x = torch.empty(D, Lq, k), torch.randn(D, k, generator=g)
    for t in range(Lq):
        x = 0.7 * x + torch.randn(D, k, generator=g)
        z[:, t] = x
    perm = torch.randperm(D, generator=g)
    return z + mu, {"train": perm[:18], "val": perm[18:23], "test": perm[23:]}


def test_layer_metrics_x1_equals_layer_metrics():
    z, idx = _toy()
    full = TT.layer_metrics(z, idx)
    red, pd = TT.layer_metrics_x1(z, idx)
    assert red["variance_share_context"] == pytest.approx(full["variance_share_context"], rel=1e-7)
    assert red["gamma"]["1"] == full["gamma"]["1"]
    for key in LOOK_KEYS:
        assert red["lookahead_residual_R2"]["1"][key] == pytest.approx(full["lookahead_residual_R2"]["1"][key],
                                                                       rel=1e-6, abs=1e-9)
    assert red["lookahead_residual_R2"]["1"]["increment_state_beyond_mean"] > 0.01  # the toy has a real increment
    # per-document / per-position values reproduce the pooled numbers
    assert pd["between"].shape == pd["within"].shape == (30,)
    share = pd["between"].sum() / (pd["between"].sum() + pd["within"].sum())
    assert share == pytest.approx(red["variance_share_context"], rel=1e-5)
    n_test, Lq = len(idx["test"]), z.shape[1]
    sst = pd["sst"].astype(np.float64).sum()
    for key, col in (("from_state", "sse_state"), ("from_running_mean", "sse_mean"), ("from_state_and_mean", "sse_both")):
        assert pd[col].shape == (n_test, Lq - 33)
        assert 1 - pd[col].astype(np.float64).sum() / sst == pytest.approx(red["lookahead_residual_R2"]["1"][key],
                                                                           abs=1e-5)


def test_x1_checkpoint_loads_on_cpu(monkeypatch):
    """The earliest checkpoint (the one downloaded for this test) resolves to its pinned snapshot, has SmolLM2-360M's
    architecture, and gives trained-model NLL on two probe_ood documents through Subject's hooks on CPU."""
    monkeypatch.chdir(ROOT)
    mid = f"smollm2_360m@{CM.X1_GRID[0]}"
    try:
        path = Path(CM.model_path(mid))
    except AssertionError:
        pytest.skip(f"{mid} not downloaded (scripts/download_x1.py {CM.X1_GRID[0]})")
    assert path.name == CM.MODELS[mid]["rev"]
    cfg = json.loads((path / "config.json").read_text())
    assert (cfg["num_hidden_layers"], cfg["hidden_size"], cfg["vocab_size"]) == (32, 960, 49152)
    assert cfg["rope_theta"] == 10000.0  # the final release has 1e5 (long-context stage after the last branch)
    if not (N10_360M / "docs.npz").exists():
        pytest.skip("N10 documents not present")
    toks = torch.from_numpy(np.load(N10_360M / "docs.npz")["probe_ood__tokens"][:2].astype(np.int64))
    S = CM.Subject(mid, device="cpu")
    assert (S.n, S.d, S.layers) == (32, 960, [0, 8, 16, 19, 24, 28, 32])
    with torch.no_grad():
        st, last = S.forward(toks, S.layers[-1:])
    nll = S.nll(last, toks)
    assert list(st) == [32] and tuple(st[32].shape) == (2, 512, 960) and torch.isfinite(st[32].float()).all()
    m = float(nll[:, :-1].mean())
    assert 1.0 < m < 5.0, m  # trained weights (uniform over the vocabulary would be 10.8 nats)


def _x1_dir(tmp_path, monkeypatch, mid):
    """An X1 model directory under a temporary ROOT holding N10's (identical) documents of the final SmolLM2-360M."""
    monkeypatch.chdir(ROOT)
    if not (N10_360M / "docs.npz").exists():
        pytest.skip("N10 outputs for smollm2_360m not present")
    monkeypatch.setattr(CM, "ROOT", tmp_path)
    d = tmp_path / mid
    d.mkdir()
    (d / "docs.npz").symlink_to(N10_360M / "docs.npz")
    return d


@pytest.mark.slow
def test_x1_n7_stage_reproduces_n10_final(tmp_path, monkeypatch):
    """Consistency point: the reduced n7 stage (X1 branch of cross_model.stage_n7, CUDA calls mapped to CPU) on N10's
    stored last-layer coordinates of the final SmolLM2-360M (probe_ood) gives N10's numbers (N10 ran on the GPU, so
    FP32 rounding differs slightly). ~30 s, ~5 GB."""
    zf, rf = N10_360M / "z_probe_ood_L32.npy", N10_360M / "n7_probe_ood.json"
    if not (zf.exists() and rf.exists()):
        pytest.skip("N10 outputs for smollm2_360m not present")
    mid = "smollm2_360m@final"
    d = _x1_dir(tmp_path, monkeypatch, mid)
    (d / "z_probe_ood_L32.npy").symlink_to(zf)
    torch.save({"layers": [32], "rel": [1.0], "transforms": {}}, d / "transforms.pt")  # as the reduced states stage
    as_tensor = torch.as_tensor
    monkeypatch.setattr(torch, "as_tensor", lambda x, device=None, **kw: as_tensor(x, **kw))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: self)
    res = CM.stage_n7(mid, "probe_ood")
    ref = json.loads(rf.read_text())["layers"]["32"]
    ent = res["layers"]["32"]
    assert list(res["layers"]) == ["32"] and ent["rel_depth"] == 1.0
    assert ent["gamma"]["1"] == ref["gamma"]["1"]
    assert ent["variance_share_context"] == pytest.approx(ref["variance_share_context"], abs=1e-5)
    for key in LOOK_KEYS:
        assert ent["lookahead_residual_R2"]["1"][key] == pytest.approx(ref["lookahead_residual_R2"]["1"][key], abs=2e-4)
    pd = res["_per_doc"]
    assert pd["L32__sst"].shape == (250, 512 - 33) and pd["L32__between"].shape == (1000,)
    assert sorted(k for k in pd if k.startswith("split__")) == ["split__test", "split__train", "split__val"]


def test_x1_x5_stage_last_layer_matches_n10(tmp_path, monkeypatch):
    """The X1 branch of cross_model.stage_x5 keeps the last layer only and stores per-document curves; fed N10's
    per-document curves of the final SmolLM2-360M (last layer; the Hutchinson probes do not depend on the layers, so
    the reduced stage computes exactly these), its summaries equal N10's x5.json at layer 32."""
    parts, xf = N10_360M / "x5_parts", N10_360M / "x5.json"
    if not (xf.exists() and parts.exists()):
        pytest.skip("N10 X5 outputs for smollm2_360m not present")
    mid = "smollm2_360m@final"
    d = _x1_dir(tmp_path, monkeypatch, mid)
    (d / "x5_parts").mkdir()
    for f in parts.glob("*.npy"):  # [6 layers, 3 targets, 10 distances] -> the last layer
        np.save(d / "x5_parts" / f.name, np.load(f)[-1:])

    class NoModel:  # every document is present, so the stage only aggregates
        layers = [0, 8, 16, 19, 24, 28, 32]
        m = torch.nn.Linear(1, 1)

        def __init__(self, mid):
            pass

    monkeypatch.setattr(CM, "Subject", NoModel)
    res = CM.stage_x5(mid)
    ref = json.loads(xf.read_text())
    assert res["layers"] == [32]
    for s, n in (("probe_id", 64), ("probe_ood", 32)):
        assert list(res["sets"][s]) == ["32"]
        assert res["sets"][s]["32"] == ref["sets"][s]["32"]
        assert res["n9"][s]["32"]["mean_distance"] == pytest.approx(ref["n9"][s]["32"]["mean_distance"], rel=1e-12)
        assert res["_per_doc"][f"{s}__curves"].shape == (n, 1, 3, 10) and len(res["_per_doc"][f"{s}__docs"]) == n

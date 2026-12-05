"""X1, reduced (D-062 Q4; 135M series D-066 Q5), CPU only: the SmolLM2-360M and SmolLM2-135M intermediate-checkpoint
ids of tcelm.analysis.cross_model resolve to pinned revisions, and the N10 / 360M ids are unchanged by the 135M series;
the reduced N7 metrics (two_timescale.layer_metrics_x1) are layer_metrics' numbers; when the inputs are present, each
series' earliest checkpoint loads and runs through cross_model.Subject on CPU, and the reduced N7 / X5 paths reproduce
N10's final SmolLM2-360M and SmolLM2-135M numbers from N10's stored outputs; scripts/download_x1.py selects and logs
either series; scripts/x1_smollm2_report.py compiles both series from partial outputs."""
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tcelm.analysis import cross_model as CM
from tcelm.analysis import two_timescale as TT

ROOT = Path(__file__).resolve().parents[2]
N10_360M = ROOT / "analysis_cache/n10/smollm2_360m"
N10 = ROOT / "analysis_cache/n10"
# per N10 base id: last layer, hidden size, Subject's layers
ARCH = {"smollm2_360m": (32, 960, [0, 8, 16, 19, 24, 28, 32]), "smollm2_135m": (30, 576, [0, 8, 15, 18, 22, 26, 30])}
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


def test_x1_135m_ids_resolve():
    """The 135M series: pinned commits, step x 1,048,576 tokens, the grid from the earliest branch to the last, and the
    360M grid's token positions matched exactly (0.25T, 0.50T, 1.01T, 2.01T); the 135M final is N10's."""
    steps = sorted(int(b.split("-")[1]) for b in CM.X1_135M_BRANCHES)
    assert len(steps) == 8 and steps == [240000 * i for i in range(1, 9)]  # every branch of the repo (2026-12-05)
    assert CM.X1_135M_GRID[0] == f"step-{steps[0]}" and CM.X1_135M_GRID[-1] == f"step-{steps[-1]}"
    assert 4 <= len(CM.X1_135M_GRID) <= 6
    assert CM.X1_135M_REPO == "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints"
    toks = []
    for b, sha in CM.X1_135M_BRANCHES.items():
        mid = f"smollm2_135m@{b}"
        spec = CM.MODELS[mid]
        assert CM.is_x1(mid) and spec["repo"] == CM.X1_135M_REPO and spec["branch"] == b and spec["tok"] == "ours"
        assert spec["rev"] == sha and re.fullmatch("[0-9a-f]{40}", sha)
        assert spec["train_tokens"] == int(b.split("-")[1]) * 1_048_576
    for b in CM.X1_135M_GRID:
        toks.append(CM.MODELS[f"smollm2_135m@{b}"]["train_tokens"])
    assert toks == sorted(toks) and toks[0] < 3e11 and toks[-1] > 2e12
    t360 = {CM.MODELS[f"smollm2_360m@{b}"]["train_tokens"] for b in CM.X1_GRID}
    assert sorted(set(toks) & t360) == [251658240000, 503316480000, 1006632960000, 2013265920000]
    fin = CM.MODELS["smollm2_135m@final"]
    assert CM.is_x1("smollm2_135m@final") and fin["train_tokens"] is None
    assert (fin["repo"], fin["rev"], fin["tok"]) == tuple(CM.MODELS["smollm2_135m"][k] for k in ("repo", "rev", "tok"))
    assert set(CM.X1_SERIES) == {"smollm2_360m", "smollm2_135m"}
    for s, ser in CM.X1_SERIES.items():
        for b, sha in ser["branches"].items():
            assert CM.MODELS[f"{s}@{b}"]["rev"] == sha and CM.MODELS[f"{s}@{b}"]["repo"] == ser["repo"]
        assert all(b in ser["branches"] for b in ser["grid"])
    assert not set(CM.X1_135M_BRANCHES.values()) & set(CM.X1_BRANCHES.values())


def test_n10_and_360m_ids_unchanged():
    """Adding the 135M series leaves N10's ids and the 360M X1 ids exactly as they were."""
    n10 = {
        "smollm2_135m": {"repo": "HuggingFaceTB/SmolLM2-135M", "rev": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "tok": "ours"},
        "smollm2_360m": {"repo": "HuggingFaceTB/SmolLM2-360M", "rev": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49", "tok": "ours"},
        "smollm2_1.7b": {"repo": "HuggingFaceTB/SmolLM2-1.7B", "rev": "effd688a12921b4cc83e3312b6feb579f70f9c71", "tok": "ours"},
        "qwen35_0.8b": {"repo": "Qwen/Qwen3.5-0.8B-Base", "rev": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", "tok": "own"},
        "qwen35_2b": {"repo": "Qwen/Qwen3.5-2B-Base", "rev": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", "tok": "own"},
        "ours_10B_d": {"e1": "s0_10B_d", "tok": "ours"},
        "ours_2.5B_d": {"e1": "s0_2.5B_d", "tok": "ours"}}
    for m, spec in n10.items():
        assert CM.MODELS[m] == spec and not CM.is_x1(m)
    assert CM.X1_REPO == "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints" and CM.X1_GBS_TOKENS == 1_572_864
    assert CM.X1_GRID == ["step-160000", "step-320000", "step-640000", "step-1280000", "step-1920000", "step-2560000"]
    assert len(CM.X1_BRANCHES) == 16 and CM.X1_BRANCHES["step-160000"] == "0c922937fdb52bd5a68d9505e98492a57d930a75"
    assert CM.X1_BRANCHES["step-2560000"] == "6587c7a7b6179794ee17a43d3e0376d560a49183"
    for b, sha in CM.X1_BRANCHES.items():
        assert CM.MODELS[f"smollm2_360m@{b}"] == {"repo": CM.X1_REPO, "rev": sha, "branch": b, "tok": "ours", "x1": True,
                                                  "train_tokens": int(b.split("-")[1]) * 1_572_864}
    assert CM.MODELS["smollm2_360m@final"] == dict(n10["smollm2_360m"], branch="final release (N10)", x1=True,
                                                   train_tokens=None)
    x1 = sorted(m for m in CM.MODELS if CM.is_x1(m))
    assert len(x1) == 16 + 1 + 8 + 1 and set(CM.MODELS) == set(n10) | set(x1)
    assert CM.X1_SETS == ("probe_ood",)


@pytest.mark.parametrize("base,grid", [("smollm2_360m", "X1_GRID"), ("smollm2_135m", "X1_135M_GRID")])
def test_x1_checkpoint_loads_on_cpu(monkeypatch, base, grid):
    """Each series' earliest checkpoint (once downloaded) resolves to its pinned snapshot, has the final model's
    architecture at RoPE theta 1e4 / 2,048 positions, and gives trained-model NLL on two probe_ood documents through
    Subject's hooks on CPU."""
    monkeypatch.chdir(ROOT)
    branch = getattr(CM, grid)[0]
    mid = f"{base}@{branch}"
    try:
        path = Path(CM.model_path(mid))
    except AssertionError:
        only = " --only 135m" if base == "smollm2_135m" else ""
        pytest.skip(f"{mid} not downloaded (scripts/download_x1.py{only} {branch})")
    last, d, layers = ARCH[base]
    assert path.name == CM.MODELS[mid]["rev"]
    cfg = json.loads((path / "config.json").read_text())
    assert (cfg["num_hidden_layers"], cfg["hidden_size"], cfg["vocab_size"]) == (last, d, 49152)
    assert cfg["rope_theta"] == 10000.0  # the final release has 1e5 (long-context stage after the last branch)
    assert cfg["max_position_embeddings"] == 2048
    if not (N10 / base / "docs.npz").exists():
        pytest.skip("N10 documents not present")
    toks = torch.from_numpy(np.load(N10 / base / "docs.npz")["probe_ood__tokens"][:2].astype(np.int64))
    S = CM.Subject(mid, device="cpu")
    assert (S.n, S.d, S.layers) == (last, d, layers)
    with torch.no_grad():
        st, lh = S.forward(toks, S.layers[-1:])
    nll = S.nll(lh, toks)
    assert list(st) == [last] and tuple(st[last].shape) == (2, 512, d) and torch.isfinite(st[last].float()).all()
    m = float(nll[:, :-1].mean())
    assert 1.0 < m < 5.0, m  # trained weights (uniform over the vocabulary would be 10.8 nats)


def _x1_dir(tmp_path, monkeypatch, mid):
    """An X1 model directory under a temporary ROOT holding N10's (identical) documents of the same final model."""
    monkeypatch.chdir(ROOT)
    src = N10 / mid.split("@")[0]
    if not (src / "docs.npz").exists():
        pytest.skip(f"N10 outputs for {src.name} not present")
    monkeypatch.setattr(CM, "ROOT", tmp_path)
    d = tmp_path / mid
    d.mkdir()
    (d / "docs.npz").symlink_to(src / "docs.npz")
    return d


@pytest.mark.slow
@pytest.mark.parametrize("base", ["smollm2_360m", "smollm2_135m"])
def test_x1_n7_stage_reproduces_n10_final(tmp_path, monkeypatch, base):
    """Consistency point: the reduced n7 stage (X1 branch of cross_model.stage_n7, CUDA calls mapped to CPU) on N10's
    stored last-layer coordinates of the final model (probe_ood) gives N10's numbers (N10 ran on the GPU, so FP32
    rounding differs slightly). ~30 s, ~5 GB each."""
    last = ARCH[base][0]
    zf, rf = N10 / base / f"z_probe_ood_L{last}.npy", N10 / base / "n7_probe_ood.json"
    if not (zf.exists() and rf.exists()):
        pytest.skip(f"N10 outputs for {base} not present")
    mid = f"{base}@final"
    d = _x1_dir(tmp_path, monkeypatch, mid)
    (d / f"z_probe_ood_L{last}.npy").symlink_to(zf)
    torch.save({"layers": [last], "rel": [1.0], "transforms": {}}, d / "transforms.pt")  # as the reduced states stage
    as_tensor = torch.as_tensor
    monkeypatch.setattr(torch, "as_tensor", lambda x, device=None, **kw: as_tensor(x, **kw))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: self)
    res = CM.stage_n7(mid, "probe_ood")
    ref = json.loads(rf.read_text())["layers"][str(last)]
    ent = res["layers"][str(last)]
    assert list(res["layers"]) == [str(last)] and ent["rel_depth"] == 1.0
    assert ent["gamma"]["1"] == ref["gamma"]["1"]
    assert ent["variance_share_context"] == pytest.approx(ref["variance_share_context"], abs=1e-5)
    for key in LOOK_KEYS:
        assert ent["lookahead_residual_R2"]["1"][key] == pytest.approx(ref["lookahead_residual_R2"]["1"][key], abs=2e-4)
    pd = res["_per_doc"]
    assert pd[f"L{last}__sst"].shape == (250, 512 - 33) and pd[f"L{last}__between"].shape == (1000,)
    assert sorted(k for k in pd if k.startswith("split__")) == ["split__test", "split__train", "split__val"]


@pytest.mark.parametrize("base", ["smollm2_360m", "smollm2_135m"])
def test_x1_x5_stage_last_layer_matches_n10(tmp_path, monkeypatch, base):
    """The X1 branch of cross_model.stage_x5 keeps the last layer only and stores per-document curves; fed N10's
    per-document curves of the final model (last layer; the Hutchinson probes do not depend on the layers, so the
    reduced stage computes exactly these), its summaries equal N10's x5.json at the last layer."""
    last, _, layers = ARCH[base]
    parts, xf = N10 / base / "x5_parts", N10 / base / "x5.json"
    if not (xf.exists() and parts.exists()):
        pytest.skip(f"N10 X5 outputs for {base} not present")
    mid = f"{base}@final"
    d = _x1_dir(tmp_path, monkeypatch, mid)
    (d / "x5_parts").mkdir()
    for f in parts.glob("*.npy"):  # [6 layers, 3 targets, 10 distances] -> the last layer
        np.save(d / "x5_parts" / f.name, np.load(f)[-1:])

    class NoModel:  # every document is present, so the stage only aggregates
        m = torch.nn.Linear(1, 1)

        def __init__(self, mid):
            self.layers = layers

    monkeypatch.setattr(CM, "Subject", NoModel)
    res = CM.stage_x5(mid)
    ref = json.loads(xf.read_text())
    L = str(last)
    assert res["layers"] == [last]
    for s, n in (("probe_id", 64), ("probe_ood", 32)):
        assert list(res["sets"][s]) == [L]
        assert res["sets"][s][L] == ref["sets"][s][L]
        assert res["n9"][s][L]["mean_distance"] == pytest.approx(ref["n9"][s][L]["mean_distance"], rel=1e-12)
        assert res["_per_doc"][f"{s}__curves"].shape == (n, 1, 3, 10) and len(res["_per_doc"][f"{s}__docs"]) == n


# ===================================================================================== scripts
def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_download_x1_series(tmp_path, monkeypatch):
    """download_x1: without --only the 360M series as before; --only 135m the 135M grid, pinned, logged like the 360M
    checkpoints (same record keys), skipped once logged. The hub is faked (no network)."""
    dl = _script("download_x1")
    assert dl.parse([]) == (CM.X1_GRID, "smollm2_360m")
    assert dl.parse(["step-160000"]) == (["step-160000"], "smollm2_360m")
    assert dl.parse(["--only", "135m"]) == (CM.X1_135M_GRID, "smollm2_135m")
    assert dl.parse(["--only", "135m", "step-240000"]) == (["step-240000"], "smollm2_135m")
    fetched = []

    class Api:
        def model_info(self, repo, revision=None):  # repository card Apache-2.0, branch cards without a license
            return SimpleNamespace(card_data={"license": "apache-2.0"} if revision is None else None)

    def snapshot(repo, revision, allow_patterns):
        p = tmp_path / "hub" / revision
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text("{}")
        fetched.append((repo, revision))
        return str(p)

    log = tmp_path / "download_log.jsonl"
    monkeypatch.setattr(dl, "HfApi", Api)
    monkeypatch.setattr(dl, "snapshot_download", snapshot)
    monkeypatch.setattr(dl, "LOG", log)
    dl.main(*dl.parse(["--only", "135m"]))
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["branch"] for r in recs] == CM.X1_135M_GRID
    assert fetched == [(CM.X1_135M_REPO, CM.X1_135M_BRANCHES[b]) for b in CM.X1_135M_GRID]
    keys = {"item", "repo", "revision", "branch", "train_tokens", "license", "license_source", "path", "bytes",
            "seconds", "date"}  # as the 360M records in data/external/download_log.jsonl
    for r in recs:
        assert set(r) == keys and r["item"] == "x1_model" and r["repo"] == CM.X1_135M_REPO
        assert r["revision"] == CM.X1_135M_BRANCHES[r["branch"]]
        assert r["train_tokens"] == CM.MODELS[f"smollm2_135m@{r['branch']}"]["train_tokens"]
        assert (r["license"], r["license_source"]) == ("apache-2.0", "repository card (main)")
    dl.main(*dl.parse(["--only", "135m"]))  # already logged: nothing appended
    assert len(log.read_text().splitlines()) == len(CM.X1_135M_GRID)
    dl.main(*dl.parse(["step-160000"]))  # the 360M series, unchanged
    r = json.loads(log.read_text().splitlines()[-1])
    assert (r["repo"], r["revision"], r["branch"]) == (CM.X1_REPO, CM.X1_BRANCHES["step-160000"], "step-160000")
    assert r["train_tokens"] == 160000 * 1_572_864
    with pytest.raises(SystemExit):  # a 135M-only branch name is not a 360M branch
        dl.main(*dl.parse(["step-240000"]))


def _toy_n7(d: Path, layer: int, seed: int):
    """Reduced n7 outputs as cross_model writes them (n7_probe_ood.json + n7_probe_ood_per_doc.npz) from a toy z;
    the document split is the same for every model, as in N10."""
    z, _ = _toy(D=40, seed=seed)
    _, idx = _toy(D=40, seed=0)
    ent, pd = TT.layer_metrics_x1(z, idx)
    ent["rel_depth"] = 1.0
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "n7_probe_ood_per_doc.npz", **{f"L{layer}__{k}": v for k, v in pd.items()},
             **{f"split__{s}": v.numpy() for s, v in idx.items()})
    res = {"model": d.name, "set": "probe_ood", "n_docs": {s: int(len(v)) for s, v in idx.items()},
           "layers": {str(layer): ent}, "per_doc_file": "n7_probe_ood_per_doc.npz"}
    (d / "n7_probe_ood.json").write_text(json.dumps(res))
    return ent


def _toy_x5(d: Path, layer: int, seed: int, n10_parts: bool = False):
    """X5 outputs as cross_model writes them: x5.json + x5_per_doc.npz (X1 path) or x5_parts/ (N10 path)."""
    from tcelm.analysis.jacobians import DISTANCES, TARGETS, summarize_curves

    rng = np.random.default_rng(seed)
    dist = np.asarray(DISTANCES, float)
    d.mkdir(parents=True, exist_ok=True)
    res = {"model": d.name, "distances": DISTANCES, "targets": TARGETS, "R": 8, "layers": [layer], "sets": {}, "n9": {}}
    per = {}
    for s, n in (("probe_id", 6), ("probe_ood", 4)):
        docs = np.arange(n) * 3 + 1
        scale = 2 + seed + rng.random((n, 1, 3, 1))
        curves = (np.exp(-dist / scale) * (1 + rng.random((n, 1, 3, 1)))).astype(np.float32)  # [n, 1 layer, 3, 10]
        summ = summarize_curves(curves[:, 0].reshape(-1, len(dist)), DISTANCES)
        res["sets"][s] = {str(layer): summ}
        res["n9"][s] = {str(layer): CM.n9_summary(summ["normalized_mean"], DISTANCES)}
        if n10_parts:
            (d / "x5_parts").mkdir(exist_ok=True)
            for i, di in enumerate(docs):  # N10 stores [layers, targets, distances]; the last layer last
                np.save(d / "x5_parts" / f"{s}_{di}.npy", np.concatenate([curves[i] * 0.5, curves[i]]))
        else:
            per.update({f"{s}__curves": curves, f"{s}__docs": docs})
    if per:
        np.savez(d / "x5_per_doc.npz", **per)
    (d / "x5.json").write_text(json.dumps(res))
    return res


def test_x1_report_both_series_partial(tmp_path, monkeypatch):
    """The builder compiles both series from partial outputs: absent ids and measures are listed as missing, paired
    differences exist only where both sides have per-document values, every comparison is labelled same regime /
    across the long-context stage / finals, the 360M comparison names are kept, and the regime check reads configs."""
    rep = _script("x1_smollm2_report")
    root = tmp_path / "n10"
    # 360M: 160000 full, 320000 n7 only, 1280000 full; 135M: 240000 full, 480000 X5 only, 1920000 full
    full = {"smollm2_360m@step-160000": 1, "smollm2_360m@step-1280000": 2, "smollm2_135m@step-240000": 3,
            "smollm2_135m@step-1920000": 4, "smollm2_360m@final": 5}
    ents = {}
    for mid, seed in full.items():
        last = ARCH[mid.split("@")[0]][0]
        ents[mid] = _toy_n7(root / mid, last, seed)
        _toy_x5(root / mid, last, seed)
    _toy_n7(root / "smollm2_360m@step-320000", 32, 6)
    _toy_x5(root / "smollm2_135m@step-480000", 30, 7)
    # N10's finals: 360M with N7 (no per-document values) and X5 parts; 135M N7 only; 1.7B absent
    n10_360 = _toy_n7(root / "smollm2_360m", 32, 8)
    (root / "smollm2_360m" / "n7_probe_ood_per_doc.npz").unlink()
    _toy_x5(root / "smollm2_360m", 32, 8, n10_parts=True)
    _toy_n7(root / "smollm2_135m", 30, 9)
    (root / "smollm2_135m" / "n7_probe_ood_per_doc.npz").unlink()

    cfgs = tmp_path / "cfg"  # configs: intermediates theta 1e4 / 2,048, finals 1e5 / 8,192
    def fake_path(mid):
        spec = CM.MODELS[mid]
        if mid in ("smollm2_1.7b",) or mid.startswith("smollm2_135m@step-1440000"):
            raise AssertionError("not downloaded")
        p = cfgs / mid
        p.mkdir(parents=True, exist_ok=True)
        inter = "@step-" in mid
        (p / "config.json").write_text(json.dumps({"rope_theta": 10000.0 if inter else 100000,
                                                   "max_position_embeddings": 2048 if inter else 8192,
                                                   "_repo": spec["repo"]}))
        return str(p)

    monkeypatch.setattr(rep, "model_path", fake_path)
    rep.MISSING.clear()
    M = rep.compile_metrics(root)
    ck, P, reg = M["checkpoints"], M["paired_differences"], M["comparison_regime"]
    assert list(ck) == [f"smollm2_360m@{b}" for b in CM.X1_GRID] + [f"smollm2_135m@{b}" for b in CM.X1_135M_GRID]
    assert ck["smollm2_135m@step-240000"]["series"] == "smollm2_135m" and ck["smollm2_135m@step-240000"]["layer"] == 30
    for mid, e in ents.items():
        if mid in ck:
            assert ck[mid]["mu_doc_share"] == e["variance_share_context"]
            assert ck[mid]["lookahead_gain_k1"] == e["lookahead_residual_R2"]["1"]["increment_state_beyond_mean"]
            lo, hi = ck[mid]["mu_doc_share_ci"]
            assert lo <= ck[mid]["mu_doc_share"] <= hi
    assert ck["smollm2_135m@step-1920000"]["lr_phase_inferred"] == "decay (inferred)"
    assert ck["smollm2_135m@step-1440000"]["lr_phase_inferred"] == "stable"
    assert ck["smollm2_360m@step-1920000"]["lr_phase_inferred"] == "stable"
    assert "mu_doc_share" not in ck["smollm2_360m@step-640000"] and "mu_doc_share" not in ck["smollm2_135m@step-480000"]
    assert "influence_distance_probe_ood" in ck["smollm2_135m@step-480000"]
    assert str(root / "smollm2_135m@step-960000" / "n7_probe_ood.json") in rep.MISSING
    # the 360M names as before; the 135M analogues; every comparison has a regime
    for name in ["smollm2_360m@step-320000 - smollm2_360m@step-160000",
                 "final 360M - smollm2_360m@step-2560000 (long-context stage)", "final 360M - final 135M (size)",
                 "final 1.7B - final 360M (size)", "smollm2_135m@step-1920000 - smollm2_135m@step-240000",
                 "final 135M - smollm2_135m@step-1920000 (long-context stage)"]:
        assert name in P
    assert set(reg) == set(P)
    size = [n for n in P if "(size at" in n]
    assert size == ["smollm2_360m@step-160000 - smollm2_135m@step-240000 (size at 252B)",
                    "smollm2_360m@step-320000 - smollm2_135m@step-480000 (size at 503B)",
                    "smollm2_360m@step-640000 - smollm2_135m@step-960000 (size at 1.01T)",
                    "smollm2_360m@step-1280000 - smollm2_135m@step-1920000 (size at 2.01T)"]
    for n in size:
        assert reg[n] == rep.REGIMES["size_matched"] and reg[n].startswith("same regime")
    assert reg["smollm2_135m@step-960000 - smollm2_135m@step-240000"] == rep.REGIMES["trend"]
    assert reg["final 135M - smollm2_135m@step-1920000 (long-context stage)"].startswith("crosses the long-context")
    assert reg["final 360M - final 135M (size)"] == rep.REGIMES["finals"]
    assert "LR phase differs" in M["comparison_notes"][size[3]] and size[0] not in M["comparison_notes"]
    # paired: both sides full -> all four measures, equal to the difference of the per-document recomputations
    d0 = P[size[0]]
    assert set(d0) == {"mu_doc_share", "lookahead_gain_k1", "influence_distance_probe_ood",
                       "influence_distance_probe_id"}
    a, b = ck["smollm2_135m@step-240000"], ck["smollm2_360m@step-160000"]
    assert d0["mu_doc_share"][0] == pytest.approx(b["mu_doc_share"] - a["mu_doc_share"], abs=2e-5)
    assert d0["influence_distance_probe_ood"][0] == pytest.approx(
        b["influence_distance_probe_ood_recomputed"] - a["influence_distance_probe_ood_recomputed"], rel=1e-9)
    assert b["influence_distance_probe_ood_recomputed"] == pytest.approx(b["influence_distance_probe_ood"], rel=1e-6)
    lo, hi = d0["lookahead_gain_k1"][1]
    assert lo <= d0["lookahead_gain_k1"][0] <= hi
    assert P[size[1]] == {} and P[size[2]] == {}  # n7 only vs X5 only; both absent
    assert P["final 360M - smollm2_360m@step-2560000 (long-context stage)"] == {}
    # 135M final: no reduced re-run, N10's has no per-document values or X5 -> nothing paired; 360M final re-run exists
    assert P["final 360M - final 135M (size)"] == {} and M["final_135m_reduced_path"] is None
    assert set(P["final 135M - smollm2_135m@step-1920000 (long-context stage)"]) == set()
    chk = M["check_reduced_vs_n10_final_360m"]
    assert chk["mu_doc_share"]["n10"] == n10_360["variance_share_context"] and "abs_diff" in chk["mu_doc_share"]
    assert M["check_reduced_vs_n10_final_135m"] is None
    assert M["regime_mismatches"] == []
    assert ck["smollm2_135m@step-240000"]["rope_theta"] == 10000.0
    assert ck["smollm2_135m@step-1440000"]["rope_theta"] is None  # not downloaded
    assert M["finals"]["smollm2_135m"]["max_position_embeddings"] == 8192
    # table and figure
    md = rep.table(M)
    pos = [md.index(r) for r in ("SmolLM2-135M step-240000", "SmolLM2-360M step-160000", "SmolLM2-135M step-480000")]
    assert pos == sorted(pos)  # rows in order of training tokens, the two series side by side
    for g in rep.GROUP_TITLE.values():
        assert g in md
    assert "Regime check failed" not in md
    rep.figure(M, tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 10_000
    # a config that contradicts its stage is reported
    def bad_path(mid):
        p = fake_path(mid)
        if mid == "smollm2_135m@step-1920000":
            (Path(p) / "config.json").write_text(json.dumps({"rope_theta": 100000, "max_position_embeddings": 8192}))
        return p

    monkeypatch.setattr(rep, "model_path", bad_path)
    M2 = rep.compile_metrics(root)
    assert M2["regime_mismatches"] == ["smollm2_135m@step-1920000: RoPE theta 100000, 8192 positions (intermediate)"]
    assert "Regime check failed" in rep.table(M2)


def test_x1_report_main_empty_root(tmp_path):
    """No outputs at all (before any X1 job): the builder still writes its three outputs, everything listed missing."""
    rep = _script("x1_smollm2_report")
    out = tmp_path / "rep"
    rep.main(["--root", str(tmp_path / "none"), "--out", str(out)])
    M = json.loads((out / "X1_smollm2_metrics.json").read_text())
    assert all(v == {} for v in M["paired_differences"].values())
    assert len(M["checkpoints"]) == len(CM.X1_GRID) + len(CM.X1_135M_GRID)
    assert M["series"]["smollm2_135m"]["gbs_tokens"] == 1_048_576 and M["meta"]["missing"]
    assert (out / "X1_smollm2_table.md").exists() and (out / "figures" / "X1_smollm2_tokens.png").exists()

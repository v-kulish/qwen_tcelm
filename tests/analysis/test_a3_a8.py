"""E1 analysis tests A3-A8 (TASK_P6_E1 §8.3). A3, A4 and A8 run a tiny random-init model of the production
architecture on the GPU; A8 also needs the probe sets (data/val on this machine)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tcelm.analysis import extract as X
from tcelm.analysis import formatting as F
from tcelm.analysis.core import velocities
from tcelm.analysis.probes import fit_linear

ROOT = Path(__file__).resolve().parents[2]
TINY = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=28", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tcelm.config import load_config, save_config

    d = tmp_path_factory.mktemp("tiny")
    save_config(load_config(str(ROOT / "configs/train/baseline.yaml"), TINY), d / "config.resolved.yaml")
    cfg = X.load_cfg(str(ROOT / "configs/e1.yaml"))
    cfg["models"]["tiny_init"] = {"init_seed": 0, "config": str(d / "config.resolved.yaml"), "check_fingerprint": False}
    cfg["cache_dir"] = str(d / "cache")
    return cfg, X.load_model(cfg, "tiny_init")


@pytest.mark.gpu
def test_a3_hooks_reproduce_logits_and_do_not_change_outputs(tiny):
    _, model = tiny
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(1, 49152, (4, 64), generator=g)
    ids = tok.reshape(-1).cuda()
    cu = torch.arange(0, 4 * 64 + 1, 64, dtype=torch.int32, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        plain = model(ids, cu, max_seqlen=64)
        hooked = model(ids, cu, max_seqlen=64, return_hidden_layers=list(range(29)))
        assert torch.equal(plain.hidden, hooked.hidden)
        h28 = hooked.hidden_layers[28]
        logits_hook = model.norm(h28).float() @ model.output_weight.float().T
        logits_model = hooked.hidden.float() @ model.output_weight.float().T
    rel = (logits_hook - logits_model).norm() / logits_model.norm()
    assert rel < 2e-2, float(rel)
    S = X.forward_states(model, tok)
    assert S.shape == (4, 64, 29, model.cfg.d_model) and S.dtype == torch.bfloat16


@pytest.mark.gpu
def test_a4_context_free_baseline_equals_position_zero(tiny):
    _, model = tiny
    b = X.r6_table(model)
    g = torch.Generator().manual_seed(1)
    tok = torch.randint(1, 49152, (100, 32), generator=g)
    S = X.forward_states(model, tok)[:, 0]  # position 0 of 100 random documents
    ref = b[tok[:, 0]].float()
    err = (S.float().cpu() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-6)
    assert float(err.max()) < 2e-2, float(err.max())


def test_a5_probe_pipeline():
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(20000, 64, device="cuda", generator=g)
    w = torch.randn(64, 10, device="cuda", generator=g)
    z = x @ w
    top2 = z.topk(2, dim=1).values
    keep = (top2[:, 0] - top2[:, 1]) > 1.0  # linearly separable with a margin
    x, y = x[keep][:8000], z[keep].argmax(1)[:8000]
    W, b = fit_linear(x[:6000], y[:6000], "ce", 1e-5, 10, iters=300)
    acc = float(((x[6000:] @ W + b).argmax(1) == y[6000:]).float().mean())
    assert acc > 0.98, acc
    perm = torch.randperm(6000, device="cuda", generator=g)
    W, b = fit_linear(x[:6000], y[:6000][perm], "ce", 1e-1, 10)
    ce = float(torch.nn.functional.cross_entropy(x[6000:] @ W + b, y[6000:]))
    p = torch.bincount(y[:6000], minlength=10).float() / 6000
    base = float(-(p[y[6000:]]).log().mean())
    assert abs(ce - base) / base < 0.05, (ce, base)


def test_a6_formatting_alignment():
    text = 'He said "hi". It ends.\nNext line.\nLast one.'
    ws = [w for w, _, _ in F.words(text)]
    pairs = F.align(ws, ws)
    assert len(pairs) == len(ws)
    d, first = F.edit_distance_of_words(pairs, ws, [""] * len(ws), ws, [""] * len(ws))
    assert first is None  # identity variant: no edit, nothing to measure (zero distance by construction)
    for v, expect_unmatched in (("V1", 0), ("V3", 0), ("V4", 0), ("V2", 1)):
        t2 = F.variant(text, v)
        w2 = [w for w, _, _ in F.words(t2)]
        pr = F.align(ws, w2)
        assert len(ws) - len(pr) == expect_unmatched, (v, ws, w2)
    assert F.variant("a\nb", "V1") == "a\n\nb" and F.variant("a. b", "V3") == "a.  b"
    assert F.variant("a\nb", "V4") == "a \nb " and F.variant('x "y" z', "V2") == "x “y” z"
    # word -> last token, with the real tokenizer
    from transformers import AutoTokenizer

    from tcelm.eval.export_hf import TOKENIZER

    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    ids, last, wl, gl = F.word_last_tokens("internationalization works.", tok)
    assert wl == ["internationalization", "works."] and last[-1] == len(ids) - 1 and last[0] < last[1]


def test_a7_velocity_bookkeeping():
    n, L, d = 3, 10, 4
    offsets = torch.arange(n, dtype=torch.float32)[:, None, None] * 1000.0  # each document its own constant
    S = offsets.expand(n, L, d).clone().to(torch.bfloat16)
    v = velocities(S)
    assert v.shape == (n, L - 1, d) and float(v.abs().max()) == 0.0  # nothing leaks across document starts
    ramp = torch.arange(L, dtype=torch.float32)[None, :, None].expand(n, L, d)
    v = velocities(ramp)
    assert torch.equal(v, torch.ones(n, L - 1, d))  # v[:, i] = s_{i+1} - s_i, i.e. t = 1..L-1; t = 0 excluded
    t_of = np.tile(np.arange(1, L), n)
    assert t_of.min() == 1 and len(t_of) == n * (L - 1)


@pytest.mark.gpu
@pytest.mark.slow
def test_a8_determinism(tiny, tmp_path):
    from tcelm.analysis import core

    cfg, _ = tiny
    a = core.run(cfg, "tiny_init", max_docs=4, out=tmp_path / "a", keep_r6=False)
    b = core.run(cfg, "tiny_init", max_docs=4, out=tmp_path / "b", keep_r6=False)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("seconds", "provenance")}  # noqa: E731

    def close(x, y):  # identical structure; numbers equal, or within 1e-6 relative (FP reduction order)
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
        if isinstance(x, list):
            return len(x) == len(y) and all(close(u, w) for u, w in zip(x, y))
        if isinstance(x, float) and isinstance(y, float):
            return x == y or (np.isnan(x) and np.isnan(y)) or abs(x - y) <= 1e-6 * max(abs(x), abs(y), 1e-9)
        return x == y

    ja, jb = json.loads(json.dumps(strip(a))), json.loads(json.dumps(strip(b)))
    assert close(ja, jb)

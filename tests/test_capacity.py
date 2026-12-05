"""Capacity checks C-1 / C-2 (tcelm.analysis.capacity; docs/prereg/A_track.md, amendment of 2026-12-05 20:51), CPU
tests on tiny models: the prefix-cached forward against the full forward (with and without the context register, the
register below / at / above the cached layer), mean ablation of a unit whose output is constant (zero values) changes
nothing, the reference mean is o_proj's input averaged, mean ablation and the C-2 substitutions against naive
implementations patched into the model's own forward, the uniform / EMA averages against naive loops (document resets,
GQA mapping, and the attention kernel itself with q = 0), the readout rules on synthetic costs, and the stage runner and
report end to end on synthetic outputs."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tcelm.analysis import capacity as C
from tcelm.config import load_config
from tcelm.model import kernels as K
from tcelm.model.model import TCELM, set_compile

ROOT = Path(__file__).resolve().parents[1]
# 8 layers -> attention at 4 and 8 (1-based); 8 query heads on 2 KV heads (4 per group, as TCELM)
TINY = ["model.d_model=64", "model.ffn_dim=128", "model.n_layers=8", "model.n_heads=8", "model.n_kv_heads=2",
        "model.head_dim=16", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=16",
        "model.dn_head_v_dim=16", "model.dn_backend=naive", "model.conv_backend=torch",
        "model.gated_norm_backend=torch", "model.attn_backend=sdpa"]
VOCAB = 49152


def tiny(register: int | None = None, seed: int = 0):
    """A tiny model with trained-looking scales (output projections x 8, so attention matters) and, if asked, a
    context register reading layer `register`'s output with non-zero W_out and a varying gate."""
    set_compile(False)
    over = TINY + (["model.context_register.enabled=true", f"model.context_register.read_layer={register}"]
                   if register is not None else [])
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), over)
    torch.manual_seed(seed)
    m = TCELM(cfg.model, init_seed=seed).eval()
    g = torch.Generator().manual_seed(seed + 7)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight")):
                p.mul_(8.0)
        if m.ctx_register is not None:
            m.ctx_register.w_out.weight.copy_(torch.randn(m.ctx_register.w_out.weight.shape, generator=g) * 0.3)
            m.ctx_register.gate.weight.copy_(torch.randn(m.ctx_register.gate.weight.shape, generator=g) * 0.3)
    return m


def docs_of(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(1, 2000, L).astype(np.int64) for L in lengths]


DOCS = docs_of([9, 2, 37, 21, 50, 5, 30])
REF = docs_of([25, 3, 40, 12], seed=1)
TB = np.random.default_rng(5).integers(0, 6, VOCAB)  # synthetic token bytes (zeros included, like EOS)
TB[0] = 0


def full_nll_per_doc(m, docs, patch=None):
    """Per-document per-bin NLL sums from the model's own forward (optionally with a patch active)."""
    b = C.batch_arrays(docs, 0, len(docs))
    ids, cu = torch.from_numpy(b["ids"]), torch.tensor(b["cu"], dtype=torch.int32)
    with torch.no_grad():
        h = m(ids, cu, max_seqlen=b["max_seqlen"]).hidden
    v = C.token_nll(m, h, torch.from_numpy(b["labels"]))
    out = np.zeros((len(docs), 4))
    mk = b["valid"]
    np.add.at(out, (b["doc"][mk], b["bin"][mk]), v[mk])
    return out


# ------------------------------------------------------------------------------------------------ documents
@pytest.mark.data
def test_documents_are_s_c_windows_truncated():
    """Ids, targets, positions, bins and bytes equal S-c's expressions (tcelm.analysis.doc_bpb.per_doc_bpb) on the
    first window at T = 2,048, on real validation documents (incl. ones longer than 2,048 tokens)."""
    from tcelm.analysis.doc_bpb import BINS
    from tcelm.data.loader import ValStream
    from tcelm.eval.run import _doc_windows

    vdir = ROOT / "data/val"
    if not (vdir / "val_web_raw.bin").exists():
        pytest.skip("no validation data")
    vs = ValStream(vdir, "val_web_raw")
    starts = np.concatenate([vs.doc_starts, [vs.n_tokens]])
    batch = [w for w in _doc_windows(vs, 2048, 120) if w[1] == starts[w[0]]][100:120]  # first windows, docs 100-119
    assert any(e - s == 2048 for _, s, e in batch)
    ids = np.concatenate([vs.read(s, e - s).astype(np.int64) for _, s, e in batch])
    lab = np.concatenate([np.append(vs.read(s + 1, e - s - 1).astype(np.int64), -100) for _, s, e in batch])
    pos = np.concatenate([np.arange(s - starts[d] + 1, e - starts[d] + 1) for d, s, e in batch])
    docs, idx = C.first_windows(vdir, "val_web_raw", 100, 120)
    assert idx.tolist() == list(range(100, 120))
    b = C.batch_arrays(docs, 0, len(docs))
    assert np.array_equal(b["ids"], ids) and np.array_equal(b["labels"], lab)
    m = lab != -100
    assert np.array_equal(b["bin"][m], (np.searchsorted(BINS, pos, side="right") - 1)[m])
    dd = np.concatenate([np.full(e - s, d) for d, s, e in batch])
    assert np.array_equal(b["doc"] + 100, dd)


# ------------------------------------------------------------------------------------------------ prefix cache
@pytest.mark.parametrize("register", [None, 3, 5])
def test_prefix_cached_forward_equals_full_forward(register):
    """register 5: written at layer 6's input, between the attention layers 4 and 8 (recomputed for layer 4, cached for
    layer 8); register 3: written at the input of attention layer 4 itself (in its cached input)."""
    m = tiny(register)
    b = C.batch_arrays(DOCS, 0, len(DOCS))
    n = len(b["ids"])
    ids, cu = torch.from_numpy(b["ids"]), torch.tensor(b["cu"], dtype=torch.int32)
    with torch.no_grad():
        full = m(ids, cu, max_seqlen=b["max_seqlen"]).hidden
        ctx = m.make_context(cu, n, None, b["max_seqlen"])
        h, cache = C.forward_cached(m, ids, ctx, [L - 1 for L in C.attn_layers(m)])
        assert C.attn_layers(m) == [4, 8]
        assert torch.equal(h, full)
        logits_full = full @ m.output_weight.t()
        for L in C.attn_layers(m):
            parts = C.LayerParts(m.layers[L - 1], cache[L - 1], ctx)
            ident = C.Cond("id", L, "identity")
            for k in (1, 2, 3):  # also stacked as k copies of the batch (the conditions' batching)
                ck = C.tiled_context(m, cu, n, k, b["max_seqlen"])
                x, p = parts.finish([parts.o_for(ident, None)] * k, ck)
                hk = C.run_suffix(m, x, p, ck, L)
                for i in range(k):
                    if k == 1:
                        assert torch.equal(hk, full)
                    assert torch.allclose(hk[i * n:(i + 1) * n] @ m.output_weight.t(), logits_full, atol=1e-5, rtol=1e-5)
    if register == 5:  # the test is sensitive: skipping the register's recomputation for layer 4 changes the output
        orig = C._reg_at
        C._reg_at = lambda model: -1
        try:
            with torch.no_grad():
                parts = C.LayerParts(m.layers[3], cache[3], ctx)
                x, p = parts.finish([parts.o_for(C.Cond("id", 4, "identity"), None)], ctx)
                wrong = C.run_suffix(m, x, p, ctx, 4)
        finally:
            C._reg_at = orig
        assert (wrong - full).abs().max() > 1e-3


# ------------------------------------------------------------------------------------------------ mean ablation
def test_reference_mean_is_o_proj_input_mean_and_matches_layer_parts():
    m = tiny(5)
    means, cnt = C.reference_means(m, REF, 10 ** 6)
    assert cnt == sum(len(d) for d in REF)
    # independent: o from LayerParts on the cached inputs (the code path the conditions use), averaged
    b = C.batch_arrays(REF, 0, len(REF))
    ids, cu = torch.from_numpy(b["ids"]), torch.tensor(b["cu"], dtype=torch.int32)
    with torch.no_grad():
        ctx = m.make_context(cu, len(ids), None, b["max_seqlen"])
        _, cache = C.forward_cached(m, ids, ctx, [3, 7])
        for L in (4, 8):
            o = C.LayerParts(m.layers[L - 1], cache[L - 1], ctx).o_intact()
            assert torch.allclose(o.double().mean(0).reshape(8, 16), means[L], atol=1e-6)


def test_mean_ablation_of_a_constant_unit_changes_nothing():
    """Zero value projection for KV head 0 at layer 4: query heads 0-3 (its GQA group) output exactly 0 at every
    position, so their reference mean is 0 and replacing their output with it changes nothing; heads 4-7 do change."""
    m = tiny(5)
    with torch.no_grad():
        m.layers[3].self_attn.v_proj.weight[:16].zero_()
    means, _ = C.reference_means(m, REF, 10 ** 6)
    assert float(means[4][:4].abs().max()) == 0.0 and float(means[4][4:].abs().max()) > 0
    conds = [C.Cond(f"h{h}", 4, "abl_head", head=h, head_docs_only=True) for h in range(8)]
    r = C.evaluate_set(m, DOCS, REF, conds, n_head_docs=len(DOCS), batch_tokens=60, call_tokens=200, tb=TB,
                       log=lambda *a, **k: None)
    for h in range(4):  # FP32 noise of the stacked copies (~1e-8 relative) only; an ablation that matters moves > 0.1
        assert np.allclose(r["nll"][f"h{h}"], r["nll"]["intact"], atol=2e-5, rtol=0), h
    for h in range(4, 8):
        assert np.abs(r["nll"][f"h{h}"] - r["nll"]["intact"]).max() > 1e-2, h
    # a whole layer whose output is constant: the layer-level ablation changes nothing either
    with torch.no_grad():
        m.layers[7].self_attn.v_proj.weight.zero_()
    r = C.evaluate_set(m, DOCS, REF, [C.Cond("abl8", 8, "abl_layer")], 0, 60, 200, TB, log=lambda *a, **k: None)
    assert np.allclose(r["nll"]["abl8"], r["nll"]["intact"], atol=2e-5, rtol=0)


def test_mean_ablation_matches_a_hook_on_o_proj():
    """The prefix-cached ablation equals the model's own forward with o_proj's input slice replaced by the mean."""
    m = tiny(5)
    means, _ = C.reference_means(m, REF, 10 ** 6)
    conds = [C.Cond("L4", 4, "abl_layer"), C.Cond("L8", 8, "abl_layer"), C.Cond("L4h5", 4, "abl_head", head=5),
             C.Cond("L8h0", 8, "abl_head", head=0)]
    r = C.evaluate_set(m, DOCS, REF, conds, 0, batch_tokens=70, call_tokens=150, tb=TB, log=lambda *a, **k: None)
    for c in conds:
        def hook(mod, args, _c=c):
            o = args[0].clone()
            mu = means[_c.layer].float()
            if _c.kind == "abl_layer":
                o[:] = mu.reshape(1, -1)
            else:
                o[:, _c.head * 16:(_c.head + 1) * 16] = mu[_c.head]
            return (o,)
        hd = m.layers[c.layer - 1].self_attn.o_proj.register_forward_pre_hook(hook)
        try:
            ref = full_nll_per_doc(m, DOCS)
        finally:
            hd.remove()
        assert np.allclose(r["nll"][c.name], ref, atol=1e-5, rtol=1e-6), c.name
        assert np.abs(ref - r["nll"]["intact"]).max() > 1e-4  # the condition does something
    assert np.allclose(r["nll"]["intact"], full_nll_per_doc(m, DOCS), atol=1e-6)


# ------------------------------------------------------------------------------------------------ C-2 averages
def naive_average(v, cu, half_life):
    out = torch.zeros(v.shape, dtype=torch.float64)
    v = v.double()
    cu = cu.tolist()
    for s, e in zip(cu[:-1], cu[1:]):
        for t in range(s, e):
            if half_life is None:
                out[t] = v[s:t + 1].mean(0)
            else:
                g = 2.0 ** (-1.0 / half_life)
                out[t] = v[t] if t == s else g * out[t - 1] + (1 - g) * v[t]
    return out


@pytest.mark.parametrize("half_life", [None, 16, 64, 256])
def test_causal_average_matches_naive_loop(half_life):
    torch.manual_seed(0)
    lens = [1, 2, 70, 5, 300, 1, 4500, 33]  # resets, single tokens, several linear_scan chunk levels
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32)
    v = torch.randn(int(cu[-1]), 2, 8) * 3 + 1
    got = C.causal_average(v, cu, half_life)
    ref = naive_average(v, cu, half_life)
    assert got.dtype == torch.float32 and got.shape == v.shape
    assert torch.allclose(got.double(), ref, atol=2e-5, rtol=1e-5)
    starts = cu[:-1].long()
    assert torch.allclose(got[starts], v[starts])  # m = v at every document start
    with torch.autocast("cpu", dtype=torch.bfloat16):  # the stages call it under autocast: still FP32 / FP64 inside
        got_ac = C.causal_average(v, cu, half_life)
    assert torch.allclose(got_ac.double(), ref, atol=2e-5, rtol=1e-5)


def test_gqa_mapping_matches_the_attention_kernel():
    """Query head h reads KV head h // (H / KV); with q = 0 the attention kernel's softmax is uniform over s <= t, so
    it computes exactly the uniform substitution (expanded over each KV head's query heads)."""
    torch.manual_seed(1)
    H, KV, D = 8, 2, 16
    a = torch.randn(10, KV, D)
    e = C.expand_gqa(a, H)
    for h in range(H):
        assert torch.equal(e[:, h], a[:, h // (H // KV)])
    cu = torch.tensor([0, 1, 13, 40, 41, 77], dtype=torch.int32)
    n = int(cu[-1])
    k, v = torch.randn(n, KV, D), torch.randn(n, KV, D)
    o = K.attn_sdpa_segments(torch.zeros(n, H, D), k, v, cu, 36, D ** -0.5)
    assert torch.allclose(o, C.expand_gqa(C.causal_average(v, cu, None), H), atol=1e-5)
    o2 = K.attn_sdpa_math_segments(torch.zeros(n, H, D), k, v, cu, 36, D ** -0.5)
    assert torch.allclose(o2, o, atol=1e-6)


@pytest.mark.parametrize("variant", C.VARIANTS)
def test_substitution_matches_a_patched_attention(variant):
    """The prefix-cached substitution equals the model's own forward with attn_fn replaced by the naive average of v
    (repeated per GQA group with an explicit loop), at both attention layers, with the register recomputed."""
    name, hl = variant
    m = tiny(5)
    conds = [C.Cond(f"L{L}", L, "sub", half_life=hl) for L in (4, 8)]
    r = C.evaluate_set(m, DOCS, REF, conds, 0, batch_tokens=70, call_tokens=150, tb=TB, log=lambda *a, **k: None)

    def naive_fn(q, k, v, cu, max_seqlen, scale):
        avg = naive_average(v, cu, hl).to(v.dtype)
        H, KV = q.shape[1], v.shape[1]
        return torch.stack([avg[:, h // (H // KV)] for h in range(H)], 1)

    for c in conds:
        a = m.layers[c.layer - 1].self_attn
        orig, a.attn_fn = a.attn_fn, naive_fn
        try:
            ref = full_nll_per_doc(m, DOCS)
        finally:
            a.attn_fn = orig
        assert np.allclose(r["nll"][c.name], ref, atol=1e-5, rtol=1e-6), (name, c.layer)
        assert np.abs(ref - r["nll"]["intact"]).max() > 1e-4


# ------------------------------------------------------------------------------------------------ readout rules
SEEDS = C.SEEDS
LAY = C.FREED_LAYERS


def c1_costs(h4, seed_rows):
    """h4[set][layer]; seed_rows[k][set][layer] for the 5 seeds."""
    out = {C.H4: h4}
    for k, s in enumerate(SEEDS):
        out[s] = seed_rows[k]
    return out


def _uniform(val):
    return {s: {L: val for L in LAY} for s in C.SETS}


def _seeds(lo=0.010, step=0.001):
    return [_uniform(lo + k * step) for k in range(5)]  # min 0.010, max 0.014 at every layer


def test_c1_readout_rules():
    seeds = _seeds()
    # within at every layer (boundaries inclusive) -> not freed
    h4 = _uniform(0.012)
    h4["val_fwe_clean"][16], h4["val_web_raw"][28] = 0.010, 0.014
    assert C.c1_readout(c1_costs(h4, seeds))["verdict"] == "not freed"
    # below the min on both sets at 2 layers -> freed (whatever the other layers do)
    h4 = _uniform(0.020)
    for s in C.SETS:
        h4[s][20], h4[s][28] = 0.009, 0.005
    r = C.c1_readout(c1_costs(h4, seeds))
    assert r["verdict"] == "freed" and r["n_layers_below_min_both"] == 2
    # below on both sets at one layer only -> mixed
    h4 = _uniform(0.012)
    for s in C.SETS:
        h4[s][24] = 0.009
    assert C.c1_readout(c1_costs(h4, seeds))["verdict"] == "mixed"
    # below at two layers but on one set only -> those layers do not count -> mixed
    h4 = _uniform(0.012)
    h4["val_fwe_clean"][16] = h4["val_fwe_clean"][20] = 0.009
    r = C.c1_readout(c1_costs(h4, seeds))
    assert r["verdict"] == "mixed" and r["n_layers_below_min_both"] == 0
    # equal to the min is not below it
    h4 = _uniform(0.010)
    assert C.c1_readout(c1_costs(h4, seeds))["verdict"] == "not freed"
    # above the max at one layer -> mixed
    h4 = _uniform(0.012)
    h4["val_web_raw"][16] = 0.0141
    assert C.c1_readout(c1_costs(h4, seeds))["verdict"] == "mixed"
    # layers outside {16, 20, 24, 28} are ignored
    h4 = _uniform(0.012)
    for s in C.SETS:
        h4[s][4] = h4[s][8] = 0.0
    assert C.c1_readout(c1_costs(h4, seeds))["verdict"] == "not freed"
    # a missing seed -> pending
    costs = c1_costs(_uniform(0.012), seeds)
    del costs["s3_2.5B_d"]["val_web_raw"][24]
    r = C.c1_readout(costs)
    assert r["verdict"] == "pending" and r["missing"] == ["s3_2.5B_d val_web_raw L24"]


def test_averaging_share_and_c2_readout():
    sh = C.averaging_share({"uniform": 0.010, "ema16": 0.004, "ema64": 0.002, "ema256": 0.003}, 0.010)
    assert sh["best_variant"] == "ema64" and abs(sh["share"] - 0.8) < 1e-12 and not sh["unstable"]
    assert C.averaging_share({"uniform": 0.0001}, 0.0005)["unstable"]          # ablation cost < 0.001: unstable
    assert C.averaging_share({"uniform": 0.0001}, 0.001)["unstable"] is False
    assert np.isnan(C.averaging_share({"uniform": 0.0001}, 0.0)["share"])
    neg = C.averaging_share({"uniform": 0.0002}, -0.0004)                     # computed literally, marked unstable
    assert abs(neg["share"] - 1.5) < 1e-12 and neg["unstable"]

    def shares(val, unstable=False):
        return {s: {L: {"share": val, "unstable": unstable} for L in (4, 8)} for s in C.SETS}

    good = {"s0_2.5B_d": shares(0.75), "s0_10B_d": shares(0.9, unstable=True), C.H4: shares(0.0)}
    r = C.c2_readout(good, [4, 8])
    assert r["averaging_layers"] == [4, 8] and r["layers"][4]["any_unstable"]  # unstable still counts; H4 not in rule
    bad = json.loads(json.dumps(good))
    bad = {m: {s: {int(L): v for L, v in d.items()} for s, d in x.items()} for m, x in bad.items()}
    bad["s0_10B_d"]["val_web_raw"][8]["share"] = 0.7499
    r = C.c2_readout(bad, [4, 8])
    assert r["averaging_layers"] == [4] and r["layers"][8]["averaging"] is False
    bad["s0_2.5B_d"]["val_fwe_clean"][4]["share"] = float("nan")
    assert C.c2_readout(bad, [4, 8])["averaging_layers"] == []
    del bad["s0_10B_d"]["val_fwe_clean"][4]
    r = C.c2_readout(bad, [4, 8])
    assert r["layers"][4]["averaging"] is None and r["pending_layers"] == [4]


# ------------------------------------------------------------------------------------------------ end to end
def _sets():
    return {s: (docs_of([9, 30, 2, 41, 17], seed=k), np.arange(5), docs_of([20, 7, 33], seed=10 + k),
                np.arange(500, 503)) for k, s in enumerate(C.SETS)}


def test_stage_runner_writes_outputs_and_skips(tmp_path):
    m = tiny(5)
    kw = dict(n_docs=5, n_head_docs=3, batch_tokens=50, call_tokens=120, out_root=tmp_path, model=m, sets=_sets(),
              tb=TB)
    written = C.run("a1_h4_2.5B_d", ["c1", "c1_heads", "c2"], **kw)
    assert [p.name for p in written] == ["c1.json", "c1_heads.json", "c2.json"]
    c1 = json.loads((tmp_path / "a1_h4_2.5B_d/c1.json").read_text())
    co = c1["sets"]["val_fwe_clean"]["conditions"]
    assert set(co) == {"abl_L4", "abl_L8", "check_identity_L8"}
    assert abs(co["check_identity_L8"]["cost"]) < 1e-6  # stacked unmodified suffix == intact
    assert co["abl_L4"]["ci95"][0] <= co["abl_L4"]["cost"] <= co["abl_L4"]["ci95"][1]
    assert c1["sets"]["val_web_raw"]["n_docs"] == 5 and "provenance" in c1 and "memory" in c1
    hd = json.loads((tmp_path / "a1_h4_2.5B_d/c1_heads.json").read_text())
    assert hd["sets"]["val_fwe_clean"]["n_docs"] == 3 and len(hd["sets"]["val_fwe_clean"]["conditions"]) == 16
    assert len(hd["layers"]["val_fwe_clean"]["4"]["heads_sorted"]) == 8
    z = np.load(tmp_path / "a1_h4_2.5B_d/c1_heads_per_doc.npz")
    assert z["val_fwe_clean__abl_L4_h0"].shape == (3, 4) and z["val_fwe_clean__intact"].shape == (3, 4)
    c2 = json.loads((tmp_path / "a1_h4_2.5B_d/c2.json").read_text())
    assert len(c2["sets"]["val_web_raw"]["conditions"]) == 8 and "share" not in c2["layers"]["val_web_raw"]["4"]
    # the head-level costs equal a separate run of the same conditions (paired documents, same intact)
    z1 = np.load(tmp_path / "a1_h4_2.5B_d/c1_per_doc.npz")
    assert np.array_equal(z1["val_fwe_clean__intact"][:3], z["val_fwe_clean__intact"])
    assert C.run("a1_h4_2.5B_d", ["c1", "c1_heads", "c2"], **kw) == []  # skipped
    # s0_10B_d: c2 carries its own layer ablation and the averaging share
    C.run("s0_10B_d", ["c2"], **kw)
    c2b = json.loads((tmp_path / "s0_10B_d/c2.json").read_text())
    assert "abl_L8" in c2b["sets"]["val_fwe_clean"]["conditions"]
    assert "share" in c2b["layers"]["val_fwe_clean"]["8"]


def test_report_on_partial_outputs(tmp_path):
    m = tiny(None)
    kw = dict(n_docs=5, n_head_docs=3, batch_tokens=50, call_tokens=120, out_root=tmp_path / "cache", model=m,
              sets=_sets(), tb=TB)
    C.run("s0_2.5B_d", ["c1", "c2"], **kw)
    C.run("s1_2.5B_d", ["c1_heads"], **kw)
    spec = importlib.util.spec_from_file_location("capacity_report", ROOT / "scripts/capacity_report.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    out = tmp_path / "rep"
    rep.main(["--cache", str(tmp_path / "cache"), "--out", str(out)])
    md = (out / "capacity_checks.md").read_text()
    assert "pending" in md.lower() and "a1_h4_2.5B_d" in md and "c1 s3_2.5B_d" in md
    assert (out / "capacity_c1.png").exists() and (out / "capacity_c2.png").exists()


@pytest.mark.gpu
def test_prefix_cached_forward_cuda_bf16():
    """On CUDA with the production kernels (FlashAttention varlen, fla) under BF16 autocast: the cached intact forward
    is the model's forward bitwise, and the unmodified suffix stacked k = 2 matches it."""
    set_compile(False)
    over = ["model.d_model=128", "model.ffn_dim=256", "model.n_layers=8", "model.n_heads=8", "model.n_kv_heads=2",
            "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
            "model.dn_head_v_dim=64", "model.context_register.enabled=true", "model.context_register.read_layer=5"]
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), over)
    torch.manual_seed(0)
    m = TCELM(cfg.model, init_seed=0).cuda().eval()
    with torch.no_grad():
        m.ctx_register.w_out.weight.normal_(0, 0.3)
    b = C.batch_arrays(DOCS, 0, len(DOCS))
    n = len(b["ids"])
    ids, cu = torch.from_numpy(b["ids"]).cuda(), torch.tensor(b["cu"], dtype=torch.int32, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        full = m(ids, cu, max_seqlen=b["max_seqlen"]).hidden
        ctx = m.make_context(cu, n, None, b["max_seqlen"])
        h, cache = C.forward_cached(m, ids, ctx, [3, 7])
        assert torch.equal(h, full)
        for L in (4, 8):
            parts = C.LayerParts(m.layers[L - 1], cache[L - 1], ctx)
            for k in (1, 2):
                ck = C.tiled_context(m, cu, n, k, b["max_seqlen"])
                x, p = parts.finish([parts.o_for(C.Cond("id", L, "identity"), None)] * k, ck)
                hk = C.run_suffix(m, x, p, ck, L)
                if k == 1:
                    assert torch.equal(hk, full)
                else:
                    assert torch.allclose(hk[n:].float(), full.float(), atol=2e-2, rtol=2e-2)

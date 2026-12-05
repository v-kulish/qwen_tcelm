"""A-track arm-specific measures (tcelm.analysis.a_track; docs/prereg/A_track.md §3, §5), CPU tests on tiny models:
the register's weight statistics per half-life group (from an export) and its FP32 decomposition against the module,
the gate statistics by position bin against a per-document reference, the attention mass at distance >= 128 against a
naive loop (and the captured probabilities against the attention output), X4 seeing the H6 constants, the protection
check on synthetic half-lives, and the report builder on synthetic stage outputs."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tcelm.analysis import a_track as A
from tcelm.config import ContextRegisterConfig, load_config, save_config
from tcelm.model.model import ContextRegister, TCELM, set_compile

ROOT = Path(__file__).resolve().parents[1]
TINY = ["model.d_model=128", "model.ffn_dim=256", "model.n_layers=4", "model.n_heads=2", "model.n_kv_heads=1",
        "model.head_dim=64", "model.dn_num_k_heads=8", "model.dn_num_v_heads=8", "model.dn_head_k_dim=16",
        "model.dn_head_v_dim=16", "model.dn_backend=naive", "model.conv_backend=torch",
        "model.gated_norm_backend=torch", "model.attn_backend=sdpa"]


def tiny_model(extra=(), seed=0):
    set_compile(False)
    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), TINY + list(extra))
    torch.manual_seed(seed)
    return TCELM(cfg.model, init_seed=seed).eval(), cfg


def register_model():
    m, cfg = tiny_model(["model.context_register.enabled=true", "model.context_register.read_layer=2"])
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():  # trained-looking register: non-zero W_out and a gate that varies
        m.ctx_register.w_out.weight.copy_(torch.randn(m.ctx_register.w_out.weight.shape, generator=g) * 0.05)
        m.ctx_register.gate.weight.copy_(torch.randn(m.ctx_register.gate.weight.shape, generator=g) * 0.3)
        m.ctx_register.gate.bias.fill_(-0.5)
    return m, cfg


# ------------------------------------------------------------------------------------------------ weights
def test_weight_stats_per_group_from_export(tmp_path):
    from tcelm.eval.export_hf import export_state_dict

    m, cfg = register_model()
    G, gd = 6, 64
    with torch.no_grad():  # group g's W_out block scaled by g + 1: the norms must follow exactly
        W = m.ctx_register.w_out.weight
        for g in range(G):
            W[:, g * gd:(g + 1) * gd] *= g + 1
    out = export_state_dict(cfg.model, {k: v.clone() for k, v in m.state_dict().items()}, tmp_path / "exp")
    save_config(cfg, str(tmp_path / "config.resolved.yaml"))
    e1 = {"models": {"tiny": {"export": str(out), "config": str(tmp_path / "config.resolved.yaml")}}}
    res, per_doc = A.stage_weights(e1, "tiny")
    assert per_doc is None and [gr["half_life"] for gr in res["groups"]] == [16, 32, 64, 128, 256, 512]
    Wo = m.ctx_register.w_out.weight.detach().to(torch.bfloat16).double()  # the export stores BF16 values
    Wi = m.ctx_register.w_in.weight.detach().to(torch.bfloat16).double()
    tot = float((Wo ** 2).sum())
    for g, gr in enumerate(res["groups"]):
        sl = slice(g * gd, (g + 1) * gd)
        assert gr["w_out_fro"] == pytest.approx(float(Wo[:, sl].norm()), rel=1e-9)
        assert gr["w_in_fro"] == pytest.approx(float(Wi[sl].norm()), rel=1e-9)
        assert gr["w_out_share_sq"] == pytest.approx(float((Wo[:, sl] ** 2).sum()) / tot, rel=1e-9)
        assert gr["end_to_end_spectral"] == pytest.approx(float(torch.linalg.matrix_norm(Wo[:, sl] @ Wi[sl], 2)), rel=1e-9)
        assert gr["gamma"] == pytest.approx(2 ** (-1 / gr["half_life"]))
    assert sum(gr["w_out_share_sq"] for gr in res["groups"]) == pytest.approx(1.0)
    ratios = [res["groups"][g]["w_out_fro"] / res["groups"][0]["w_out_fro"] for g in range(G)]
    assert ratios == pytest.approx([g + 1 for g in range(G)], rel=2e-2)  # BF16 rounding of the scaled blocks
    assert res["w_in_fro_expected_at_init"] == pytest.approx(0.02 * math.sqrt(64 * 128))
    assert res["gate"]["bias"] == pytest.approx(-0.5) and res["read_layer"] == 2


# ------------------------------------------------------------------------------------------------ register parts
@pytest.mark.parametrize("no_memory", [False, True])
def test_register_parts_reproduce_the_module(no_memory):
    torch.manual_seed(0)
    mod = ContextRegister(64, ContextRegisterConfig(enabled=True, no_memory=no_memory))
    mod.init(torch.Generator().manual_seed(1), 0.02)
    torch.nn.init.normal_(mod.w_out.weight, std=0.05)
    torch.nn.init.normal_(mod.gate.weight, std=0.3)
    x = torch.randn(300, 64) * 3
    cu = torch.tensor([0, 40, 41, 170, 300], dtype=torch.int32)
    p = A.register_parts(mod, x, cu, return_delta=True)
    assert torch.allclose(p["delta"], mod(x, cu), atol=1e-5, rtol=1e-5)  # the groups' writes sum to the module's write
    assert torch.allclose(p["group_proj"].sum(1), p["delta_sq"], rtol=1e-4, atol=1e-7)  # additive shares sum to 1
    assert torch.allclose(p["gate"], torch.sigmoid(mod.gate(F.rms_norm(x, (64,)))).reshape(-1), atol=1e-6)
    sl = slice(2 * 64, 3 * 64)  # one group by hand: |gate * W_out[:, g] m_g|, m_g from the module's own scan formula
    with torch.no_grad():
        r = mod.w_in(F.rms_norm(x, (64,)))[:, sl]
        gam, m, ref = float(mod.gammas[2]), torch.zeros(64), []
        for t in range(300):
            m = r[t] if t in (0, 40, 41, 170) else gam * m + (1 - gam) * r[t]
            ref.append((p["gate"][t] * (mod.w_out.weight[:, sl] @ m)).norm())
    assert torch.allclose(p["group_norm"][:, 2], torch.stack(ref), rtol=1e-4, atol=1e-6)


def test_positions_from_cu():
    pos, seg = A.positions(torch.tensor([0, 3, 5, 9], dtype=torch.int32), 9)
    assert pos.tolist() == [0, 1, 2, 0, 1, 0, 1, 2, 3] and seg.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2]


# ------------------------------------------------------------------------------------------------ gate statistics
def test_gate_stats_by_position_bin_against_per_document_reference():
    m, cfg = register_model()
    d = cfg.model.d_model
    g = torch.Generator().manual_seed(5)
    lens = [10, 40, 600, 150, 33, 520]
    seqs = [torch.randint(1, 49152, (n,), generator=g).numpy() for n in lens]
    Acc, gates, diff = A.register_stats(m, seqs, batch_tokens=700)  # several packed batches, one of a single document
    assert diff < 1e-5 and len(gates) == sum(lens)
    for i, (s, n) in enumerate(zip(seqs, lens)):
        ids = torch.from_numpy(s).long()
        with torch.no_grad():
            out = m(ids, torch.tensor([0, n], dtype=torch.int32), max_seqlen=n, return_hidden_layers=[2])
            gate = torch.sigmoid(m.ctx_register.gate(F.rms_norm(out.hidden_layers[2], (d,)))).reshape(-1).double()
        b = np.searchsorted(A.BINS, np.arange(n), side="right") - 1
        for k in range(len(A.BINS)):
            assert Acc["n"][i, k] == (b == k).sum()
            assert Acc["gate"][i, k] == pytest.approx(float(gate[torch.from_numpy(b == k)].sum()), rel=1e-5, abs=1e-6)
    S = A.summarize_register(Acc, gates, [16, 32, 64, 128, 256, 512], seed=0)
    assert S["tokens"] == sum(lens) and S["tokens_by_bin"]["[512, end)"] == (600 - 512) + (520 - 512)
    pooled = Acc["gate"].sum() / Acc["n"].sum()
    assert S["gate"]["mean"]["est"] == pytest.approx(pooled)
    assert sum(gr["additive_share"] for gr in S["groups"]) == pytest.approx(1.0, rel=1e-4)
    assert 0 < S["gate"]["quantiles"]["0.5"] < 1


# ------------------------------------------------------------------------------------------------ attention distance
def naive_far(P, far, qbins):
    H, L, _ = P.shape
    out = {k: torch.zeros(H, dtype=torch.float64) for k in ("far", "far_excl_sink", "sink", "mean_distance")}
    qb = {f"far_q{a}_{b}": torch.zeros(H, dtype=torch.float64) for a, b in qbins}
    for h in range(H):
        for t in range(far, L):
            fm = sum(float(P[h, t, s]) for s in range(0, t - far + 1))
            out["far"][h] += fm / (L - far)
            out["far_excl_sink"][h] += (fm - float(P[h, t, 0])) / (L - far)
            out["sink"][h] += float(P[h, t, 0]) / (L - far)
            out["mean_distance"][h] += sum(float(P[h, t, s]) * (t - s) for s in range(t + 1)) / (L - far)
        for a, b in qbins:
            qb[f"far_q{a}_{b}"][h] = np.mean([sum(float(P[h, t, s]) for s in range(0, t - far + 1)) for t in range(a, b)])
    return {**out, **qb}


def test_far_mass_matches_naive_loop():
    g = torch.Generator().manual_seed(0)
    H, L, far, qbins = 3, 70, 20, [(20, 45), (45, 70)]
    s = torch.randn(H, L, L, generator=g, dtype=torch.float64) * 2
    s[:, :, 0] += 2.0  # a sink, so excluding it matters
    P = torch.softmax(s.masked_fill(torch.ones(L, L, dtype=torch.bool).triu(1), float("-inf")), -1)
    got, ref = A.far_mass_stats(P, far, qbins), naive_far(P, far, qbins)
    assert set(got) == set(ref)
    for k in ref:
        assert torch.allclose(got[k].double(), ref[k], atol=1e-10), k
    U = torch.ones(1, L, L, dtype=torch.float64).tril()
    U = U / U.sum(-1, keepdim=True)  # uniform causal attention: the analytic reference
    assert float(A.far_mass_stats(U, far, [])["far"][0]) == pytest.approx(A.uniform_far(L, far))
    assert "far_q256_512" not in A.far_mass_stats(P)  # query bins beyond the document length are left out


def test_attention_distance_on_captured_probabilities():
    """End to end on a tiny model: the probabilities rebuilt from the captured q, k reproduce the attention output
    (o = P V), and attention_distance's per-document values equal the naive loop on those probabilities."""
    from tcelm.analysis.r1_truth import attn_probs, capture_attention

    m, cfg = tiny_model()
    B, L, far = 3, 150, 128
    toks = torch.randint(1, 49152, (B, L), generator=torch.Generator().manual_seed(1)).numpy()
    layers, arr = A.attention_distance(m, toks, batch_docs=2, far=far, qbins=[])
    assert layers == [4] and arr["far"].shape == (B, 1, cfg.model.n_heads)
    with capture_attention(m, keep_vo=True) as store:
        A.forward_docs(m, torch.from_numpy(toks))
    st = store[4]
    H, KV, D = st["H"], st["KV"], cfg.model.head_dim
    for b in range(B):
        P = attn_probs(st["q"], st["k"], H, KV, b * L, L, D ** -0.5)
        v = st["v"][b * L:(b + 1) * L].transpose(0, 1).repeat_interleave(H // KV, 0)  # [H, L, D]
        o = torch.einsum("hlm,hmd->hld", P, v)
        assert torch.allclose(o, st["o"][b * L:(b + 1) * L].transpose(0, 1), atol=1e-5)
        ref = naive_far(P.double(), far, [])
        for k in ("far", "far_excl_sink", "sink", "mean_distance"):
            assert np.allclose(arr[k][b, 0], ref[k].numpy(), atol=1e-5), k
    S = A.summarize_attention(layers, arr, seed=0, L=L, far=far)
    assert S["layers"]["4"]["far"]["head_mean"]["est"] == pytest.approx(float(arr["far"][:, 0].mean()))


# ------------------------------------------------------------------------------------------------ X4 and protection
def test_x4_sees_the_slow_head_constants():
    m, cfg = tiny_model(["model.slow_heads.enabled=true"])
    L = 140
    toks = torch.randint(1, 49152, (4, L), generator=torch.Generator().manual_seed(2)).numpy()
    acc = A.x4_collect(m, {"probe_id": (toks, np.arange(4))}, batch_docs=3)
    S = A.x4_summary(acc)["probe_id"]
    assert sorted(int(l) for l in S) == [1, 2, 3]  # the Gated DeltaNet layers
    tau = 256 / math.log(2)  # alpha = 2^(-1/256): timescale -1 / ln(alpha)
    for l, heads in S.items():
        for h in (6, 7):
            assert all(v == pytest.approx(tau, rel=1e-4) for v in heads[h]["alpha_timescale_quantiles"].values())
            assert heads[h]["beta_quantiles"]["0.9"] <= 0.1 + 1e-7
            assert heads[h]["decay_only_n_half_median_by_t0"]["16"] == L - 1 - 16 + 1  # censored: 256 > window
        for h in range(6):  # the free heads keep an input-dependent decay
            q = heads[h]["alpha_timescale_quantiles"]
            assert q["0.1"] < q["0.9"]
        a = acc[("probe_id", int(l))]
        for h in range(8):  # pooled median = X4's (retention.run) median over all writes at the three t0
            assert heads[h]["n_half_median"] == float(a["nh"][:, :, h].reshape(-1).double().median())
            assert heads[h]["n_half_median_by_t0"]["64"] == float(a["nh"][:, 1, h].double().median())
    p = A.protection_check(S, heads=(6, 7))
    assert p["n_layers"] == 3 and set(p["layers"]) == {"1", "2", "3"}


def synthetic_layers(spec: dict, n_heads=8):
    """spec {layer: {head: (pooled, (t16, t64, t128))}}; other heads get 5 tokens."""
    out = {}
    for l, hs in spec.items():
        rows = []
        for h in range(n_heads):
            pooled, by = hs.get(h, (5.0, (5.0, 5.0, 5.0)))
            rows.append({"n_half_median": pooled, "censored_share": 0.0,
                         "n_half_median_by_t0": {str(t): v for t, v in zip((16, 64, 128), by)}})
        out[str(l)] = rows
    return out


def test_protection_check_on_synthetic_half_lives():
    ok = (200.0, (180.0, 210.0, 190.0))
    held = A.protection_check(synthetic_layers({1: {6: ok, 7: ok}, 2: {6: (64.0, (64.0, 64.0, 64.0)), 7: ok}}))
    assert held["pass"] and held["pass_strict"] and held["verdict"] == "protection held" and held["readings_agree"]
    assert held["min_median_pooled"] == 64.0  # the threshold itself passes (>= 64)
    lay = synthetic_layers({1: {6: ok, 7: ok},
                            2: {6: ok, 7: (70.0, (90.0, 75.0, 50.0))},   # pooled passes, t0 = 128 fails
                            3: {6: (63.0, (80.0, 63.0, 40.0)), 7: ok},   # pooled fails
                            5: {6: ok, 7: ok}})
    p = A.protection_check(lay)
    assert [p["layers"][l]["pass"] for l in ("1", "2", "3", "5")] == [True, True, False, True]
    assert [p["layers"][l]["pass_strict"] for l in ("1", "2", "3", "5")] == [True, False, False, True]
    assert not p["pass"] and not p["pass_strict"] and p["verdict"] == "protection failed"
    assert p["failing_heads"] == [[3, 6]] and p["failing_heads_strict"] == [[2, 7], [3, 6]]
    assert p["n_layers_failing"] == 1 and p["n_layers_failing_strict"] == 2 and p["min_median_pooled"] == 63.0
    assert list(p["layers"]) == ["1", "2", "3", "5"]  # numeric layer order
    q = A.protection_check(synthetic_layers({1: {6: ok, 7: (70.0, (90.0, 75.0, 50.0))}}))
    assert q["pass"] and not q["pass_strict"] and not q["readings_agree"]  # flagged for an owner reading
    r = A.protection_check(synthetic_layers({1: {0: ok, 1: ok}}), heads=(0, 1))  # other constrained heads
    assert r["pass"] and r["heads"] == [0, 1]


# ------------------------------------------------------------------------------------------------ report builder
def _builder():
    spec = importlib.util.spec_from_file_location("a_track_report", ROOT / "scripts/a_track_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def test_report_builder_on_synthetic_outputs(tmp_path):
    R = _builder()
    e1, at, out = tmp_path / "e1", tmp_path / "at", tmp_path / "out"
    rng = np.random.default_rng(0)
    models = ["a1_h4_2.5B_d", "a2_h6_2.5B_d"] + R.SEEDS
    for i, m in enumerate(models):
        look = {k: {"from_state": 0.1, "from_running_mean": 0.05 + 0.001 * i, "from_state_and_mean": 0.12,
                    "increment_state_beyond_mean": 0.07 - 0.001 * i} for k in R.N7_K}
        _write(e1 / m / "two_timescale.json", {"layers": {str(l): {"variance_share_context": 0.1 + 0.01 * i,
                                                                   "lookahead_residual_R2": look} for l in range(4, 29, 4)}})
        curve = [1.0, 1.2, 0.5, 0.1, 0.08, 0.05, 0.01, 0.002, 0.001 + 0.0001 * i, 0.002]
        _write(e1 / m / "influence.json", {"distances": R.DIST,
                                           "sets": {"probe_id": {str(l): {"normalized_mean": curve} for l in range(1, 29)}}})
        if m in ("a1_h4_2.5B_d", "s0_2.5B_d"):  # per-document curves (run_stage influence_pt): paired differences
            np.savez(e1 / m / "influence_pt_per_doc.npz", layers=np.arange(1, 29), probe_id__docs=np.arange(5),
                     probe_id__curves=rng.uniform(0.01, 1, (5, 28, 3, 10)).astype(np.float32))
        heads = lambda l: [{"n_half_median": float(5 + h + (300 if (h >= 6 and m.startswith("a2")) else 0)),
                            "censored_share": 0.0, "decay_only_n_half_median": 256.0,
                            "n_half_median_by_t0": {"16": 300.0, "64": 290.0, "128": 280.0}} for h in range(8)]
        dn = [l for l in range(1, 29) if l % 4]
        _write(e1 / m / "retention.json", {"layers": {str(l): {"probe_id": heads(l)} for l in dn}})
        if m.startswith("a2"):
            lay = {str(l): heads(l) for l in dn}
            _write(at / m / "x4.json", {"layers": {"probe_id": lay},
                                        "protection": {"probe_id": A.protection_check(lay), "probe_ood": A.protection_check(lay)}})
        # attention: per-document arrays and the stage's own summary
        arr = {k: rng.uniform(0, 0.3, (6, 7, 8)).astype(np.float32) for k in ("far", "far_excl_sink", "sink", "mean_distance")}
        res = {"sets": {s: {"n_docs": 6, **A.summarize_attention(R.ATTN, arr, 0, 512)} for s in ("probe_id", "probe_ood")}}
        _write(at / m / "attn.json", res)
        np.savez(at / m / "attn_per_doc.npz", **{f"{s}__{k}": v for s in ("probe_id", "probe_ood") for k, v in arr.items()},
                 **{f"{s}__layers": np.asarray(R.ATTN) for s in ("probe_id", "probe_ood")})
    # H4 register outputs from the real summarizers
    Acc = {"n": np.full((4, 4), 10.0), "gate": np.full((4, 4), 4.0), "write_ratio": np.ones((4, 4)),
           "write_norm": np.ones((4, 4)), "group_norm": np.ones((4, 4, 6)), "group_proj": np.ones((4, 6)),
           "delta_sq": np.full(4, 6.0)}
    gate = {"sets": {s: A.summarize_register(Acc, rng.uniform(0, 1, 100), [16, 32, 64, 128, 256, 512], 0)
                     for s in ("probe_id", "val_fwe_clean")}}
    _write(at / "a1_h4_2.5B_d" / "gate.json", gate)
    sd = {"ctx_register.w_out.weight": torch.randn(1024, 384), "ctx_register.w_in.weight": torch.randn(384, 1024),
          "ctx_register.gate.weight": torch.randn(1, 1024), "ctx_register.gate.bias": torch.zeros(1)}
    _write(at / "a1_h4_2.5B_d" / "weights.json", A.register_weight_stats(sd, [16, 32, 64, 128, 256, 512], 64, 0.02))

    M4 = R.build("h4", "a1_h4_2.5B_d", e1, at, out / "h4")
    md = (out / "h4" / "a_track_measures.md").read_text()
    assert "Attention mass at distance ≥ 128" in md and "| 512 |" in md and "E1 X2" in md
    assert (out / "h4" / "a_track_h4_1.png").exists() and (out / "h4" / "a_track_h4_2.png").exists()
    assert M4["attn"]["probe_id"][4]["seeds"]["far"]["n"] == 5 and M4["attn"]["probe_id"][4]["paired_delta_vs_ref"]
    assert any("dynamics.json" in p for p in M4["pending"])  # E1 X2 not produced: listed, not fatal
    assert M4["x2_n7"]["arm"][20]["k"]["1"]["incr"] == pytest.approx(0.07)
    d, lo, hi = M4["x5"]["paired_vs_ref"][20]["mean_distance"]
    assert lo <= hi and "paired CI" in md and len(M4["x5"]["arm"][20]["mean_distance_ci"]) == 2
    assert "per_head" not in (out / "h4" / "a_track_measures.json").read_text()  # R1 isolation
    M6 = R.build("h6", "a2_h6_2.5B_d", e1, at, out / "h6")
    md6 = (out / "h6" / "a_track_measures.md").read_text()
    assert "PROTECTION HELD" in md6 and M6["protection"]["probe_id"]["pass"]
    assert M6["x4"]["arm_constrained"][1]["median_over_heads"] > 300 and len(M6["x4"]["baselines"]) == 5
    assert (out / "h6" / "a_track_h6_1.png").exists()
    js = json.loads((out / "h6" / "a_track_measures.json").read_text())
    assert "per_head" not in json.dumps(js)  # R1 isolation: per-layer summaries only


# ------------------------------------------------------------------------------------------------ CLI wiring
def test_stage_cli_end_to_end(tmp_path, monkeypatch, capsys):
    """`python -m tcelm.analysis.a_track <stage> <model>` for attn / gate / x4 on tiny CPU models and a small synthetic
    probe set: JSON, per-document files, provenance, and the skip on rerun (on the GPU only the forward differs:
    X.forward_states with BF16 autocast)."""
    from tcelm.analysis import extract as X

    reg, reg_cfg = register_model()
    slow, slow_cfg = tiny_model(["model.slow_heads.enabled=true"])
    save_config(reg_cfg, str(tmp_path / "reg.yaml"))
    save_config(slow_cfg, str(tmp_path / "slow.yaml"))
    cfg = {"e1_seed": 7, "cache_dir": str(tmp_path / "e1"), "data": {"val_dir": "unused"},
           "models": {"tiny_reg": {"init_seed": 0, "config": str(tmp_path / "reg.yaml")},
                      "tiny_slow": {"init_seed": 0, "config": str(tmp_path / "slow.yaml")}}}
    g = torch.Generator().manual_seed(4)
    L = 140
    ps = {"pid_tokens": torch.randint(1, 49152, (6, L), generator=g).numpy().astype(np.uint16),
          "pid_fit_eval": np.array(["fit", "eval", "eval", "fit", "eval", "fit"]),
          "ood_tokens": torch.randint(1, 49152, (3, L), generator=g).numpy().astype(np.uint16)}
    long = [torch.randint(1, 49152, (n,), generator=g).numpy() for n in (600, 90)]
    models = {"tiny_reg": reg, "tiny_slow": slow}
    monkeypatch.setattr(X, "load_cfg", lambda *a, **k: cfg)
    monkeypatch.setattr(X, "load_model", lambda c, m, device="cuda": models[m])
    monkeypatch.setattr(X, "probe_sets", lambda c, rebuild=False: ps)
    monkeypatch.setattr(A, "long_docs", lambda vd, name, n, mx: (long, np.arange(len(long))))
    monkeypatch.setattr(A, "ROOT", tmp_path / "at")
    monkeypatch.setattr(A, "X4_DOCS", {"probe_id": 4, "probe_ood": 2})
    for stage, m in (("attn", "tiny_reg"), ("gate", "tiny_reg"), ("x4", "tiny_slow")):
        A.main([stage, m])
        d = json.loads((tmp_path / "at" / m / f"{stage}.json").read_text())
        assert d["model"] == m and d["stage"] == stage and "git" in d["provenance"] and "peak_rss_gb" in d["memory"]
        z = np.load(tmp_path / "at" / m / d["per_doc_file"])
        if stage == "attn":
            assert d["sets"]["probe_id"]["n_docs"] == 3 and z["probe_id__far"].shape == (3, 1, 2)
            assert d["sets"]["probe_id"]["doc_index"] == [1, 2, 4]
        elif stage == "gate":
            assert set(d["sets"]) == {"probe_id", "probe_ood", "val_fwe_clean", "val_web_raw"}
            assert d["sets"]["val_web_raw"]["tokens_by_bin"]["[512, end)"] == 88
            assert d["sets"]["probe_id"]["gate"]["by_bin"]["[512, end)"] is None and d["half_lives"][-1] == 512
            assert z["val_web_raw__n"].shape == (2, 4)
        else:
            assert d["n_docs"] == {"probe_id": 4, "probe_ood": 2} and d["slow_heads"]["enabled"]
            assert set(d["protection"]) == {"probe_id", "probe_ood"} and d["protection"]["probe_id"]["n_layers"] == 3
            assert z["probe_id__L1__nh"].shape == (4, 3, 8)
    A.main(["x4", "tiny_slow"])
    assert "skip x4 tiny_slow" in capsys.readouterr().out

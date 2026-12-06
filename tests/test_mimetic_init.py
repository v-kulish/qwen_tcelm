"""Head-start screen S2 (HS-13; docs/headstart_S2_construction.md): mimetic attention initialization.
Off: the init code never runs and the model is bit-identical to the baseline. On: only the query half of q_proj, k_proj,
v_proj and o_proj of the gated-attention layers change (the gate half and every other tensor are bit-identical, own RNG
stream), the products have the constructed structure (W_Q,h W_K,g^T ~ (a1 Z + b1 I) P_g with one shared key per KV
group, W_V,g W_O,h ~ P'_g (a2 Z - b2 I)), the init is deterministic in the seed, and the step-0 loss / gradient norms at
tiny scale are reported against the baseline's."""
import math
from pathlib import Path

import pytest
import torch

from tcelm.config import load_config
from tcelm.model.model import TCELM

ROOT = Path(__file__).resolve().parents[1]
# GQA 4:1 with two KV groups, partial RoPE 0.25 (8 of 32 dims), two attention layers (4 and 8)
TINY = ["model.d_model=128", "model.ffn_dim=256", "model.n_layers=8", "model.n_heads=8", "model.n_kv_heads=2",
        "model.head_dim=32", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=32",
        "model.dn_head_v_dim=32", "model.dn_backend=naive", "model.conv_backend=torch",
        "model.gated_norm_backend=torch", "model.attn_backend=sdpa"]
ATTN_W = ("q_proj", "k_proj", "v_proj", "o_proj")


def _cfg(on: bool, extra=()):
    over = TINY + (["model.mimetic_attn.enabled=true"] if on else []) + list(extra)
    return load_config(str(ROOT / "configs/train/baseline.yaml"), over)


def _screen_cfg(on: bool):
    """The screen's own constants (configs/train/headstart/s2_mimetic.yaml) on the tiny shapes."""
    over = TINY + ([] if on else ["model.mimetic_attn.enabled=false"])
    return load_config(str(ROOT / "configs/train/headstart/s2_mimetic.yaml"), over)


def _attn_layers(m):
    return [(i, l.self_attn) for i, l in enumerate(m.layers) if l.layer_type == "full"]


def _factors(cfg, at):
    """Row-vector factors: W_Q,h (d x D), W_K,g, W_V,g (d x D), W_O,h (D x d)."""
    d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    wq = at.q_proj.weight.detach().view(H, 2 * D, d)
    Q = [wq[h, :D].T for h in range(H)]
    Kf = [at.k_proj.weight.detach()[g * D:(g + 1) * D].T for g in range(KV)]
    V = [at.v_proj.weight.detach()[g * D:(g + 1) * D].T for g in range(KV)]
    O = [at.o_proj.weight.detach()[:, h * D:(h + 1) * D].T for h in range(H)]
    return Q, Kf, V, O


def _corr_eye(M):
    return float(torch.trace(M) / (M.norm() * math.sqrt(M.shape[0])))


def test_off_is_bit_identical_and_never_runs(monkeypatch):
    base = TCELM(_cfg(False).model, init_seed=0)

    def _boom(self, gen):
        raise AssertionError("mimetic init ran while disabled")

    monkeypatch.setattr(TCELM, "_init_mimetic_attn", _boom)
    # disabled with non-default constants: still never executed, still bit-identical
    off = TCELM(_cfg(False, ["model.mimetic_attn.alpha1=0.1", "model.mimetic_attn.o_scale=3.0"]).model, init_seed=0)
    sb, so = base.state_dict(), off.state_dict()
    assert sb.keys() == so.keys() and all(torch.equal(sb[k], so[k]) for k in sb)
    with pytest.raises(AssertionError):
        TCELM(_cfg(True).model, init_seed=0)
    TCELM(_cfg(True).model, init_seed=None)  # no init seed (checkpoint / export loading): nothing is initialized


def test_only_attention_qkvo_change_gate_half_and_rest_identical():
    cfg = _cfg(True).model
    base, mim = TCELM(_cfg(False).model, init_seed=0), TCELM(cfg, init_seed=0)
    sb, sm = base.state_dict(), mim.state_dict()
    assert sb.keys() == sm.keys()
    D, H = cfg.head_dim, cfg.n_heads
    attn_idx = [i for i, _ in _attn_layers(mim)]
    changed = set()
    for k in sb:
        if not torch.equal(sb[k], sm[k]):
            changed.add(k)
    expect = {f"layers.{i}.self_attn.{w}.weight" for i in attn_idx for w in ATTN_W}
    assert changed == expect, changed ^ expect
    for i in attn_idx:
        qb = sb[f"layers.{i}.self_attn.q_proj.weight"].view(H, 2 * D, -1)
        qm = sm[f"layers.{i}.self_attn.q_proj.weight"].view(H, 2 * D, -1)
        assert torch.equal(qb[:, D:], qm[:, D:])          # gate half: the base init, bit-identical
        assert not torch.equal(qb[:, :D], qm[:, :D])      # query half rewritten
        for n in ("q_norm", "k_norm"):
            assert torch.equal(sm[f"layers.{i}.self_attn.{n}.weight"], torch.zeros(D))


def test_deterministic_in_the_seed():
    cfg = _cfg(True).model
    a, b, c = TCELM(cfg, init_seed=0), TCELM(cfg, init_seed=0), TCELM(cfg, init_seed=1)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not torch.equal(sa["layers.3.self_attn.k_proj.weight"], sc["layers.3.self_attn.k_proj.weight"])


def test_qk_structure_shared_key_and_identity():
    cfg = _cfg(True).model
    mc = cfg.mimetic_attn
    m = TCELM(cfg, init_seed=0)
    d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    r = H // KV
    s = cfg.init_std * math.sqrt(d)
    b1 = mc.beta1 / math.hypot(mc.alpha1, mc.beta1)
    base = TCELM(_cfg(False).model, init_seed=0)
    for (i, at), (_, at0) in zip(_attn_layers(m), _attn_layers(base)):
        Q, Kf, _, _ = _factors(cfg, at)
        Q0, K0, _, _ = _factors(cfg, at0)
        # keys: s x orthonormal columns; the two groups' subspaces are orthogonal (one joint QR)
        Kall = torch.cat(Kf, 1) / s
        assert torch.allclose(Kall.T @ Kall, torch.eye(KV * D), atol=1e-5)
        for h in range(H):
            g = h // r
            M = Q[h] @ Kf[g].T                                    # d x d bilinear form of the logits (before the norms)
            P = Kf[g] @ Kf[g].T / s ** 2
            assert torch.allclose(M @ P, M, atol=1e-6)            # M = (a1 Z + b1 I) P_g: on the group's key space
            # identity part: Q_h projected on the key subspace is b1 * s * O_g exactly in expectation; check the trace
            c = _corr_eye(M)
            assert abs(c - b1 * math.sqrt(D / d)) < 0.08, (i, h, c)   # max for rank D is sqrt(D / d)
            assert abs(_corr_eye(Q0[h] @ K0[g].T)) < 0.08             # baseline: no identity structure
            # scale: the query half keeps the baseline's per-coordinate scale (Frobenius norm within 10%)
            assert abs(float(Q[h].norm() / Q0[h].norm()) - 1) < 0.1
        # self-cosine of q and k (the QK-norm sees directions only): ~ b1 for random normalized inputs
        x = torch.randn(4000, d)
        x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        cos = [torch.nn.functional.cosine_similarity(x @ Q[h], x @ Kf[h // r], dim=-1).mean() for h in range(H)]
        assert abs(float(torch.stack(cos).mean()) - b1) < 0.05


def test_vo_structure_negative_identity():
    cfg = _cfg(True).model
    mc = cfg.mimetic_attn
    m = TCELM(cfg, init_seed=0)
    d, H, KV, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    r = H // KV
    b2 = mc.beta2 / math.hypot(mc.alpha2, mc.beta2)
    s = cfg.init_std * math.sqrt(d)
    s_o = cfg.init_std / math.sqrt(2 * cfg.n_layers) * math.sqrt(d)
    base = TCELM(_cfg(False).model, init_seed=0)
    for (i, at), (_, at0) in zip(_attn_layers(m), _attn_layers(base)):
        _, _, V, O = _factors(cfg, at)
        _, _, V0, O0 = _factors(cfg, at0)
        Vall = torch.cat(V, 1) / (mc.v_scale * s)
        assert torch.allclose(Vall.T @ Vall, torch.eye(KV * D), atol=1e-5)
        total = torch.zeros(d, d)
        for h in range(H):
            g = h // r
            M = V[g] @ O[h]                                        # d x d: x -> x W_V,g W_O,h
            P = V[g] @ V[g].T / (mc.v_scale * s) ** 2
            assert torch.allclose(P @ M, M, atol=1e-7)             # M = P'_g (a2 Z - b2 I)
            c = _corr_eye(M)
            assert abs(c + b2 * math.sqrt(D / d)) < 0.08, (i, h, c)
            assert abs(_corr_eye(V0[g] @ O0[h])) < 0.08
            assert abs(float(O[h].norm() / O0[h].norm()) - mc.o_scale) < 0.1 * mc.o_scale
            assert abs(float(O[h].norm() / (mc.o_scale * s_o * math.sqrt(D))) - 1) < 0.1
            total += M
        # the sum over heads (the composite at self-attention under a uniform gate) is negatively aligned with I
        assert _corr_eye(total) < -0.4, _corr_eye(total)
        assert abs(float(torch.cat(V, 1).norm() / torch.cat(V0, 1).norm()) - mc.v_scale) < 0.05 * mc.v_scale


def _grad_norms(m):
    sq = {}
    D = m.cfg.head_dim
    for n, p in m.named_parameters():
        if p.grad is None:
            continue
        if "self_attn" in n and any(w in n for w in ATTN_W):
            key = "attn_" + next(w for w in ATTN_W if w in n)
            if key == "attn_q_proj":
                gq = p.grad.view(m.cfg.n_heads, 2 * D, -1)
                sq["attn_q_query"] = sq.get("attn_q_query", 0.0) + float(gq[:, :D].pow(2).sum())
                sq["attn_q_gate"] = sq.get("attn_q_gate", 0.0) + float(gq[:, D:].pow(2).sum())
                continue
        else:
            key = ("embedding" if "embed" in n else "deltanet" if "linear_attn" in n else "mlp" if "mlp" in n
                   else "attn_other" if "self_attn" in n else "norms")
        sq[key] = sq.get(key, 0.0) + float(p.grad.pow(2).sum())
    return sum(sq.values()) ** 0.5, {k: v ** 0.5 for k, v in sq.items()}


@pytest.mark.skipif(not (ROOT / "data/train/doc_index.npy").exists(), reason="training data not present")
def test_step0_statistics_tiny(capsys):
    """Step-0 loss and gradient norms on 4 real training sequences of 256 tokens at tiny shapes: the baseline, the raw
    construction (v_scale = o_scale = 1) and the screen's constants (calibrated at full size, so not matched here).
    Informational (the 2% check is at full size, scripts/s2_step0_check.py): the loss must agree within 2%."""
    from tcelm.data.loader import SequenceSource, TokenStream

    mb = SequenceSource(TokenStream(ROOT / "data/train"), 256).collate([0, 1, 2, 3])
    arms = {"baseline": ["model.mimetic_attn.enabled=false"],
            "raw (v=o=1)": ["model.mimetic_attn.v_scale=1.0", "model.mimetic_attn.o_scale=1.0"],
            "screen consts": []}
    res = {}
    for name, extra in arms.items():
        cfg = load_config(str(ROOT / "configs/train/headstart/s2_mimetic.yaml"), TINY + extra)
        torch.manual_seed(0)
        m = TCELM(cfg.model, init_seed=0)
        out = m(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen, z_coef=cfg.train.z_loss)
        out.loss.backward()
        res[name] = (float(out.loss.detach()), *_grad_norms(m))
    lb, gb, grb = res["baseline"]
    with capsys.disabled():
        print()
        for name, (l, g, gr) in res.items():
            print(f"[S2 tiny step 0] {name:14s} loss {l:.5f} ({l / lb - 1:+.3%})  grad norm {g:.5f} "
                  f"({g / gb - 1:+.2%})  "
                  + " ".join(f"{k}={v:.4f}" for k, v in sorted(gr.items())))
    for name, (l, g, _) in res.items():
        assert math.isfinite(l) and math.isfinite(g)
        assert abs(l / lb - 1) < 0.02, name

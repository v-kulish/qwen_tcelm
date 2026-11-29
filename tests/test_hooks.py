"""Unit tests for the E2+ extension hooks (TASK section 10) and the chunked CE."""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import record
from tcelm.config import AuxLossSpec, LogitPriorConfig, ModelConfig
from tcelm.hooks.aux import AuxLoss, AuxLossRegistry, CoefSchedule
from tcelm.hooks.flops import accounting_report
from tcelm.hooks.targets import EMATarget, SelfTarget
from tcelm.model import kernels as K
from tcelm.model.loss import chunked_linear_ce
from tcelm.model.model import TCELM
from tcelm.train.optim import build_optimizer, param_groups, wsd_lr
from tcelm.config import TrainConfig


def _small(**kw):
    return ModelConfig(d_model=128, ffn_dim=256, n_layers=4, n_heads=2, n_kv_heads=1, head_dim=64,
                       dn_num_k_heads=2, dn_num_v_heads=2, dn_head_k_dim=32, dn_head_v_dim=32, vocab_size=512,
                       attn_backend="sdpa", dn_backend="naive", conv_backend="torch", gated_norm_backend="torch",
                       **kw)


def test_same_doc_mask():
    cu = torch.tensor([0, 3, 4, 8])
    m1 = K.same_doc(cu, 8, 1).tolist()
    assert m1 == [True, True, False, False, True, True, True, False]
    m2 = K.same_doc(cu, 8, 2).tolist()
    assert m2 == [True, False, False, False, True, True, False, False]
    assert K.same_doc(cu, 8, 0).all()
    pos = K.position_ids_from_cu(cu, 8).tolist()
    assert pos == [0, 1, 2, 0, 0, 1, 2, 3]


@pytest.mark.gpu
@pytest.mark.parametrize("bias", [False, True])
def test_chunked_ce_matches_reference(bias):
    torch.manual_seed(0)
    n, d, V = 1000, 64, 3000
    h = torch.randn(n, d, device="cuda", requires_grad=True)
    w = (torch.randn(V, d, device="cuda") * 0.1).requires_grad_()
    b = (torch.randn(V, device="cuda") * 0.5).requires_grad_() if bias else None
    lab = torch.randint(0, V, (n,), device="cuda")
    lab[::7] = -100
    zc = 1e-4
    loss, ce, z = chunked_linear_ce(h, w, lab, z_coef=zc, chunk=128, bias=b, compute_dtype=torch.float32)
    loss.backward()
    g = [t.grad.clone() for t in ([h, w] + ([b] if bias else []))]
    for t in [h, w] + ([b] if bias else []):
        t.grad = None
    logits = h @ w.t() + (b if bias else 0)
    valid = lab != -100
    lse = torch.logsumexp(logits[valid], -1)
    ref = F.cross_entropy(logits[valid], lab[valid]) + zc * lse.square().mean()
    ref.backward()
    gr = [t.grad for t in ([h, w] + ([b] if bias else []))]
    assert abs(loss.item() - ref.item()) < 1e-4
    for a, r in zip(g, gr):
        assert ((a - r).norm() / r.norm()).item() < 1e-4


def test_coef_schedule_and_registry():
    s = CoefSchedule(weight=0.5, warmup_steps=100, cap=0.3)
    assert s(0) == 0.0 and abs(s(50) - 0.25) < 1e-12 and s(1000) == 0.3

    class L2(AuxLoss):
        name = "l2"
        hidden_layers = (2,)

        def __init__(self, model_cfg=None, scale=1.0):
            super().__init__()
            self.proj = nn.Linear(model_cfg.d_model, 8, bias=False)
            self.scale = scale

        def forward(self, out, batch, step):
            return self.scale * self.proj(out.hidden_layers[2]).pow(2).mean()

    import sys
    sys.modules[__name__].L2 = L2
    mc = _small()
    reg = AuxLossRegistry([AuxLossSpec(name="l2", module=f"{__name__}:L2", weight=0.1, warmup_steps=10)], mc)
    assert len(reg) == 1 and reg.hidden_layers == [2]
    model = TCELM(mc, init_seed=0)
    ids = torch.randint(0, 512, (40,))
    cu = torch.tensor([0, 25, 40])
    out = model(ids, cu, labels=ids.roll(-1), return_hidden_layers=reg.hidden_layers)
    total, parts = reg.compute(out, None, step=5)
    assert abs(parts["l2"][1] - 0.05) < 1e-12
    assert torch.allclose(total, 0.05 * parts["l2"][0])
    dash = AuxLossRegistry.grad_dashboard(out.loss, parts, [p for p in model.parameters()])
    assert dash["ce_grad_norm"] > 0 and "l2_grad_ratio_to_ce" in dash
    # empty registry for the baseline
    assert len(AuxLossRegistry([], mc)) == 0 and AuxLossRegistry([], mc).compute(out, None, 0)[0] is None
    rep = accounting_report(model, 64, reg)
    assert rep["aux_params"] == 128 * 8 and rep["train_flops_per_token_aux"] > 0


def test_targets_self_and_ema(tmp_path):
    mc = _small()
    model = TCELM(mc, init_seed=0)
    hs = {3: torch.randn(5, 128, requires_grad=True)}
    t = SelfTarget().get(hs, 0)
    assert not t[3].requires_grad and torch.equal(t[3], hs[3])

    ema = EMATarget(model, decay=0.9, prefixes=["layers"])
    # excluded from the model's parameters and hence from the optimizer / weight decay
    n_model = sum(1 for _ in model.parameters())
    opt = build_optimizer(model, TrainConfig())
    assert sum(len(g["params"]) for g in opt.param_groups) == n_model
    ema_ids = {id(p) for p in ema.ema.parameters()}
    assert not any(id(p) in ema_ids for g in opt.param_groups for p in g["params"])
    before = {n: p.clone() for n, p in ema.ema.named_parameters()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.after_optimizer_step(model, 1)
    src = dict(model.named_parameters())
    for n, p in ema.ema.named_parameters():
        if n.startswith("layers"):
            assert torch.allclose(p, 0.9 * before[n] + 0.1 * src[n])
        else:
            assert torch.equal(p, before[n])  # not selected -> untouched
    # checkpoint round trip
    torch.save(ema.state_dict(), tmp_path / "ema.pt")
    ema2 = EMATarget(TCELM(mc, init_seed=1), decay=0.5, prefixes=["layers"])
    ema2.load_state_dict(torch.load(tmp_path / "ema.pt", weights_only=False))
    assert ema2.decay == 0.9 and ema2.n_updates == 1
    p1, p2 = dict(ema.ema.named_parameters()), dict(ema2.ema.named_parameters())
    assert all(torch.equal(p1[n], p2[n]) for n in p1 if n.startswith("layers"))


def test_logit_prior_hook():
    counts = torch.randint(0, 1000, (512,))
    base = TCELM(_small(), init_seed=0)
    pri0 = TCELM(_small(logit_prior=LogitPriorConfig(enabled=True, beta=0.0)), init_seed=0)
    pri0.load_unigram_prior(counts)
    pri = TCELM(_small(logit_prior=LogitPriorConfig(enabled=True, beta=0.7)), init_seed=0)
    pri.load_unigram_prior(counts)
    ids = torch.randint(0, 512, (60,))
    lab = ids.roll(-1)
    cu = torch.tensor([0, 60])
    nb, _, _ = base.token_nll(ids, cu, lab, ce_chunk=16)
    n0, _, _ = pri0.token_nll(ids, cu, lab, ce_chunk=16)
    assert torch.allclose(nb, n0, atol=1e-6)  # beta=0 == disabled
    h = base(ids, cu).hidden
    logp0 = ((counts.double() + 1) / (counts.double() + 1).sum()).log().float()
    logits = h @ base.embed_tokens.weight.t() + 0.7 * logp0
    ref = torch.logsumexp(logits, -1) - logits.gather(1, lab[:, None])[:, 0]
    n7, _, _ = pri.token_nll(ids, cu, lab, ce_chunk=16)
    assert torch.allclose(n7, ref, atol=1e-2)  # eval path forms logits with a bf16 matmul
    # disabled by default
    assert not ModelConfig().logit_prior.enabled
    # learnable beta receives a gradient
    prl = TCELM(_small(logit_prior=LogitPriorConfig(enabled=True, beta=0.1, learnable=True)), init_seed=0)
    prl.load_unigram_prior(counts)
    out = prl(ids, cu, labels=lab)
    out.loss.backward()
    assert prl.logit_prior_beta.grad is not None and prl.logit_prior_beta.grad.abs() > 0


def test_wsd_schedule_and_groups():
    peak, W, T = 2e-3, 500, 9537
    ds = T - round(0.2 * T)
    assert ds == 7630
    assert wsd_lr(1, peak, W, ds, T) == peak / W
    assert wsd_lr(W, peak, W, ds, T) == peak and wsd_lr(ds, peak, W, ds, T) == peak
    assert wsd_lr(T, peak, W, ds, T) == 0.0
    mid = ds + (T - ds) // 4
    assert abs(wsd_lr(mid, peak, W, ds, T) - peak * (1 - math.sqrt((mid - ds) / (T - ds)))) < 1e-15
    # decay branches: 2.5B from step 1907 over 477 steps; 5.0B from 3815 over 954 steps (20% rule)
    assert round(477 / (1907 + 477), 3) == 0.2 and round(954 / (3815 + 954), 3) == 0.2
    assert wsd_lr(1907 + 477, peak, W, 1907, 1907 + 477) == 0.0
    model = TCELM(ModelConfig(), init_seed=None)
    g = {x["name"]: x for x in param_groups(model, 0.1)}
    assert "embed_tokens.weight" in g["no_decay"]["param_names"]
    assert all("norm" not in n for n in g["decay"]["param_names"])
    assert all(n.endswith("weight") for n in g["decay"]["param_names"])
    assert any(n.endswith("A_log") for n in g["no_decay"]["param_names"])
    record("hooks_schedule", decay_start=ds, n_decay=len(g["decay"]["param_names"]),
           n_no_decay=len(g["no_decay"]["param_names"]))

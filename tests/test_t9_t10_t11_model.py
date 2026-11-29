"""T9: loss sanity (init loss ~ ln V; overfit a tiny repeated batch).
T10: MTP head - disabled path is identical to a build without MTP code; enabled path trains.
T11: hidden-state hooks return correct shapes and do not change outputs or gradients."""
import math

import pytest
import torch

import tcelm.model.model as M
from conftest import record
from tcelm.config import ModelConfig, MTPConfig
from tcelm.model.model import TCELM, count_parameters, mtp_labels_from
from tcelm.train.optim import build_optimizer
from tcelm.config import TrainConfig

pytestmark = pytest.mark.gpu


def _batch(n_docs=(300, 212), vocab=49152, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = sum(n_docs)
    ids = torch.randint(0, vocab, (n + 1,), device="cuda", generator=g)
    cu = torch.tensor([0] + list(torch.tensor(n_docs).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    return ids[:-1].contiguous(), ids[1:].contiguous(), cu


def test_t9_loss_sanity():
    cfg = ModelConfig()
    model = TCELM(cfg, init_seed=0).cuda()
    ids, labels, cu = _batch()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        init_ce = model(ids, cu, labels=labels).ce.item()
    tcfg = TrainConfig(peak_lr=1e-3, weight_decay=0.0)
    opt = build_optimizer(model, tcfg)
    losses = []
    for step in range(200):
        for g in opt.param_groups:
            g["lr"] = tcfg.peak_lr * min(1.0, (step + 1) / 20)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, cu, labels=labels, z_coef=1e-4)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(out.ce.item())
    record("T9", init_ce=init_ce, ln_vocab=math.log(cfg.vocab_size), final_ce_after_200=losses[-1],
           ce_at=[losses[i] for i in (0, 49, 99, 149, 199)])
    assert abs(init_ce - math.log(cfg.vocab_size)) < 0.3, init_ce
    assert losses[-1] < 0.5, losses[-1]


def _small_cfg(**kw):
    return ModelConfig(d_model=256, ffn_dim=512, n_layers=8, n_heads=4, n_kv_heads=2, head_dim=64,
                       dn_num_k_heads=2, dn_num_v_heads=2, dn_head_k_dim=64, dn_head_v_dim=64, **kw)


def test_t10_mtp(monkeypatch):
    ids, labels, cu = _batch(vocab=1000)
    # "build without MTP code": constructing an MTPHead raises, so the disabled path never touches it
    base = TCELM(_small_cfg(), init_seed=0).cuda()

    class _NoMTP:
        def __init__(self, *a, **k):
            raise AssertionError("MTP code path executed while disabled")

    monkeypatch.setattr(M, "MTPHead", _NoMTP)
    disabled = TCELM(_small_cfg(mtp=MTPConfig(enabled=False)), init_seed=0).cuda()
    monkeypatch.undo()
    sd_b, sd_d = base.state_dict(), disabled.state_dict()
    assert sd_b.keys() == sd_d.keys() and all(torch.equal(sd_b[k], sd_d[k]) for k in sd_b)
    assert count_parameters(base) == count_parameters(disabled)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ob = base(ids, cu, labels=labels, z_coef=1e-4)
        od = disabled(ids, cu, labels=labels, z_coef=1e-4, mtp_labels=mtp_labels_from(labels, cu))
    assert torch.equal(ob.hidden, od.hidden) and ob.loss.item() == od.loss.item()

    # enabled: base params unchanged (separate RNG stream), extra params exist, and it trains
    enabled = TCELM(_small_cfg(mtp=MTPConfig(enabled=True)), init_seed=0).cuda()
    sd_e = enabled.state_dict()
    assert all(torch.equal(sd_b[k], sd_e[k]) for k in sd_b)
    n_mtp = count_parameters(enabled) - count_parameters(base)
    assert n_mtp > 0 and all(k.startswith("mtp.") for k in sd_e.keys() - sd_b.keys())
    # toy batch: a short repeated pattern so t+2 is predictable
    pat = torch.arange(50, 70, device="cuda").repeat(30)
    tids, tlab = pat[:-1].contiguous(), pat[1:].contiguous()
    tcu = torch.tensor([0, len(tids)], device="cuda", dtype=torch.int32)
    mlab = mtp_labels_from(tlab, tcu)
    opt = torch.optim.AdamW(enabled.parameters(), lr=2e-3)
    hist = []
    for _ in range(60):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = enabled(tids, tcu, labels=tlab, mtp_labels=mlab)
        o.loss.backward()
        opt.step()
        opt.zero_grad()
        hist.append(o.mtp_ce.item())
    record("T10", base_params=count_parameters(base), mtp_params=n_mtp, mtp_ce_start=hist[0], mtp_ce_end=hist[-1])
    assert hist[-1] < 0.5 * hist[0]


def test_t11_hidden_state_hooks():
    # deterministic attention backward so gradients can be compared bitwise (see DECISIONS.md: FA dq atomics)
    cfg = ModelConfig(attn_backend="sdpa_math")
    model = TCELM(cfg, init_seed=0).cuda()
    ids, labels, cu = _batch()
    layers = [0, 1, 4, 14, 27, 28]
    grads = []
    outs = []
    for want in (None, layers):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(ids, cu, labels=labels, z_coef=1e-4, return_hidden_layers=want)
        o.loss.backward()
        outs.append(o)
        grads.append({n: p.grad.clone() for n, p in model.named_parameters()})
    a, b = outs
    assert torch.equal(a.hidden, b.hidden) and a.loss.item() == b.loss.item()
    assert all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])
    assert sorted(b.hidden_layers) == layers
    for l, h in b.hidden_layers.items():
        assert h.shape == (ids.shape[0], cfg.d_model)
    # layer 28 is the pre-final-norm residual: final norm of it equals the returned normed hidden
    assert torch.allclose(model.norm(b.hidden_layers[28]), b.hidden, atol=0, rtol=0)
    # layer 0 is the embedding output
    assert torch.equal(b.hidden_layers[0], model.embed_tokens(ids).to(torch.bfloat16))  # bf16 residual stream
    record("T11", layers=layers, shape=list(b.hidden_layers[14].shape), status="pass")

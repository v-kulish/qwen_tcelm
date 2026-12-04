"""E2 component tests (docs/TASK_E1_addons_E2_prep.md §4.3): VICReg gradients, EMA teacher outside the optimizer,
document masks, exact parameter matching of the MLP control, monitor recovery of a known linear field, and baseline
bit-identity with the E2 code attached but inactive (lambda = 0, extra MLP off)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tcelm.e2.future_state import FutureStateLoss, vicreg_terms
from tcelm.e2.monitor import field_dynamics
from tcelm.model.kernels import segment_ids
from tcelm.model.model import ExtraMLP

ROOT = Path(__file__).resolve().parents[1]
TINY = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64"]


def _tiny_cfg(extra=()):
    from tcelm.config import load_config

    return load_config(str(ROOT / "configs/train/baseline.yaml"), TINY + list(extra))


def test_vicreg_gradients():
    z = (0.5 * torch.randn(32, 6, dtype=torch.float64)).requires_grad_(True)  # std < 1: smooth side of the hinge
    assert torch.autograd.gradcheck(lambda x: vicreg_terms(x)[0] + vicreg_terms(x)[1], (z,))


def test_extra_mlp_exact_param_match_and_identity_at_init():
    for n in (1_000_000, 3_211_264, 6_553_601):
        m = ExtraMLP(256, n)
        assert sum(p.numel() for p in m.parameters()) == n
    m = ExtraMLP(256, 1_000_000)
    m.init(torch.Generator().manual_seed(0))
    h = torch.randn(10, 256)
    assert torch.equal(m(h), h)  # starts as the identity (W2 = 0)


@pytest.mark.gpu
def test_masks_no_pair_crosses_a_document():
    cfg = _tiny_cfg()
    loss = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1, 4], predictor_width=32).cuda()
    seen = []
    orig = loss.heads["4"].forward
    cu = torch.tensor([0, 10, 13, 40, 64], dtype=torch.int32, device="cuda")

    class Out:
        hidden_layers = {2: torch.randn(64, 256, device="cuda")}
        hidden = torch.randn(64, 256, device="cuda")

    class Batch:
        cu_seqlens = cu

    from tcelm.model import kernels as K

    idx4 = K.same_doc(cu, 64, 4).nonzero().squeeze(1)
    seg = segment_ids(cu, 64)
    assert (seg[idx4] == seg[idx4 + 4]).all() and len(idx4) == (10 - 4) + 0 + (27 - 4) + (24 - 4)
    loss(Out(), Batch(), 1)
    assert {k for k in loss.log_items if k.startswith("h")} == {"h1", "h4"}
    assert abs(float(loss.log_items["mask_frac_h4"]) - len(idx4) / 64) < 1e-6


@pytest.mark.gpu
def test_ema_teacher_outside_optimizer():
    from tcelm.model.model import TCELM
    from tcelm.train.optim import build_optimizer

    cfg = _tiny_cfg()
    model = TCELM(cfg.model, init_seed=0).cuda()
    loss = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1], predictor_width=32, target="ema",
                           ema_decay=0.5).cuda()
    loss.bind(model)
    params = {id(p) for p in list(model.parameters()) + list(loss.parameters())}
    teacher = list(loss._teacher[0].parameters()) + list(loss._teacher[1].parameters())
    assert not any(id(p) in params for p in teacher) and not any(p.requires_grad for p in teacher)
    opt = build_optimizer(torch.nn.ModuleList([model, loss]), cfg.train)
    assert not any(id(p) == id(q) for g in opt.param_groups for p in g["params"] for q in teacher)
    w0 = loss._teacher[0].layers[0].mlp.down_proj.weight.clone()
    with torch.no_grad():
        model.layers[0].mlp.down_proj.weight.add_(1.0)
    loss.after_optimizer_step(model, 1)
    w1 = loss._teacher[0].layers[0].mlp.down_proj.weight
    assert torch.allclose(w1, w0 + 0.5, atol=1e-5)  # ema = 0.5 * old + 0.5 * (old + 1)
    sd = loss.extra_state()
    assert "backbone" in sd and len(loss._teacher[0].layers) == 2


def test_monitor_recovers_known_field():
    g = torch.Generator().manual_seed(0)
    k = 64
    q, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))
    A = q @ torch.diag(torch.linspace(0.2, 0.9, k, dtype=torch.float64)) @ q.T
    R = torch.randn(k, k, generator=g, dtype=torch.float64)
    A = A + 0.2 * (R - R.T) / k ** 0.5
    s = torch.randn(20000, k, generator=g, dtype=torch.float64)
    res = field_dynamics(s, s @ A.T, torch.eye(k, dtype=torch.float64))
    from tcelm.analysis.dynamics import rotational_share

    assert abs(res["rho"] - rotational_share(A - torch.eye(k, dtype=torch.float64))) < 0.02


@pytest.mark.gpu
@pytest.mark.slow
def test_baseline_bit_identical_with_e2_inactive(tmp_path):
    """The same tiny deterministic run with and without an E2 aux loss at weight 0 (and with the extra MLP off):
    identical per-step losses and model parameter count."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    args = TINY + ["model.attn_backend=sdpa_math", "data.seq_len=512", "data.global_batch_seqs=32",
                   "data.micro_batch_seqs=4", "data.synthetic=true", "train.total_steps=12", "train.warmup_steps=3",
                   "train.peak_lr=1e-3", "train.compile=false", "train.deterministic=true", "train.val_every=0",
                   "train.ckpt_every=0", "train.ckpt_milestones=[]", "train.diag_every=0", "train.export_final=false"]
    aux = ('aux=[{"name": "future_state", "module": "tcelm.e2.future_state:FutureStateLoss", "weight": 0.0, '
           '"kwargs": {"source_layer": 2, "proj_dim": 32, "horizons": [1, 2], "predictor_width": 64}}]')

    def run(name, extra):
        subprocess.run([sys.executable, "-m", "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"),
                        *args, f"run.out_dir={tmp_path}", f"run.name={name}", *extra], check=True, env=env, cwd=ROOT,
                       timeout=1800)
        recs = [json.loads(x) for x in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        env_rec = json.loads((tmp_path / name / "env_step000000.json").read_text())
        return {r["step"]: r["loss"] for r in recs if "loss" in r and "event" not in r}, env_rec

    base, eb = run("base", [])
    e2, ee = run("e2off", [aux])
    assert base == e2, {s: (base[s], e2[s]) for s in base if base[s] != e2[s]}
    assert eb["accounting"]["total_params"] + ee["accounting"]["aux_params"] == ee["accounting"]["total_params"]
    assert eb["init_param_fingerprint"] == ee["init_param_fingerprint"]


def test_monitor_spectral_norm_exact_for_linear_head():
    """The smoothness probe (power iteration with JVP/VJP) recovers the exact spectral norm of a linear head and
    builds no autograd graph to the head's parameters."""
    from tcelm.e2.monitor import spectral_norms

    g = torch.Generator().manual_seed(0)
    W = torch.randn(8, 16, generator=g, dtype=torch.float64)
    head = torch.nn.Linear(16, 8, bias=False).double()
    head.weight.data.copy_(W)
    sn = spectral_norms(head, torch.randn(5, 16, generator=g, dtype=torch.float64), iters=50)
    assert torch.allclose(sn, torch.full_like(sn, float(torch.linalg.matrix_norm(W, 2))), rtol=1e-8)
    assert not sn.requires_grad


def test_source_norm_makes_targets_scale_invariant():
    """With source_norm, the projected states (targets and VICReg input) do not change when the residual stream is
    scaled (its norm grows by orders of magnitude during training); without it they scale linearly."""
    cfg = _tiny_cfg()
    loss = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1], predictor_width=32, source_norm=True)
    h = torch.randn(50, 256)
    assert torch.allclose(loss.proj(loss._src(h)), loss.proj(loss._src(1000.0 * h)), atol=1e-5)
    v1, c1 = vicreg_terms(loss.proj(loss._src(h)))
    v2, c2 = vicreg_terms(loss.proj(loss._src(1000.0 * h)))
    assert torch.allclose(c1, c2, rtol=1e-4) and torch.allclose(v1, v2, rtol=1e-4)
    plain = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1], predictor_width=32)
    assert not torch.allclose(vicreg_terms(plain.proj(h))[1], vicreg_terms(plain.proj(1000.0 * h))[1])


def test_fixed_projection_option():
    cfg = _tiny_cfg()
    loss = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1], predictor_width=32,
                           proj_trainable=False)
    assert not loss.proj.weight.requires_grad
    assert all(p.requires_grad for p in loss.heads.parameters())


@pytest.mark.gpu
def test_vicreg_backbone_grad_off_gives_no_source_gradient():
    """vicreg_backbone_grad=False: VICReg trains P only. The cosine part never reaches h^src (targets are
    stop-gradient), so h^src then receives no gradient at all."""
    cfg = _tiny_cfg()
    cu = torch.tensor([0, 30, 64], dtype=torch.int32, device="cuda")

    class Batch:
        cu_seqlens = cu

    for flag, expect_grad in ((True, True), (False, False)):
        loss = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1, 4], predictor_width=32,
                               vicreg_var=0.04, vicreg_cov=0.04, vicreg_backbone_grad=flag).cuda()
        hs = torch.randn(64, 256, device="cuda", requires_grad=True)

        class Out:
            hidden_layers = {2: hs}
            hidden = torch.randn(64, 256, device="cuda")

        loss(Out(), Batch(), 1).backward()
        got = hs.grad is not None and float(hs.grad.abs().sum()) > 0
        assert got == expect_grad, (flag, got)
        assert loss.proj.weight.grad is not None and float(loss.proj.weight.grad.abs().sum()) > 0


def test_running_mean_invariant_to_microbatch_split():
    """The centering buffer is updated once per optimizer step from the global-batch mean of RMSNorm(h^src), so the
    same data split into different micro-batches gives the same mu; after one update the bias-corrected mean is the
    batch mean; no centering is applied before the first update."""
    cfg = _tiny_cfg()
    g = torch.Generator().manual_seed(0)
    data = [torch.randn(64, 256, generator=g) * 50 + 3.0 for _ in range(3)]  # 3 optimizer steps of 64 positions
    mus = []
    for split in (1, 2, 4, 8):
        loss = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1], predictor_width=32,
                               source_norm=True, center=True)
        assert torch.equal(loss._center(torch.ones(5, 256)), torch.ones(5, 256))  # no update yet: no centering
        for step_data in data:
            for chunk in step_data.chunk(split):
                loss._accumulate(loss._norm(chunk))
            loss.update_center()
        mus.append(loss.mu.clone())
        assert int(loss.mu_updates) == 3
    for m in mus[1:]:
        assert torch.allclose(m, mus[0], atol=1e-6)
    one = FutureStateLoss(cfg.model, source_layer=2, proj_dim=16, horizons=[1], predictor_width=32, source_norm=True,
                          center=True)
    one._accumulate(one._norm(data[0]))
    one.update_center()
    u = one._norm(data[0])
    assert torch.allclose(one._center(u).mean(0), torch.zeros(256), atol=1e-5)  # bias-corrected mean = batch mean
    assert "mu" in one.state_dict() and "mu_updates" in one.state_dict()


def test_fixed_orthonormal_projection_saved_and_untrained():
    from tcelm.train.optim import param_groups

    cfg = _tiny_cfg()
    kw = dict(source_layer=2, proj_dim=16, horizons=[1], predictor_width=32, proj_init="orthonormal", proj_seed=7,
              proj_trainable=False)
    a, b = FutureStateLoss(cfg.model, **kw), FutureStateLoss(cfg.model, **kw)
    W = a.proj.weight.double()
    assert torch.allclose(W @ W.T, torch.eye(16, dtype=torch.float64), atol=1e-6)  # orthonormal rows
    assert torch.equal(a.proj.weight, b.proj.weight)  # reproducible from the recorded seed
    assert not a.proj.weight.requires_grad and "proj.weight" in a.state_dict()  # fixed, saved in checkpoints
    names = [n for gr in param_groups(a, 0.1) for n in gr["param_names"]]
    assert "proj.weight" not in names and any(n.startswith("heads.") for n in names)  # not in the optimizer


def test_shuffled_targets_never_from_same_sequence():
    from tcelm.e2.future_state import roll_rows

    rows, T, k = 4, 10, 3
    t = torch.arange(rows, dtype=torch.float32).repeat_interleave(T)[:, None].expand(rows * T, k).contiguous()
    r = roll_rows(t, rows)
    own = torch.arange(rows).repeat_interleave(T).float()
    assert (r[:, 0] != own).all()  # never the own sequence
    assert torch.equal(r[:, 0], ((own + 1) % rows))  # the next sequence, same within-row offset
    pos = torch.arange(rows * T) % T
    t2 = pos[:, None].float().expand(rows * T, k).contiguous()
    assert torch.equal(roll_rows(t2, rows), t2)  # offsets preserved


@pytest.mark.gpu
@pytest.mark.slow
def test_realized_dose_logging(tmp_path):
    """N1: on monitor steps the realized ratio lambda*|grad aux| / |grad CE| (global-batch mean gradients, backbone and
    per group) is logged for an aux-loss run and an MTP run; the update is unchanged up to floating-point order."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    args = TINY + ["model.attn_backend=sdpa_math", "data.seq_len=512", "data.global_batch_seqs=16",
                   "data.micro_batch_seqs=4", "data.synthetic=true", "train.total_steps=6", "train.warmup_steps=2",
                   "train.peak_lr=1e-3", "train.compile=false", "train.deterministic=true", "train.val_every=0",
                   "train.ckpt_every=0", "train.ckpt_milestones=[]", "train.diag_every=0", "train.export_final=false"]
    aux = ('aux=[{"name": "future_state", "module": "tcelm.e2.future_state:FutureStateLoss", "weight": 0.5, '
           '"warmup_steps": 0, "kwargs": {"source_layer": 2, "proj_dim": 32, "horizons": [1, 2], "predictor_width": 64, '
           '"source_norm": true, "center": true, "proj_init": "orthonormal", "proj_trainable": false, '
           '"weight_sum_norm": false}}]')

    def run(name, extra):
        subprocess.run([sys.executable, "-m", "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"),
                        *args, f"run.out_dir={tmp_path}", f"run.name={name}", *extra], check=True, env=env, cwd=ROOT,
                       timeout=1800)
        return [json.loads(x) for x in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]

    a = run("aux_dose", [aux, "train.e2_monitor_every=2"])
    b = run("aux_nodose", [aux, "train.e2_monitor_every=0"])
    la = {r["step"]: r["loss"] for r in a if "loss" in r and "event" not in r}
    lb = {r["step"]: r["loss"] for r in b if "loss" in r and "event" not in r}
    # the logging takes the auxiliary gradient with autograd.grad (does not touch .grad) and keeps the normal full
    # backward, so the training trajectory is identical to a run without logging
    assert la == lb, (la, lb)
    dose = [r for r in a if "dose/ratio_backbone" in r]
    assert [r["step"] for r in dose] == [2, 4, 6] and all(0 < r["dose/ratio_backbone"] < 100 for r in dose)
    assert all(k in dose[0] for k in ("dose/ratio_layers", "dose/ratio_embedding"))
    # 2026-12-04 pm additions: separate norms, cosine, per-micro-batch median ratio; the norms reproduce the ratio
    for r in dose:
        for g in ("backbone", "layers"):
            assert abs(r[f"dose/aux_norm_{g}"] / r[f"dose/ce_norm_{g}"] - r[f"dose/ratio_{g}"]) < 1e-6 * r[f"dose/ratio_{g}"]
            assert -1.0 <= r[f"dose/cos_{g}"] <= 1.0
            assert 0 < r[f"dose/mb_median_ratio_{g}"] < 100
    m = run("mtp_dose", ["model.mtp.enabled=true", "model.mtp.loss_weight=0.1", "train.e2_monitor_every=3"])
    md = [r for r in m if "dose/ratio_backbone" in r]
    # the MTP head itself gets no CE gradient, so its ratio is undefined and not logged; the backbone ratio excludes it
    assert [r["step"] for r in md] == [3, 6] and "dose/ratio_layers" in md[0] and "dose/ratio_mtp_head" not in md[0]
    assert all(k in md[0] for k in ("dose/cos_backbone", "dose/aux_norm_layers", "dose/mb_median_ratio_backbone"))

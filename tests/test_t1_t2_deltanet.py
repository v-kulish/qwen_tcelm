"""T1: fla chunked varlen gated delta rule vs. naive FP32 step-by-step reference (outputs + grads).
T2: DeltaNet state reset: in a packed [A, B] sequence, B's outputs equal running B alone."""
import os

import pytest
import torch
import torch.nn.functional as F

from conftest import record, rel_err
from tcelm.config import ModelConfig
from tcelm.model import kernels as K
from tcelm.model.model import GatedDeltaNet, TCELM

pytestmark = pytest.mark.gpu


def _inputs(dtype, cu, H=8, D=128, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = cu[-1]
    q = torch.randn(n, H, D, device="cuda", generator=g).to(dtype)
    k = torch.randn(n, H, D, device="cuda", generator=g).to(dtype)
    v = torch.randn(n, H, D, device="cuda", generator=g).to(dtype)
    gate = F.logsigmoid(torch.randn(n, H, device="cuda", generator=g) + 2.0)  # log-decay in (-inf, 0)
    beta = torch.sigmoid(torch.randn(n, H, device="cuda", generator=g))
    return [t.requires_grad_() for t in (q, k, v, gate, beta)]


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)])
def test_t1_gdr_parity(dtype, tol):
    """FP32 runs with Triton IEEE fp32 dots (conftest sets TRITON_F32_DEFAULT=ieee). Triton's default for
    fp32 tl.dot is TF32 (measured rel err ~1.5e-3, see DECISIONS.md); training runs BF16 inputs."""
    f32mode = os.environ.get("TRITON_F32_DEFAULT", "default")
    cu_list = [0, 37, 200, 263, 400]
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32)
    ins_f = _inputs(dtype, cu_list)
    ins_r = [t.detach().clone().requires_grad_() for t in ins_f]
    o_f = K.gdr_fla(*ins_f, cu)
    # reference always computes in fp32 from the same (possibly bf16-rounded) inputs
    o_r = K.gdr_naive(*[t.float() for t in ins_r], cu)
    do = torch.randn_like(o_r)
    (o_f.float() * do).sum().backward()
    (o_r * do).sum().backward()
    errs = {"out": rel_err(o_f.float(), o_r)}
    for name, a, b in zip(["dq", "dk", "dv", "dg", "dbeta"], ins_f, ins_r):
        errs[name] = rel_err(a.grad.float(), b.grad.float())
    record("T1", dtype=str(dtype), f32mode=f32mode, tol=tol, **errs)
    if tol is None:
        return
    for name, e in errs.items():
        assert e < tol, f"{name}: rel err {e:.3e} >= {tol} ({dtype})"


def _layer(cfg):
    layer = GatedDeltaNet(cfg).cuda()
    TCELM(cfg, init_seed=None)._init_module(layer, torch.Generator().manual_seed(0))
    return layer


def _ctx(cfg, cu):
    return TCELM.make_context(_ctx_owner(cfg), torch.tensor(cu, device="cuda"), cu[-1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_t2_state_reset(dtype):
    """(1) packed [A, B] vs packed [A', B] with a different A: B's outputs must be bitwise identical
    (same shapes, so any difference would be state leaking across the boundary);
    (2) packed [A, B] vs B alone: equal within FP rounding (GEMMs of different row counts may pick
    different cuBLAS algorithms: <= 1e-4 relative in fp32 (T1 tolerance), <= 2 bf16 ulp in bf16)."""
    cfg = ModelConfig()
    torch.manual_seed(0)
    layer = _layer(cfg)
    la, lb = 300, 250
    x = torch.randn(la + lb, cfg.d_model, device="cuda")
    x2 = x.clone()
    x2[:la] = torch.randn(la, cfg.d_model, device="cuda") * 3.0
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        y_ab = layer(x, _ctx(cfg, [0, la, la + lb]))
        y_a2b = layer(x2, _ctx(cfg, [0, la, la + lb]))
        y_b = layer(x[la:].clone(), _ctx(cfg, [0, lb]))
        # control: without the boundary, B's outputs DO change when A changes
        y_ab_nob = layer(x, _ctx(cfg, [0, la + lb]))
        y_a2b_nob = layer(x2, _ctx(cfg, [0, la + lb]))
    bitwise = bool(torch.equal(y_ab[la:], y_a2b[la:]))
    diff_alone = (y_ab[la:].float() - y_b.float()).abs().max().item()
    scale = y_b.float().abs().max().item()
    control = (y_ab_nob[la:].float() - y_a2b_nob[la:].float()).abs().max().item()
    tol = 1e-4 * scale if dtype == torch.float32 else 2 ** -7 * scale
    record("T2", dtype=str(dtype), bitwise_AB_vs_A2B=bitwise, max_abs_diff_vs_alone=diff_alone, out_scale=scale,
           control_no_boundary_diff=control)
    assert bitwise
    assert diff_alone <= tol, (diff_alone, tol)
    assert control > 100 * max(diff_alone, 1e-12)


class _ctx_owner:  # minimal stand-in so make_context can be used without building a full model
    def __init__(self, cfg):
        self.cfg = cfg
        self.rot_dim = int(cfg.head_dim * cfg.partial_rotary_factor)

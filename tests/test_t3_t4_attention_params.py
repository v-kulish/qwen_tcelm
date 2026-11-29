"""T3: attention document mask (per backend) and whole-model cross-document gradient isolation.
T4: parameter count equals an analytic formula and lands at 476.72M +- 0.5M."""
import pytest
import torch

from conftest import record, rel_err
from tcelm.config import ModelConfig
from tcelm.model import kernels as K
from tcelm.model.model import GatedAttention, TCELM, count_parameters


class _ctx_owner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rot_dim = int(cfg.head_dim * cfg.partial_rotary_factor)


def _backends():
    out = ["sdpa", "varlen", "flex"]
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _backends())
def test_t3a_attention_doc_mask(backend):
    cfg = ModelConfig(attn_backend=backend)
    torch.manual_seed(0)
    attn = GatedAttention(cfg).cuda()
    TCELM(ModelConfig(), init_seed=None)._init_module(attn, torch.Generator().manual_seed(0))
    la, lb = 384, 256
    x = torch.randn(la + lb, cfg.d_model, device="cuda")
    own = _ctx_owner(cfg)
    ctx_ab = TCELM.make_context(own, torch.tensor([0, la, la + lb], device="cuda"), la + lb)
    ctx_b = TCELM.make_context(own, torch.tensor([0, lb], device="cuda"), lb)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_ab = attn(x, ctx_ab)
            y_b = attn(x[la:].clone(), ctx_b)
            # reference: the correctness fallback (per-segment SDPA)
            attn.attn_fn = K.attn_sdpa_segments
            y_ref = attn(x, ctx_ab)
    except Exception as e:  # backend unavailable on this GPU
        record("T3a", backend=backend, status="unavailable", error=f"{type(e).__name__}: {str(e)[:300]}")
        pytest.skip(f"{backend} unavailable: {type(e).__name__}: {str(e)[:200]}")
    diff = (y_ab[la:].float() - y_b.float()).abs().max().item()
    e_ref = rel_err(y_ab.float(), y_ref.float())
    record("T3a", backend=backend, max_abs_diff_B=diff, rel_err_vs_sdpa=e_ref)
    assert diff < 1e-5, diff
    assert e_ref < 1e-2, e_ref


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["varlen", "sdpa"])
def test_t3b_whole_model_cross_doc_grad_zero(backend):
    """Gradient of doc B's loss w.r.t. doc A's input embeddings is exactly zero, through all
    layers (attention *and* DeltaNet) of a reduced-width 8-layer model."""
    cfg = ModelConfig(d_model=256, ffn_dim=512, n_layers=8, n_heads=4, n_kv_heads=2, head_dim=64,
                      dn_num_k_heads=2, dn_num_v_heads=2, dn_head_k_dim=64, dn_head_v_dim=64, attn_backend=backend)
    model = TCELM(cfg, init_seed=0).cuda()
    la, lb = 200, 160
    n = la + lb
    ids = torch.randint(0, cfg.vocab_size, (n,), device="cuda")
    labels = torch.randint(0, cfg.vocab_size, (n,), device="cuda")
    labels[:la] = -100  # loss on doc B only
    cu = torch.tensor([0, la, n], device="cuda")
    captured = {}

    def hook(mod, inp, out):
        out.retain_grad()
        captured["emb"] = out

    h = model.embed_tokens.register_forward_hook(hook)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(ids, cu, labels=labels, z_coef=1e-4)
    out.loss.backward()
    h.remove()
    g = captured["emb"].grad
    ga, gb = g[:la].abs().max().item(), g[la:].abs().max().item()
    record("T3b", backend=backend, max_abs_grad_docA=ga, max_abs_grad_docB=gb)
    assert ga == 0.0, ga
    assert gb > 0.0


def analytic_param_count(c: ModelConfig) -> dict:
    d, f, V = c.d_model, c.ffn_dim, c.vocab_size
    mlp = 3 * d * f
    norms = 2 * d
    attn = (d * c.n_heads * c.head_dim * 2) + 2 * (d * c.n_kv_heads * c.head_dim) + (c.n_heads * c.head_dim * d) \
        + 2 * c.head_dim
    kd, vd = c.dn_num_k_heads * c.dn_head_k_dim, c.dn_num_v_heads * c.dn_head_v_dim
    conv_dim = 2 * kd + vd
    dn = d * conv_dim + d * vd + 2 * d * c.dn_num_v_heads + conv_dim * c.dn_conv_kernel + 2 * c.dn_num_v_heads \
        + c.dn_head_v_dim + vd * d
    types = c.layer_types()
    n_attn, n_dn = types.count("full"), types.count("linear")
    emb = V * d
    attn_layer, dn_layer = attn + mlp + norms, dn + mlp + norms
    total = emb + n_attn * attn_layer + n_dn * dn_layer + d
    return {"total": total, "embedding": emb, "attention_layer": attn_layer, "deltanet_layer": dn_layer,
            "body": total - emb}


def test_t4_param_count():
    cfg = ModelConfig()
    model = TCELM(cfg, init_seed=None)
    n = count_parameters(model)
    a = analytic_param_count(cfg)
    record("T4", module=n, **a)
    assert n == a["total"]
    assert abs(n - 476.72e6) <= 0.5e6
    assert a["embedding"] == 50_331_648
    assert a["attention_layer"] == 16_779_776
    assert a["deltanet_layer"] == 14_710_928

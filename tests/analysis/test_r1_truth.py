"""R1 ground truth: the attention probabilities rebuilt from the captured q, k reproduce the attention kernel's output
(o = P V per head), and the captured gate has one value per head."""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
TINY = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64"]


@pytest.mark.gpu
def test_attention_probs_reproduce_kernel_output():
    from tcelm.analysis.r1_truth import attn_probs, capture_attention
    from tcelm.config import load_config
    from tcelm.model.model import TCELM

    cfg = load_config(str(ROOT / "configs/train/baseline.yaml"), TINY)
    model = TCELM(cfg.model, init_seed=0).cuda().eval()
    B, L = 3, 64
    ids = torch.randint(0, 1000, (B * L,), device="cuda")
    cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
    with capture_attention(model, keep_vo=True) as store, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(ids, cu, max_seqlen=L)
    assert store, "no attention layer captured"
    for l, st in store.items():
        H, KV = st["H"], st["KV"]
        assert st["gate"].shape == (H,)
        for b in range(B):
            P = attn_probs(st["q"], st["k"], H, KV, b * L, L, cfg.model.head_dim ** -0.5)
            assert torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-4)
            v = st["v"][b * L:(b + 1) * L].transpose(0, 1).repeat_interleave(H // KV, 0)  # [H, L, D]
            o_ref = torch.einsum("hlm,hmd->hld", P, v).transpose(0, 1)
            o = st["o"][b * L:(b + 1) * L].view(L, H, -1)
            assert torch.allclose(o, o_ref, atol=3e-2, rtol=3e-2), (l, b, (o - o_ref).abs().max())

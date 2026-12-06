"""Head-start screen S1 (HS-2, D-071): trainable output bias initialized to the mean-centred log unigram probability.
Off: the baseline is unchanged (no parameter, no bias). On: the bias equals log((c+1)/sum(c+1)) - mean, is added to
the logits in the loss and in evaluation, receives gradients, has no weight decay, and survives the export round trip
(hf_complete false)."""
import json
from pathlib import Path

import numpy as np
import torch

from tcelm.config import load_config, save_config
from tcelm.model.model import TCELM
from tcelm.train.optim import param_groups

ROOT = Path(__file__).resolve().parents[1]
TINY = ["model.d_model=128", "model.ffn_dim=256", "model.n_layers=4", "model.n_heads=2", "model.n_kv_heads=1",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=32",
        "model.dn_head_v_dim=32", "model.dn_backend=naive", "model.conv_backend=torch",
        "model.gated_norm_backend=torch", "model.attn_backend=sdpa"]


def _cfg(on: bool):
    return load_config(str(ROOT / "configs/train/baseline.yaml"), TINY + (["model.output_bias.enabled=true"] if on else []))


def _counts():
    return torch.from_numpy(np.load(ROOT / "data/unigram_counts.npz")["all"])


def test_off_is_the_baseline():
    m = TCELM(_cfg(False).model, init_seed=0)
    assert m.output_bias is None and m.logit_bias() is None
    m1 = TCELM(_cfg(True).model, init_seed=0)
    sd0, sd1 = m.state_dict(), m1.state_dict()
    assert set(sd1) - set(sd0) == {"output_bias"}
    assert all(torch.equal(sd0[k], sd1[k]) for k in sd0)  # every other tensor bit-identical (no RNG used)


def test_init_is_centred_log_unigram():
    m = TCELM(_cfg(True).model, init_seed=0)
    c = _counts()
    m.init_output_bias(c)
    ref = ((c.double() + 1) / (c.double() + 1).sum()).log()
    ref = (ref - ref.mean()).float()
    assert torch.allclose(m.output_bias.detach(), ref, atol=1e-6)
    assert abs(float(m.output_bias.mean())) < 1e-4


def test_bias_enters_the_loss_and_gets_gradients_no_weight_decay():
    cfg = _cfg(True)
    torch.manual_seed(0)
    m = TCELM(cfg.model, init_seed=0)
    m.init_output_bias(_counts())
    ids = torch.randint(0, 1000, (96,))
    cu = torch.tensor([0, 40, 96], dtype=torch.int32)
    out = m(ids, cu, labels=ids.clone())
    with torch.no_grad():  # the same model without the bias gives a different loss
        b = m.output_bias.detach().clone()
        m.output_bias.zero_()
        loss0 = float(m(ids, cu, labels=ids.clone()).loss)
        m.output_bias.copy_(b)
    assert abs(float(out.loss) - loss0) > 1e-3
    out.loss.backward()
    assert m.output_bias.grad is not None and float(m.output_bias.grad.abs().sum()) > 0
    groups = {g["name"]: g for g in param_groups(m, 0.1)}
    assert "output_bias" in groups["no_decay"]["param_names"]


def test_export_roundtrip_keeps_the_bias(tmp_path):
    from tcelm.eval.export_hf import export_state_dict
    from tcelm.eval.run import load_model

    cfg = _cfg(True)
    m = TCELM(cfg.model, init_seed=0)
    m.init_output_bias(_counts())
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    out = export_state_dict(cfg.model, sd, tmp_path / "exp")
    meta = json.loads((out / "tcelm_export.json").read_text())
    assert meta["hf_complete"] is False and (out / "tcelm_extra.safetensors").exists()
    save_config(cfg, str(tmp_path / "config.resolved.yaml"))
    m2, _ = load_model(out, device="cpu", config=tmp_path / "config.resolved.yaml")
    assert torch.equal(m2.output_bias.detach().to(torch.bfloat16), sd["output_bias"].to(torch.bfloat16))
    assert m2.logit_bias() is not None

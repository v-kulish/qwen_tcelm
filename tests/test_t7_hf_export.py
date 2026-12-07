"""T7: HF export parity. The exported (BF16 safetensors) model loads in transformers'
Qwen3_5ForCausalLM; logits match our model on 10 documents.

  (a) strict: HF in fp32 (exported bf16 weights upcast) vs our model with the same bf16-rounded weights
      in fp32 -> relative logit error < 1e-4  (validates names, layouts, norms, RoPE, conv, gates)
  (b) BF16: HF bf16 inference vs our bf16-autocast forward -> mean KL(ours || hf) < 1e-2 nats/token

Model: the checkpoint in $TCELM_T7_CKPT (e.g. the smoke run) if set, else a random-init model with
perturbed norm weights. Documents: 10 random val_fwe documents if prepared data exist, else random tokens.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import record, rel_err
from tcelm.config import ModelConfig, load_config
from tcelm.eval.export_hf import export_state_dict
from tcelm.model.model import TCELM
from tcelm.utils import stream_dtype

pytestmark = [pytest.mark.gpu, pytest.mark.hf]
ROOT = Path(__file__).resolve().parents[1]


def _docs(n=10, max_len=1024, vocab=49152):
    p = ROOT / "data" / "val" / "val_fwe.bin"
    if p.exists():
        toks = np.memmap(p, dtype=stream_dtype(p.parent), mode="r")
        st = np.load(ROOT / "data" / "val" / "val_fwe.idx.npz")["doc_starts"]
        rng = np.random.default_rng(7)
        ids = rng.choice(len(st) - 1, size=n, replace=False)
        return [torch.from_numpy(toks[st[i]:min(st[i + 1], st[i] + max_len)].astype(np.int64)) for i in ids], "val_fwe"
    g = torch.Generator().manual_seed(7)
    return [torch.randint(0, vocab, (int(torch.randint(64, max_len, (1,), generator=g)),), generator=g)
            for _ in range(n)], "random"


def _our_model(mc: ModelConfig):
    ck = os.environ.get("TCELM_T7_CKPT")
    if ck:
        mc = load_config(str(Path(ck).parent.parent / "config.resolved.yaml")).model
        m = TCELM(mc, init_seed=None)
        m.load_state_dict(torch.load(Path(ck) / "model.pt", map_location="cpu", weights_only=True))
        return m, mc, ck
    m = TCELM(mc, init_seed=0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.ndim == 1 and "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    return m, mc, "random-init"


def test_t7_hf_export_parity(tmp_path):
    from transformers import Qwen3_5ForCausalLM

    model, mc, source = _our_model(ModelConfig())
    out = export_state_dict(mc, {k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp_path / "hf")
    # our model with exactly the exported (bf16-rounded) weights, fp32 compute, exact attention
    mc32 = ModelConfig(**{**mc.__dict__, "attn_backend": "sdpa"})
    ours = TCELM(mc32, init_seed=None)
    ours.load_state_dict({k: v.to(torch.bfloat16).float() for k, v in model.state_dict().items()})
    ours = ours.cuda().eval()
    hf32 = Qwen3_5ForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    hf16 = Qwen3_5ForCausalLM.from_pretrained(out, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    ours16 = TCELM(ModelConfig(**{**mc.__dict__, "attn_backend": "varlen"}), init_seed=None)
    ours16.load_state_dict(ours.state_dict())
    ours16 = ours16.cuda().eval()
    docs, kind = _docs(vocab=mc.vocab_size)
    errs, kls, top1 = [], [], []
    with torch.no_grad():
        for d in docs:
            ids = d.cuda()
            cu = torch.tensor([0, len(ids)], device="cuda", dtype=torch.int32)
            lo = ours(ids, cu).hidden @ ours.embed_tokens.weight.t()
            lh = hf32(ids[None]).logits[0].float()
            errs.append(rel_err(lo, lh))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h16 = ours16(ids, cu).hidden
            lo16 = h16.float() @ ours16.embed_tokens.weight.t().float()
            lh16 = hf16(ids[None]).logits[0].float()
            kls.append(F.kl_div(F.log_softmax(lh16, -1), F.log_softmax(lo16, -1), log_target=True,
                                reduction="batchmean").item())
            top1.append((lo16.argmax(-1) == lh16.argmax(-1)).float().mean().item())
    record("T7", model=source, docs=kind, n_docs=len(docs), max_rel_err_fp32=max(errs), mean_kl_bf16=float(np.mean(kls)),
           max_kl_bf16=max(kls), top1_agreement_bf16=float(np.mean(top1)))
    assert max(errs) < 1e-4, errs
    assert float(np.mean(kls)) < 1e-2, kls

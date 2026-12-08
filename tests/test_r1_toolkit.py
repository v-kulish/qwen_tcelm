"""R1 reader toolkit (audit item 6, D-085): q / k / v of an attention head from the residual stream, and the
unembedding through the final norm, against the model's own forward (hooks), on a TCELM baseline export. Never an R1
subject, and r1_truth/ is not read."""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "runs/baseline_s0_d2p5B/exports/final_2.49981B_decayed_step002384"


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.skipif(not (EXPORT / "model.safetensors").exists(), reason="baseline export not on this machine")
def test_toolkit_matches_forward(monkeypatch, tmp_path):
    import inspect

    import transformers.models.qwen3_5.modeling_qwen3_5 as Q

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):  # CPU: the PyTorch reference
        monkeypatch.setattr(Q, name, inspect.unwrap(getattr(Q, name)))  # (the hub wrapper would pick fla's Triton)
    import importlib.util
    import re

    # the tracked source of the reader's toolkit (scripts/r1_build_reader.py writes it to r1_reader/toolkit.py)
    src = re.search(r"TOOLKIT = r\'\'\'(.*?)\'\'\'", (ROOT / "scripts/r1_build_reader.py").read_text(), re.S).group(1)
    (tmp_path / "toolkit.py").write_text(src)
    spec = importlib.util.spec_from_file_location("r1_toolkit_src", tmp_path / "toolkit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    Subject = mod.Subject
    from transformers import AutoModelForCausalLM

    s = Subject("baseline", path=str(EXPORT))
    model = AutoModelForCausalLM.from_pretrained(str(EXPORT), dtype=torch.float32).eval()
    L = s.layer_types().index("full_attention")
    att = model.model.layers[L].self_attn
    cap = {}
    hooks = [model.model.layers[L].register_forward_pre_hook(lambda m, a, kw: cap.__setitem__("resid", (a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True),
             att.q_norm.register_forward_hook(lambda m, a, o: cap.__setitem__("q", o.detach())),
             att.k_norm.register_forward_hook(lambda m, a, o: cap.__setitem__("k", o.detach())),
             att.v_proj.register_forward_hook(lambda m, a, o: cap.__setitem__("v", o.detach())),
             model.model.norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("final", a[0].detach()))]
    ids = torch.tensor([s.ids("The cat sat on the mat, and then it went to sleep by the warm fire.")])
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0]
    for h in hooks:
        h.remove()
    x = cap["resid"][0]
    D, H, KV = s.D, s.H, s.KV
    for head in (0, H - 1):
        q, k = s.qk_from_resid(L, head, x)
        g = head // (H // KV)
        assert _rel(q, cap["q"][0].reshape(len(x), H, D)[:, head]) <= 1e-4
        assert _rel(k, cap["k"][0].reshape(len(x), KV, D)[:, g]) <= 1e-4
        assert _rel(s.v_from_resid(L, head, x), cap["v"][0][:, g * D:(g + 1) * D]) <= 1e-4
    assert _rel(s.unembed(cap["final"][0]), logits) <= 1e-4

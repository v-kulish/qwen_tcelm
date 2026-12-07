"""swellm R5: parameter counts of the 1B and Swedish model configs (tied embeddings), and their HF export shapes."""
from pathlib import Path

import pytest
import torch

from tcelm.config import load_config
from tcelm.model.model import TCELM

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {  # config: (non-embedding, embedding)
    "tcelm_476m": (426_388_944, 50_331_648), "tcelm_1b": (959_129_720, 75_497_472),
    "swe_0p5b_v128k": (426_388_944, 131_072_000), "swe_0p5b_v64k": (426_388_944, 65_536_000),
    "swe_1b_v128k": (959_129_720, 196_608_000), "swe_1b_v64k": (959_129_720, 98_304_000)}


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_r5_param_counts_and_hf_shapes(name):
    from transformers import Qwen3_5ForCausalLM

    from tcelm.eval.export_hf import hf_config, to_hf_state_dict

    mc = load_config(str(ROOT / f"configs/model/{name}.yaml")).model
    assert mc.layer_types() == ["linear", "linear", "linear", "full"] * 7
    with torch.device("meta"):
        ours = TCELM(mc, init_seed=None)
        hf = Qwen3_5ForCausalLM(hf_config(mc))
    emb = ours.embed_tokens.weight.numel()
    assert (sum(p.numel() for p in ours.parameters()) - emb, emb) == COUNTS[name]
    theirs = {k: v.shape for k, v in hf.state_dict().items() if k != "lm_head.weight"}
    assert {k: v.shape for k, v in to_hf_state_dict(ours.state_dict()).items()} == theirs

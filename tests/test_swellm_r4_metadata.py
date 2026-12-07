"""swellm R4 (per-token metadata embedding): the loader maps every position to its document's (genre, era); with ids 0
the model equals the model without metadata; the HF export drops the tables; training with metadata off, or on with
all ids 0 (no labels, or forced by train.meta_zero_after), gives bit-identical losses."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tcelm.data.loader import SequenceSource, TokenStream

ROOT = Path(__file__).resolve().parents[1]
TINY = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
        "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
        "model.dn_head_v_dim=64"]


def make_stream(d: Path, n_tokens=400_000, labels=True, seed=0):
    rng = np.random.default_rng(seed)
    starts = np.concatenate([[0], np.cumsum(rng.integers(20, 3000, size=n_tokens // 20))])
    starts = starts[starts < n_tokens]
    toks = rng.integers(1, 2000, size=n_tokens).astype(np.uint16)
    toks[starts[1:] - 1] = 0
    d.mkdir(parents=True, exist_ok=True)
    toks.tofile(d / "shard_00000.bin")
    np.save(d / "doc_index.npy", starts.astype(np.int64))
    g, e = (rng.integers(0, 12, len(starts)), rng.integers(0, 8, len(starts))) if labels else (0, 0)
    np.savez(d / "doc_meta.npz", genre=np.zeros(len(starts), np.uint8) + g, era=np.zeros(len(starts), np.uint8) + e)
    return starts


def test_r4_loader_meta_ids(tmp_path):
    starts = make_stream(tmp_path)
    meta = np.load(tmp_path / "doc_meta.npz")
    src = SequenceSource(TokenStream(tmp_path, metadata=True), 512)
    mb = src.collate([0, 5, 17, 300])
    pos = np.concatenate([np.arange(i * 512, (i + 1) * 512) for i in [0, 5, 17, 300]])
    doc = np.searchsorted(starts, pos, side="right") - 1  # the document holding each input position
    assert np.array_equal(mb.meta_ids.numpy(), np.stack([meta["genre"][doc], meta["era"][doc]], 1))
    assert SequenceSource(TokenStream(tmp_path), 512).collate([0]).meta_ids is None


@pytest.mark.gpu
def test_r4_zero_ids_equal_baseline_and_export_drops_tables():
    from tcelm.config import ModelConfig
    from tcelm.eval.export_hf import to_hf_state_dict
    from tcelm.model.model import TCELM
    from tcelm.train.optim import param_groups

    base = ModelConfig(**{**ModelConfig().__dict__, "attn_backend": "sdpa"})
    for k, v in (x.split("=") for x in TINY):
        setattr(base, k.split(".")[1], int(v))
    off = TCELM(base, init_seed=0).cuda()
    on = TCELM(ModelConfig(**{**base.__dict__, "metadata": True}), init_seed=0).cuda()
    assert all(torch.equal(p, off.state_dict()[n]) for n, p in on.state_dict().items() if "_emb." not in n)
    with torch.no_grad():
        on.genre_emb.weight[1:].normal_(), on.era_emb.weight[1:].normal_()
    ids = torch.randint(1, base.vocab_size, (700,), device="cuda")
    cu = torch.tensor([0, 300, 700], dtype=torch.int32, device="cuda")
    meta = torch.randint(1, 8, (700, 2), device="cuda")
    h0 = off(ids, cu).hidden
    assert torch.equal(on(ids, cu).hidden, h0) and torch.equal(on(ids, cu, meta_ids=torch.zeros_like(meta)).hidden, h0)
    assert not torch.allclose(on(ids, cu, meta_ids=meta).hidden, h0)
    assert not any("_emb." in k for k in to_hf_state_dict(on.state_dict()))
    groups = {g["name"]: g["param_names"] for g in param_groups(on, 0.1)}
    assert {"genre_emb.weight", "era_emb.weight"} <= set(groups["no_decay"])


@pytest.mark.gpu
@pytest.mark.slow
def test_r4_training_bit_identical_with_ids_zero(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    args = TINY + ["model.attn_backend=sdpa_math", "data.seq_len=512", "data.global_batch_seqs=32",
                   "data.micro_batch_seqs=8", f"data.manifest={tmp_path}/none.json", "train.total_steps=12",
                   "train.warmup_steps=3", "train.peak_lr=1e-3", "train.compile=false", "train.deterministic=true",
                   "train.val_every=0", "train.ckpt_every=0", "train.ckpt_milestones=[]", "train.diag_every=0",
                   "train.export_final=false"]
    make_stream(tmp_path / "zero", labels=False)
    make_stream(tmp_path / "lab", labels=True)

    def run(name, data, extra=()):
        subprocess.run([sys.executable, "-m", "tcelm.train.trainer", "--config", str(ROOT / "configs/train/baseline.yaml"),
                        *args, f"data.train_dir={tmp_path / data}", f"run.out_dir={tmp_path}", f"run.name={name}",
                        *extra], check=True, env=env, cwd=ROOT, timeout=1800)
        recs = [json.loads(x) for x in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        return {r["step"]: r["loss"] for r in recs if "loss" in r and "event" not in r}

    off = run("meta_off", "lab")  # (YAML would read a bare run.name=off as false)
    assert run("meta_on_ids0", "zero", ["model.metadata=true"]) == off
    assert run("meta_on_cooldown", "lab", ["model.metadata=true", "train.meta_zero_after=0"]) == off
    on = run("meta_on", "lab", ["model.metadata=true"])
    assert on[1] == off[1] and on[12] != off[12]  # zero-initialised tables: same first loss, then they learn

"""T8: resume equivalence across a different micro-batch / accumulation split.

Run A: 100 steps uninterrupted (micro=8, accum=4).
Run B: 50 steps (micro=8), checkpoint, resume with micro=4 (accum=8), 50 more steps.
Per-step losses must agree within 1e-3, in deterministic mode.

Uses a reduced-width model and a synthetic Markov token stream (learnable, so the loss decreases as on
real text) so the test runs in a few minutes. Note: resuming with the *same* split is bitwise exact; a
different split changes floating-point summation order (~1e-5 at step 2), which training dynamics
amplify - on unstructured noise data at high LR this exceeds 1e-3 within ~50 steps (DECISIONS.md D-012).
The real-data variant is run by scripts/t8_real_data.sh."""
import json
import shutil
from pathlib import Path

import pytest

from conftest import record
from tcelm.config import load_config
from tcelm.train.trainer import train

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

SMALL = ["model.d_model=256", "model.ffn_dim=512", "model.n_layers=4", "model.n_heads=4", "model.n_kv_heads=2",
         "model.head_dim=64", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=64",
         "model.dn_head_v_dim=64", "data.seq_len=512", "data.global_batch_seqs=32", "data.synthetic=true",
         "train.total_steps=100", "train.warmup_steps=10", "train.peak_lr=1e-3", "train.compile=false",
         "train.val_every=0", "train.ckpt_every=50", "train.ckpt_milestones=[]",
         "train.diag_every=0", "train.log_every=25"]


def _losses(run_dir: Path) -> dict:
    """Training rows only (metrics.jsonl also holds run-start, stop/resume event and eval rows without a loss; reading
    every row raised KeyError: 'loss', the failure swe_llm reported at 2cabdb9). Last value per step wins."""
    out = {}
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "step" in r and "loss" in r and "event" not in r:
            out[r["step"]] = r["loss"]
    return out


@pytest.mark.parametrize("attn,deterministic", [("sdpa_math", True), ("varlen", False)])
def test_t8_resume_equivalence(tmp_path, attn, deterministic):
    """sdpa_math + deterministic mode is the T8 acceptance run. The varlen (FlashAttention) run uses the
    production kernel, whose dq backward is nondeterministic; it measures that effect (same bound)."""
    base = SMALL + [f"run.out_dir={tmp_path}", f"model.attn_backend={attn}",
                    f"train.deterministic={str(deterministic).lower()}"]
    train(load_config(None, base + ["run.name=A", "data.micro_batch_seqs=8"]))
    train(load_config(None, base + ["run.name=B", "data.micro_batch_seqs=8", "train.stop_after_steps=50"]))
    ck = tmp_path / "B" / "checkpoints" / "step_000050"
    assert (ck / "COMPLETE").exists()
    train(load_config(None, base + ["run.name=B", "data.micro_batch_seqs=4", f"run.resume={ck}"]))
    la, lb = _losses(tmp_path / "A"), _losses(tmp_path / "B")
    assert sorted(la) == list(range(1, 101)) and sorted(lb) == list(range(1, 101))
    diffs = {s: abs(la[s] - lb[s]) for s in la}
    worst = max(diffs.values())
    record("T8", attn_backend=attn, deterministic=deterministic, worst_abs_loss_diff=worst, max_diff_first_half=max(diffs[s] for s in range(1, 51)),
           max_diff_after_resume=max(diffs[s] for s in range(51, 101)), loss_step1=la[1], loss_step100=la[100],
           split="A: micro8/accum4; B: micro8/accum4 -> resume micro4/accum8", data="synthetic-markov")
    assert worst < 1e-3, worst
    assert la[100] < la[1] - 0.5  # it actually trained

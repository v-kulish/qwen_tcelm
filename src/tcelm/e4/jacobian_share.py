"""E4 add-on (docs/prereg/E4.md §6; TASK_spark_queue §3.6): Jacobian token-vs-context share.

  python -m tcelm.e4.jacobian_share <model>    -> analysis_cache/e4/<model>/jacobian_share.json (resumable; parts/)

c(l) = |dh^l_t / de_t|_F^2 / sum_{t' <= t} |dh^l_t / de_t'|_F^2 for the state h^l_t, by the X5 Hutchinson estimator:
for a Rademacher u at h^l_t, g = d(u . h^l_t)/de gives E|g_t|^2 = |J_tt|_F^2 and E sum_t' |g_t'|^2 = sum_t' |J_tt'|_F^2.
R = 8 probes per target; c = (mean over probes of the self term) / (mean over probes of the total).
- Tokens: 2,000 = 250 documents of the probe_id eval half x 8 positions drawn uniformly from 64..511 (seeded). Only
  positions <= t matter (causal), so each (target, probe) is the document prefix 0..t as its own varlen segment; the
  embedding output is replaced by e (requires grad) through a forward hook, as in the X5 influence code.
- Also per token and layer: |delta| / |s| with delta = s - b (b = E1's context-free R6 state of the token).
- Report: c per layer (mean, median) and the per-layer Spearman correlation of c with |delta|/|s| over the 2,000
  tokens. Layers: E4's layers except 0 (where c = 1 and delta = 0 by construction).
Each queue stage stops after E4_BUDGET_MIN minutes (default 50) and the next one resumes (per-document parts).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X

OUT = Path("analysis_cache/e4")
LAYERS = [2, 4, 6, 8, 12, 16, 20, 24, 26, 28]
N_DOCS, PER_DOC, R = 250, 8, 8
PROBE_CHUNK = 4  # probes per packed batch (memory)


def targets(cfg) -> list:
    ps = X.probe_sets(cfg)
    rng = X.rng_for(cfg["e1_seed"], "e4/jacobian_share")
    ev = np.flatnonzero(ps["pid_fit_eval"] == "eval")
    docs = np.sort(rng.choice(ev, N_DOCS, replace=False))
    return [(int(d), np.sort(rng.choice(np.arange(64, 512), PER_DOC, replace=False))) for d in docs], ps["pid_tokens"]


def doc_share(model, tok: torch.Tensor, pos: np.ndarray, r6: torch.Tensor, seed: int) -> dict:
    """tok [512]; pos [P] target positions -> {self [L, P], total [L, P], ratio [L, P]}."""
    P = len(pos)
    selfs = torch.zeros(len(LAYERS), P, dtype=torch.float64)
    tots = torch.zeros(len(LAYERS), P, dtype=torch.float64)
    g = torch.Generator(device="cuda").manual_seed(seed)
    for r0 in range(0, R, PROBE_CHUNK):
        nr = min(PROBE_CHUNK, R - r0)
        segs = [(int(t), j) for j, t in enumerate(pos) for _ in range(nr)]  # (target position, target index)
        lens = [t + 1 for t, _ in segs]
        cu = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device="cuda")
        ids = torch.cat([tok[:L] for L in lens]).cuda()
        last = cu[1:].long() - 1
        with torch.no_grad():
            e0 = model.embed_tokens(ids).float()
        e = e0.clone().requires_grad_(True)
        h = model.embed_tokens.register_forward_hook(lambda m, i, o: e.to(o.dtype))
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, cu, max_seqlen=max(lens), return_hidden_layers=LAYERS)
        finally:
            h.remove()
        seg_of = torch.repeat_interleave(torch.arange(len(segs), device="cuda"), torch.tensor(lens, device="cuda"))
        tj = torch.tensor([j for _, j in segs], device="cuda")
        d = e.shape[1]
        for li, l in enumerate(LAYERS):
            u = (torch.randint(0, 2, (len(segs), d), generator=g, device="cuda") * 2 - 1).float()
            s = (out.hidden_layers[l][last].float() * u).sum()
            (gr,) = torch.autograd.grad(s, e, retain_graph=li < len(LAYERS) - 1)
            sq = gr.float().pow(2).sum(-1)  # [N]
            tot = torch.zeros(len(segs), device="cuda").index_add_(0, seg_of, sq)
            slf = sq[last]
            selfs[li].index_add_(0, tj.cpu(), slf.double().cpu())
            tots[li].index_add_(0, tj.cpu(), tot.double().cpu())
        del out, e
    # |delta| / |s| on the full document (no grad)
    with torch.no_grad():
        hs = X.forward_states(model, tok[None], layers=LAYERS)[0].float()  # [512, L, d]
        b = r6[tok[torch.as_tensor(pos)]].float().cuda()  # [P, n_layers+1, d] -> select LAYERS
        sv = hs[torch.as_tensor(pos)]  # [P, L, d]
        bl = b[:, LAYERS]
        ratio = ((sv - bl).norm(dim=-1) / sv.norm(dim=-1)).T.double().cpu()  # [L, P]
    return {"self": (selfs / R).numpy(), "total": (tots / R).numpy(), "ratio": ratio.numpy()}


def run(model_id: str, budget_s: float):
    from scipy.stats import spearmanr

    t0 = time.time()
    cfg = X.load_cfg()
    parts = OUT / model_id / "jacobian_share_parts"
    parts.mkdir(parents=True, exist_ok=True)
    tg, toks = targets(cfg)
    model = X.load_model(cfg, model_id)
    for p in model.parameters():
        p.requires_grad_(False)
    r6 = torch.load(Path(cfg["cache_dir"]) / model_id / "r6.pt", map_location="cpu", weights_only=False)
    r6 = r6 if isinstance(r6, torch.Tensor) else r6["b"]  # [vocab, 29, d]
    done_now = 0
    for d, pos in tg:
        f = parts / f"{d}.npz"
        if f.exists():
            continue
        if done_now and time.time() - t0 > budget_s:
            print(f"{model_id}: {len(list(parts.glob('*.npz')))} of {len(tg)} documents; resume in the next stage")
            return None
        res = doc_share(model, torch.from_numpy(toks[d].astype(np.int64)), pos, r6, seed=d)
        np.savez(f, pos=pos, **res)
        done_now += 1
    arr = [np.load(parts / f"{d}.npz") for d, _ in tg]
    slf = np.concatenate([a["self"] for a in arr], 1)
    tot = np.concatenate([a["total"] for a in arr], 1)
    rat = np.concatenate([a["ratio"] for a in arr], 1)
    c = slf / tot
    out = {"model": model_id, "layers": LAYERS, "n_tokens": int(c.shape[1]), "R": R, "per_layer": {}}
    for li, l in enumerate(LAYERS):
        rho, pval = spearmanr(c[li], rat[li])
        out["per_layer"][str(l)] = {"c_mean": float(c[li].mean()), "c_median": float(np.median(c[li])),
                                    "c_q10_q90": [float(np.quantile(c[li], 0.1)), float(np.quantile(c[li], 0.9))],
                                    "delta_over_s_mean": float(rat[li].mean()),
                                    "spearman_c_vs_delta_over_s": float(rho), "spearman_p": float(pval)}
    out["seconds_last_stage"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    m = sys.argv[1]
    dst = OUT / m / "jacobian_share.json"
    if dst.exists():
        print(f"skip {dst}")
        sys.exit(0)
    r = run(m, 60 * float(os.environ.get("E4_BUDGET_MIN", 50)))
    if r is not None:
        from tcelm.utils import env_fingerprint

        r["provenance"] = env_fingerprint()
        dst.write_text(json.dumps(r, indent=1))
        print(json.dumps({l: (round(v["c_mean"], 3), round(v["spearman_c_vs_delta_over_s"], 3))
                          for l, v in r["per_layer"].items()}))

"""E7 phase B: energy models V1 / V2, scoring, reranking proxy and metrics (docs/prereg/E7.md, with the N11 amendment;
docs/TASK_spark_queue_E4_E7_R1.md §4.3-4.6). Starts only after reports/E7_phaseA_data.md is committed.

  python -m tcelm.e7.energy prep                     mu, A1, N11 ridge -> data/e7/v2_prep.pt
  python -m tcelm.e7.energy feats <split> <chunk>    V2 features of every candidate (baseline states; frozen)
  python -m tcelm.e7.energy train <v1|v2>            resumable; stops after E7_BUDGET_MIN minutes (default 50)
  python -m tcelm.e7.energy score <v1|v2> <split>    energies of every candidate of val / test / ood
  python -m tcelm.e7.energy rerank <split>           reranking proxy (test / ood)
  python -m tcelm.e7.energy report                   metrics, G6, figures -> reports/E7_metrics.json, reports/figures

Candidates per context (candidate_list; the same order as tcelm.e7.candidates.stage_logprob, checked against it):
gold, T1, T2, T3, T5, T6 (if any), the T4 samples not equal to the gold, then (test) the 4 held-out samples.

V2 trajectory features (prereg §3 + N11), from the baseline s0_10B_d's own layer-24 states h of context + block:
  z = P(RMSNorm(h) - mu) with E2's fixed orthonormal P (seed 20261203), computed by E2's own FutureStateLoss methods
  (_src, proj); mu = mean of RMSNorm(h) over the training contexts' 256 positions. No L2 normalization.
  - mean and variance of z over the block (positions 256-271)                             2 x 256
  - speed: mean, max and std of |z_{t+1} - z_t| within the block (15 steps)                3
  - field residual: sum over the 15 in-block steps of |P(r_t / rms(h_{t+1}))|, r_t the X3 residual
    w_{t+1} - A1 w_t in E1's whitened layer-24 coordinates w = R4(h), mapped back to the residual stream by the
    pseudo-inverse of R4 (U_k Lambda_k^1/2) and through the same normalization and projection as z                1
  - boundary compatibility: cos(z_255, z_256)                                                1
  - N11: cos(mean block z, m_255); |mean block z - m_255 B8| (ridge m_t -> z_{t+8}, X2's form, fitted on training
    contexts); |m_271 - m_255| (m continued over the block); m the causal running mean of z, gamma 0.95, m_0 = z_0  3
Energy model: a copy of s0_10B_d (our model code), layers 21-28 trainable; embedding, layers 1-20 and the final norm
frozen. Head: MLP (1024 [+ 520 standardized features] -> 1024 -> 1, SiLU) on the final hidden state at the block's
last token. InfoNCE over gold + 7 negatives drawn uniformly without replacement from the context's T1-T5 candidates
(T6 never in training); 2 epochs, AdamW (LR 1e-4 layers, 1e-3 head; torch defaults otherwise), constant LR, batch 8
contexts x 8 candidates, bf16 autocast, seed 0. Score = -E.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.analysis import extract as X

D = Path("data/e7")
RUNS = Path("runs/e7")
CTX, BLK, SEQ = 256, 16, 272
GAMMA = 0.95
FEAT_CHUNK = 3000  # contexts per feats stage
PROPOSAL = "s0_10B_d"
PROJ_SEED = 20261203
NEG_TYPES = ("t1", "t2", "t3", "t5", "t4")
KINDS = ("gold", "t1", "t2", "t3", "t5", "t6", "t4", "heldout")
N_FEAT = 2 * 256 + 3 + 1 + 1 + 3


# ===================================================================================== candidates
def pool():
    z = np.load(D / "pool.npz")
    return z["tokens"].astype(np.int64), z["split"]


def candidate_list(split: str) -> dict:
    """owner (pool row), kind, block [n, 16]: the order of tcelm.e7.candidates.stage_logprob."""
    _, sp = pool()
    idx = np.flatnonzero(sp == split)
    c = dict(np.load(D / "candidates.npz"))  # arrays loaded once (NpzFile indexing re-reads each time)
    t4 = {}
    for f in sorted(D.glob(f"t4_{split}_*.npz")):
        z = dict(np.load(f))
        t4.update({int(i): (z["t4"][j], z["heldout"][j] if "heldout" in z else None) for j, i in enumerate(z["idx"])})
    blocks, owner, kinds = [], [], []
    for i in idx:
        for k in ("gold", "t1", "t2", "t3", "t5", "t6"):
            b = c[k][i]
            if (b >= 0).all() and (k != "t6" or c["has_t6"][i]):
                blocks.append(b); owner.append(i); kinds.append(k)
        if i in t4:
            for b in t4[i][0]:
                if (b == c["gold"][i]).all():
                    continue
                blocks.append(b); owner.append(i); kinds.append("t4")
            if t4[i][1] is not None:
                for b in t4[i][1]:
                    blocks.append(b); owner.append(i); kinds.append("heldout")
    return {"owner": np.asarray(owner), "kind": np.asarray(kinds), "block": np.asarray(blocks, dtype=np.int64)}


def sequences(toks: np.ndarray, owner: np.ndarray, block: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([toks[owner, :CTX], block], 1))


def forward(model, seq: torch.Tensor, layers=()):
    B = seq.shape[0]
    ids = seq.reshape(-1).cuda()
    cu = torch.arange(0, B * SEQ + 1, SEQ, dtype=torch.int32, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(ids, cu, max_seqlen=SEQ, return_hidden_layers=list(layers))


# ===================================================================================== V2 features
def e2_projector(d: int = 1024, mu: torch.Tensor | None = None):
    """E2's own target-space code: FutureStateLoss with source_norm, center and the fixed orthonormal P (seed
    20261203). mu is installed so that the bias-corrected running mean equals it (mu_hat = mu)."""
    from types import SimpleNamespace

    from tcelm.e2.future_state import FutureStateLoss

    fs = FutureStateLoss(SimpleNamespace(d_model=d, n_layers=28), source_layer=24, proj_dim=256, horizons=[1],
                         predictor_width=8, source_norm=True, center=True, proj_init="orthonormal",
                         proj_seed=PROJ_SEED, proj_trainable=False)
    if mu is not None:
        with torch.no_grad():
            fs.mu.copy_(mu.float() * (1.0 - fs.center_decay))
            fs.mu_updates.fill_(1)
    return fs


def project(fs, h: torch.Tensor) -> torch.Tensor:
    """z = P(RMSNorm(h) - mu): E2's _src then proj, exactly."""
    return fs.proj(fs._src(h))


def rm_weights(n: int, gamma: float = GAMMA, device="cuda") -> torch.Tensor:
    """Weights w [n] with m_{n-1} = sum_t w_t z_t for m_0 = z_0, m_t = gamma m_{t-1} + (1 - gamma) z_t."""
    t = torch.arange(n, device=device, dtype=torch.float64)
    w = (1 - gamma) * gamma ** (n - 1 - t)
    w[0] = gamma ** (n - 1)
    return w.float()


def v2_features(h: torch.Tensor, fs, prep: dict) -> torch.Tensor:
    """h [B, 272, d] layer-24 states (float) -> features [B, N_FEAT]."""
    z = project(fs, h)  # [B, 272, 256]
    blk = z[:, CTX:SEQ]
    f_mean, f_var = blk.mean(1), blk.var(1, unbiased=False)
    steps = (blk[:, 1:] - blk[:, :-1]).norm(dim=-1)  # [B, 15]
    speed = torch.stack([steps.mean(1), steps.amax(1), steps.std(1, unbiased=False)], 1)
    w = (h - prep["r4_shift"]) @ prep["r4_T"]  # [B, 272, 256] whitened
    r = w[:, CTX + 1:SEQ] - w[:, CTX:SEQ - 1] @ prep["A1"].T  # residuals of the 15 in-block steps
    dh = r @ prep["r4_pinv"]  # back to the residual stream [B, 15, d]
    rms = h[:, CTX + 1:SEQ].float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()  # RMSNorm's scale (eps as F.rms_norm ~0)
    field = fs.proj(dh / rms).norm(dim=-1).sum(1, keepdim=True)
    boundary = F.cosine_similarity(z[:, CTX - 1], z[:, CTX], dim=-1)[:, None]
    m255 = torch.einsum("t,btk->bk", prep["rm_w"], z[:, :CTX])
    m271 = GAMMA ** BLK * m255 + torch.einsum("t,btk->bk", prep["rm_w_blk"], blk)
    bmean = f_mean
    n11 = torch.stack([F.cosine_similarity(bmean, m255, dim=-1), (bmean - m255 @ prep["B8"]).norm(dim=-1),
                       (m271 - m255).norm(dim=-1)], 1)
    return torch.cat([f_mean, f_var, speed, field, boundary, n11], 1)


def load_prep(device="cuda") -> dict:
    p = torch.load(D / "v2_prep.pt", weights_only=False)
    out = {k: (v.to(device).float() if torch.is_tensor(v) else v) for k, v in p.items()}
    out["rm_w"] = rm_weights(CTX, device=device)
    t = torch.arange(BLK, device=device, dtype=torch.float64)
    out["rm_w_blk"] = ((1 - GAMMA) * GAMMA ** (BLK - 1 - t)).float()
    return out


@torch.no_grad()
def stage_prep():
    """mu (training contexts, positions 0-255), A1 (X3, layer 24, refitted from E1's stored coordinates exactly as
    fit_x3), the R4 maps, and the N11 ridge B8 (m_t -> z_{t+8}, gamma 0.95, positions 32-247 of training contexts,
    lambda by val R^2 as X2/N7)."""
    from tcelm.analysis.dynamics import OFFSETS, _fit_A, _load, dyn_dir
    from tcelm.analysis.representations import affine
    from tcelm.analysis.two_timescale import LAMS, ridge

    t0 = time.time()
    cfg = X.load_cfg()
    toks, sp = pool()
    model = X.load_model(cfg, PROPOSAL)
    # mu
    tr = np.flatnonzero(sp == "train")
    s1 = torch.zeros(1024, dtype=torch.float64, device="cuda")
    n = 0
    for s in range(0, len(tr), 128):
        h = X.forward_states(model, torch.from_numpy(toks[tr[s:s + 128], :CTX]), layers=[24])[:, :, 0].float()
        s1 += F.rms_norm(h, (h.shape[-1],)).sum((0, 1)).double()
        n += h.shape[0] * h.shape[1]
    mu = (s1 / n).float()
    fs = e2_projector(mu=mu).cuda()
    # A1 in E1's whitened coordinates (X3 layer 24)
    tfs = torch.load(Path(cfg["cache_dir"]) / PROPOSAL / "transforms.pt", weights_only=False)
    shift, T = [t.float() for t in affine(tfs[24], "R4", "cuda")]
    lam = tfs[24]["eigvals"][:256].clamp(min=0).double()
    pinv = (tfs[24]["eigvecs"][:, :256].double() * lam.sqrt()).T.float().cuda()  # [256, d]: w @ pinv = h - shift
    out = dyn_dir(cfg, PROPOSAL)
    li = cfg["probes"]["f3_target_layers"].index(24)
    A1, lam1 = _fit_A(_load(out, "z", "train", li, OFFSETS.index(0)), _load(out, "z", "train", li, OFFSETS.index(1)),
                      cfg["probes"]["l2"], _load(out, "z", "val", li, OFFSETS.index(0)),
                      _load(out, "z", "val", li, OFFSETS.index(1)))
    # N11 ridge m_t -> z_{t+8} in the E2 space
    rng = X.rng_for(PROJ_SEED, "e7/n11_ridge")
    sets = {"train": np.sort(rng.choice(tr, 5000, replace=False)),
            "val": np.sort(rng.choice(np.flatnonzero(sp == "val"), 1000, replace=False))}
    xy = {}
    for name, rows in sets.items():
        xs, ys = [], []
        for s in range(0, len(rows), 128):
            h = X.forward_states(model, torch.from_numpy(toks[rows[s:s + 128], :CTX]), layers=[24])[:, :, 0].float()
            z = project(fs, h)
            m = torch.empty_like(z)
            m[:, 0] = z[:, 0]
            for t in range(1, CTX):
                m[:, t] = GAMMA * m[:, t - 1] + (1 - GAMMA) * z[:, t]
            xs.append(m[:, 32:CTX - 8].reshape(-1, 256)), ys.append(z[:, 40:CTX].reshape(-1, 256))
        xy[name] = (torch.cat(xs), torch.cat(ys))
    B8, r2_val = ridge(xy["train"][0], xy["train"][1], xy["val"][0], xy["val"][1])
    prep = {"mu": mu.cpu(), "r4_shift": shift.cpu(), "r4_T": T.cpu(), "r4_pinv": pinv.cpu(), "A1": A1.float().cpu(),
            "A1_lambda": float(lam1), "B8": B8.cpu(), "B8_val_r2": float(r2_val), "proj_weight": fs.proj.weight.cpu(),
            "proj_seed": PROJ_SEED, "gamma": GAMMA, "n_mu_positions": int(n)}
    torch.save(prep, D / "v2_prep.pt")
    rec = {k: v for k, v in prep.items() if not torch.is_tensor(v)}
    rec["seconds"] = round(time.time() - t0, 1)
    (D / "v2_prep.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


@torch.no_grad()
def stage_feats(split: str, chunk: int, batch: int = 128):
    out = D / f"feats_{split}_{chunk:02d}.npz"
    if out.exists():
        return print(f"skip {out}")
    t0 = time.time()
    toks, _ = pool()
    cl = candidate_list(split)
    ctxs = np.unique(cl["owner"])[chunk * FEAT_CHUNK:(chunk + 1) * FEAT_CHUNK]
    if not len(ctxs):
        return print(f"no contexts in {split} chunk {chunk}")
    rows = np.flatnonzero(np.isin(cl["owner"], ctxs))
    prep = load_prep()
    fs = e2_projector(mu=prep["mu"]).cuda()
    model = X.load_model(X.load_cfg(), PROPOSAL)
    feats = np.zeros((len(rows), N_FEAT), dtype=np.float32)
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]
        o = forward(model, sequences(toks, cl["owner"][r], cl["block"][r]), layers=[24])
        h = o.hidden_layers[24].float().view(len(r), SEQ, -1)
        feats[s:s + batch] = v2_features(h, fs, prep).cpu().numpy()
    assert np.isfinite(feats).all()
    np.savez(out, rows=rows, feats=feats)
    print(f"{out}: {len(rows)} candidates of {len(ctxs)} contexts in {time.time() - t0:.0f} s")


def load_feats(split: str) -> np.ndarray:
    n = len(candidate_list(split)["owner"])
    f = np.full((n, N_FEAT), np.nan, dtype=np.float32)
    for p in sorted(D.glob(f"feats_{split}_*.npz")):
        z = np.load(p)
        f[z["rows"]] = z["feats"]
    return f


# ===================================================================================== energy model
class EnergyHead(nn.Module):
    def __init__(self, d: int = 1024, n_feat: int = 0):
        super().__init__()
        self.n_feat = n_feat
        self.mlp = nn.Sequential(nn.Linear(d + n_feat, 1024), nn.SiLU(), nn.Linear(1024, 1))
        self.register_buffer("f_mean", torch.zeros(n_feat))
        self.register_buffer("f_std", torch.ones(n_feat))

    def forward(self, h: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        if self.n_feat:
            h = torch.cat([h.float(), (feats.float() - self.f_mean) / self.f_std], -1)
        return self.mlp(h.float()).squeeze(-1)


def info_nce(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """scores [B, K] (higher = better), the gold in column 0; mask [B, K] False for missing candidates."""
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))


FIRST_TRAINABLE = 20  # layers 21-28 (1-based) = indices 20..27


def freeze_for_energy(model, first_trainable: int = FIRST_TRAINABLE) -> list:
    """Everything frozen except decoder layers [first_trainable:]; returns the trainable parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for layer in model.layers[first_trainable:]:
        for p in layer.parameters():
            p.requires_grad_(True)
            params.append(p)
    return params


def frozen_fingerprint(model) -> str:
    from tcelm.utils import tensor_fingerprint

    return tensor_fingerprint(sorted((n, p.detach()) for n, p in model.named_parameters() if not p.requires_grad))


def export_fingerprint() -> str:
    """sha256 over the proposal export's weight files (the proposal model must stay untouched)."""
    import hashlib

    exp = Path(X.resolve_export(X.load_cfg()["models"][PROPOSAL]))
    h = hashlib.sha256()
    for f in sorted(exp.glob("*.safetensors")):
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
    return h.hexdigest()


def build(variant: str):
    model = X.load_model(X.load_cfg(), PROPOSAL)
    params = freeze_for_energy(model)
    head = EnergyHead(model.cfg.d_model, N_FEAT if variant == "v2" else 0).cuda()
    return model, params, head


def score_batch(model, head, seq: torch.Tensor, feats: torch.Tensor | None) -> torch.Tensor:
    """-E for each sequence [B, 272]."""
    o = forward(model, seq)
    h = o.hidden.view(seq.shape[0], SEQ, -1)[:, -1]
    return -head(h, feats)


def stage_train(variant: str, budget_min: float | None = None):
    budget = 60 * float(budget_min or os.environ.get("E7_BUDGET_MIN", 50))
    rd = RUNS / variant
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "final.pt").exists():
        return print(f"{variant}: training finished")
    t0 = time.time()
    torch.manual_seed(0)
    toks, _ = pool()
    cl = candidate_list("train")
    feats = load_feats("train") if variant == "v2" else None
    if feats is not None:
        assert np.isfinite(feats).all(), "missing training features"
    by_ctx = {}
    for j, (o, k) in enumerate(zip(cl["owner"], cl["kind"])):
        e = by_ctx.setdefault(int(o), {"gold": None, "neg": []})
        if k == "gold":
            e["gold"] = j
        elif k in NEG_TYPES:
            e["neg"].append(j)
    ctx_ids = np.asarray(sorted(by_ctx))
    model, params, head = build(variant)
    if feats is not None:
        head.f_mean.copy_(torch.from_numpy(feats.mean(0)))
        head.f_std.copy_(torch.from_numpy(feats.std(0)).clamp(min=1e-6))
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-4}, {"params": head.parameters(), "lr": 1e-3}])
    steps_per_epoch = math.ceil(len(ctx_ids) / 8)
    total = 2 * steps_per_epoch
    step = 0
    ck = rd / "ckpt.pt"
    fp0 = {"frozen": frozen_fingerprint(model), "export": export_fingerprint()}
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model_trainable"], strict=False)
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        assert st["fp"]["frozen"] == fp0["frozen"], "frozen parameters changed"
        fp0 = st["fp"]
    log = (rd / "metrics.jsonl").open("a")
    model.train()
    while step < total:
        ep, i = divmod(step, steps_per_epoch)
        perm = np.random.default_rng([0, ep]).permutation(ctx_ids)
        batch = perm[i * 8:(i + 1) * 8]
        rng = np.random.default_rng([0, ep, i])
        rows, mask = [], []
        for c in batch:
            e = by_ctx[int(c)]
            neg = rng.choice(e["neg"], size=min(7, len(e["neg"])), replace=False).tolist()
            r = [e["gold"]] + neg + [e["gold"]] * (7 - len(neg))
            rows += r
            mask.append([True] * (1 + len(neg)) + [False] * (7 - len(neg)))
        rows = np.asarray(rows)
        f = torch.from_numpy(feats[rows]).cuda() if feats is not None else None
        s = score_batch(model, head, sequences(toks, cl["owner"][rows], cl["block"][rows]), f).view(len(batch), 8)
        m = torch.tensor(mask, device="cuda")
        loss = info_nce(s, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % 50 == 0 or step == total:
            acc = float((s.masked_fill(~m, float("-inf")).argmax(1) == 0).float().mean())
            log.write(json.dumps({"step": step, "epoch": ep, "loss": float(loss), "acc": acc,
                                  "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            log.flush()
        if step % 500 == 0 or step == total or time.time() - t0 > budget:
            trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save({"model_trainable": trainable, "head": head.state_dict(), "opt": opt.state_dict(),
                        "step": step, "fp": fp0}, ck)
            if time.time() - t0 > budget and step < total:
                return print(f"{variant}: stopped at step {step}/{total} (budget); resume with the next stage")
    fp1 = {"frozen": frozen_fingerprint(model), "export": export_fingerprint()}
    assert fp1 == fp0, f"frozen parameters or the proposal export changed: {fp0} -> {fp1}"
    trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save({"model_trainable": trainable, "head": head.state_dict(), "steps": total, "fp": fp1}, rd / "final.pt")
    (rd / "train.json").write_text(json.dumps({"variant": variant, "steps": total, "fingerprints": fp1,
                                               "frozen_unchanged": True, "proposal_unchanged": True}, indent=1))
    print(f"{variant}: finished {total} steps")


@torch.no_grad()
def stage_score(variant: str, split: str, batch: int = 128):
    out = D / f"energy_{variant}_{split}.npz"
    if out.exists():
        return print(f"skip {out}")
    toks, _ = pool()
    cl = candidate_list(split)
    model, _, head = build(variant)
    st = torch.load(RUNS / variant / "final.pt", weights_only=False)
    model.load_state_dict(st["model_trainable"], strict=False)
    head.load_state_dict(st["head"])
    model.eval(), head.eval()
    feats = load_feats(split) if variant == "v2" else None
    sc = np.zeros(len(cl["owner"]), dtype=np.float32)
    for s in range(0, len(sc), batch):
        r = np.arange(s, min(s + batch, len(sc)))
        f = torch.from_numpy(feats[r]).cuda() if feats is not None else None
        sc[r] = score_batch(model, head, sequences(toks, cl["owner"][r], cl["block"][r]), f).float().cpu().numpy()
    np.savez(out, owner=cl["owner"], kind=cl["kind"], score=sc)
    print(split, variant, {k: float(sc[cl["kind"] == k].mean()) for k in KINDS if (cl["kind"] == k).any()})


# ===================================================================================== metrics
def scores(split: str, alpha: dict | None = None) -> dict:
    """{variant: score array} aligned with candidate_list(split): V0 (sum and mean of log p), V1, V2, V3 (on V2's E
    and on V1's E, alpha tuned on val)."""
    cl = candidate_list(split)
    lp = np.load(D / f"logprob_{split}.npz")
    assert (lp["owner"] == cl["owner"]).all() and (lp["kind"] == cl["kind"]).all(), "logprob order mismatch"
    out = {"V0": lp["logprob"].astype(np.float64), "V0_mean": lp["logprob"].astype(np.float64) / BLK}
    for v in ("v1", "v2"):
        p = D / f"energy_{v}_{split}.npz"
        if p.exists():
            e = np.load(p)
            assert (e["owner"] == cl["owner"]).all()
            out[v.upper()] = e["score"].astype(np.float64)
    for v in ("V1", "V2"):
        if v in out and alpha is not None:
            out[f"V3_{v}"] = out[v] + alpha[v] * out["V0"]
    return out


def ranking(owner, kind, s, neg_kinds=("t1", "t2", "t3", "t5", "t4")) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per context: (context ids, gold ranked first, reciprocal rank) over gold + its negatives of neg_kinds."""
    ids, first, rr = [], [], []
    order = np.argsort(owner, kind="stable")
    o, k, sc = owner[order], kind[order], s[order]
    starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(o)]):
        kk, ss = k[a:b], sc[a:b]
        g = ss[kk == "gold"]
        neg = ss[np.isin(kk, neg_kinds)]
        if len(g) != 1 or not len(neg):
            continue
        rank = 1 + int((neg > g[0]).sum()) + 0.5 * int((neg == g[0]).sum())
        ids.append(o[a]), first.append(rank == 1), rr.append(1.0 / rank)
    return np.asarray(ids), np.asarray(first, dtype=float), np.asarray(rr)


def two_way(owner, kind, s, neg_kind) -> tuple[np.ndarray, np.ndarray]:
    """Per context with negatives of neg_kind: share of them the gold beats (ties 0.5)."""
    ids, acc = [], []
    order = np.argsort(owner, kind="stable")
    o, k, sc = owner[order], kind[order], s[order]
    starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(o)]):
        kk, ss = k[a:b], sc[a:b]
        g, neg = ss[kk == "gold"], ss[kk == neg_kind]
        if len(g) != 1 or not len(neg):
            continue
        ids.append(o[a]), acc.append(float(((g[0] > neg) + 0.5 * (g[0] == neg)).mean()))
    return np.asarray(ids), np.asarray(acc)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(x: np.ndarray, n: int = 1000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def ece_two_way(owner, kind, s, neg_kind, bins: int = 10) -> float:
    """Calibration of the pairwise probability sigma(s_gold - s_neg) of the predicted winner (gold vs each negative
    of the type, both orders count once): expected calibration error over 10 bins."""
    p, y = [], []
    gold = {o: v for o, k, v in zip(owner, kind, s) if k == "gold"}
    for o, k, v in zip(owner, kind, s):
        if k == neg_kind and o in gold:
            q = 1 / (1 + np.exp(-(gold[o] - v)))
            p.append(max(q, 1 - q)), y.append(float((q >= 0.5)))
    p, y = np.asarray(p), np.asarray(y)
    if not len(p):
        return float("nan")
    b = np.minimum((p - 0.5) / 0.5 * bins, bins - 1).astype(int)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def tune_alpha() -> dict:
    """V3 alpha per energy variant on val (ranking accuracy over T1-T5), from {0, 0.1, 0.3, 1, 3, 10}."""
    cl = candidate_list("val")
    sc = scores("val")
    out = {}
    for v in ("V1", "V2"):
        if v not in sc:
            continue
        best = max((float(ranking(cl["owner"], cl["kind"], sc[v] + a * sc["V0"])[1].mean()), -a, a)
                   for a in (0, 0.1, 0.3, 1, 3, 10))
        out[v] = best[2]
    return out


@torch.no_grad()
def stage_rerank(split: str):
    """For each context: the best of its T4 samples by each score; NLL of the next 32 gold tokens (272-303) under
    s0_10B_d given context + chosen block. References: the gold block and a seeded random T4 sample."""
    from tcelm.model.loss import token_logprobs

    out = D / f"rerank_{split}.json"
    if out.exists():
        return print(f"skip {out}")
    toks, _ = pool()
    cl = candidate_list(split)
    alpha = tune_alpha()
    sc = scores(split, alpha)
    sc.pop("V0_mean")
    t4 = cl["kind"] == "t4"
    gold = {o: j for j, (o, k) in enumerate(zip(cl["owner"], cl["kind"])) if k == "gold"}
    rng = np.random.default_rng([PROJ_SEED, 7])
    owners = np.unique(cl["owner"][t4])
    choice = {"gold_block": np.asarray([gold[o] for o in owners])}
    rows_by = {o: np.flatnonzero(t4 & (cl["owner"] == o)) for o in owners}
    choice["random_t4"] = np.asarray([rng.choice(rows_by[o]) for o in owners])
    for v, s in sc.items():
        choice[v] = np.asarray([rows_by[o][np.argmax(s[rows_by[o]])] for o in owners])
    model = X.load_model(X.load_cfg(), PROPOSAL)
    L = CTX + BLK + 32
    res = {"split": split, "alpha": alpha, "n_contexts": int(len(owners)), "nll_next32": {}}
    per = {}
    for v, rows in choice.items():
        nll = np.zeros(len(rows))
        for s in range(0, len(rows), 64):
            r = rows[s:s + 64]
            o = cl["owner"][r]
            seq = torch.from_numpy(np.concatenate([toks[o, :CTX], cl["block"][r], toks[o, CTX + BLK:L]], 1))
            B = len(r)
            ids = seq.reshape(-1).cuda()
            cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
            lab = torch.full_like(seq, -100)
            lab[:, CTX + BLK - 1:L - 1] = seq[:, CTX + BLK:L]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o_ = model(ids, cu, max_seqlen=L)
                nl, _, _ = token_logprobs(o_.hidden, model.output_weight, lab.reshape(-1).cuda(), bias=model.logit_bias())
            nll[s:s + 64] = nl.float().view(B, L)[:, CTX + BLK - 1:L - 1].mean(1).cpu().numpy()
        per[v] = nll
        res["nll_next32"][v] = boot_ci(nll)
    res["paired_vs_random_t4"] = {v: boot_ci(per[v] - per["random_t4"]) for v in per if v != "random_t4"}
    np.savez(D / f"rerank_{split}.npz", owners=owners, **{f"nll_{k}": v for k, v in per.items()})
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["nll_next32"]))


def stage_report():
    """Metrics for every available variant (V0 always; V1 / V2 / V3 once scored) and the G6 verdict."""
    alpha = tune_alpha()
    res = {"alpha_V3": alpha, "splits": {}}
    per_ctx = {}
    for split in ("test", "ood"):
        cl = candidate_list(split)
        sc = scores(split, alpha)
        ent = {}
        for v, s in sc.items():
            ids, first, rr = ranking(cl["owner"], cl["kind"], s)
            e = {"ranking_accuracy": boot_ci(first), "mrr": boot_ci(rr), "auroc": {}, "two_way": {}, "margin": {},
                 "ece_two_way": {}}
            pos = s[cl["kind"] == "gold"]
            gold = {o: x for o, k, x in zip(cl["owner"], cl["kind"], s) if k == "gold"}
            for k in ("t1", "t2", "t3", "t4", "t5", "t6", "heldout"):
                neg = s[cl["kind"] == k]
                if not len(neg):
                    continue
                e["auroc"][k] = auroc(pos, neg)
                tid, tacc = two_way(cl["owner"], cl["kind"], s, k)
                e["two_way"][k] = boot_ci(tacc)
                per_ctx[(split, v, k)] = dict(zip(tid.tolist(), tacc.tolist()))
                mg = np.asarray([gold[o] - x for o, kk, x in zip(cl["owner"], cl["kind"], s) if kk == k and o in gold])
                e["margin"][k] = {q: float(np.quantile(mg, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
                e["ece_two_way"][k] = ece_two_way(cl["owner"], cl["kind"], s, k)
            ent[v] = e
        res["splits"][split] = ent

    def paired(split, a, b, k):
        pa, pb = per_ctx.get((split, a, k)), per_ctx.get((split, b, k))
        if pa is None or pb is None:
            return None
        common = sorted(set(pa) & set(pb))
        return boot_ci(np.asarray([pa[c] - pb[c] for c in common]))

    g6 = {}
    for k in ("t6", "heldout"):
        for split in ("test", "ood"):
            for base in ("V0", "V1"):
                g6[f"{k}/{split}/V2-{base}"] = paired(split, "V2", base, k)
    beats = lambda key: g6.get(key) is not None and g6[key][1] > 0
    cond = {k: beats(f"{k}/test/V2-V0") and beats(f"{k}/test/V2-V1") for k in ("t6", "heldout")}
    ood = {k: beats(f"{k}/ood/V2-V0") and beats(f"{k}/ood/V2-V1") for k in ("t6", "heldout")}
    res["g6"] = {"paired_two_way_differences": g6, "i_t6": cond["t6"], "ii_heldout": cond["heldout"],
                 "ood_on_one_of_them": any(cond[k] and ood[k] for k in cond),
                 "pass": cond["t6"] and cond["heldout"] and any(cond[k] and ood[k] for k in cond),
                 "note": "the held-out generator exists only for test contexts, so the OOD part rests on T6"}
    from tcelm.utils import env_fingerprint

    res["provenance"] = env_fingerprint()
    Path("reports/E7_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["g6"], indent=1))


if __name__ == "__main__":
    st = sys.argv[1]
    {"prep": lambda: stage_prep(), "feats": lambda: stage_feats(sys.argv[2], int(sys.argv[3])),
     "train": lambda: stage_train(sys.argv[2]), "score": lambda: stage_score(sys.argv[2], sys.argv[3]),
     "rerank": lambda: stage_rerank(sys.argv[2]), "report": lambda: stage_report()}[st]()

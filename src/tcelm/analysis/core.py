"""E1 core pass for one model (TASK_P6_E1 §7.1-7.3, 7.5 inputs; §8.2 streaming).

  python -m tcelm.analysis.core <model_id> [--max-docs N] [--out DIR]

Pass 1 (probe_id fit half): per-layer mean and covariance -> representations R1-R5 (transforms.pt).
R6: context-free states b_l(w) for all tokens (r6.pt, BF16, kept for the main models; E4 reuses it).
Pass 2 (probe_id eval half, positions t >= 1 unless stated):
  - moments of states, of displacements delta = s - b(x_t), of velocities v_t = s_t - s_{t-1} (all t >= 1, by type
    of x_t, by pair (x_{t-1}, x_t)), and per-type / per-pair sums (eta^2)
  - per-position scalars: |v| and curvature cos(v_t, v_{t+1}) in R1/R3/R2-256/R4; displacement norms and cosines
    in R1/R3 (scalars.npz; the velocity-artifact regressions and bootstrap CIs read it)
  - mean state norm and norm by position bucket (R0, all t), per-document state sums, the anchor sample
    (cross-model comparisons, anisotropy, within/across-document similarity) and the self-similarity sample
Pass 3 (probe_ood): moments (spectra) and an OOD anchor sample (anisotropy).
All metrics that only need these accumulators are finalized here (core.json); cross-model and regression metrics
are computed by stability.py / velocity.py from the cached arrays.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.analysis.representations import REPS, affine, cov_in, fit_layer, rep_dim, second_moment_in
from tcelm.analysis.stats import Moments, eigh_desc, eta_squared, spectrum_summary, variance_summary
from tcelm.utils import atomic_write_json, env_fingerprint

VEL_REPS = ["R1", "R3", "R2-256", "R4"]
DISP_REPS = ["R1", "R3"]
BUCKETS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512)]


def model_dir(cfg, model_id) -> Path:
    return Path(cfg["cache_dir"]) / model_id


def velocities(S_full: torch.Tensor) -> torch.Tensor:
    """S_full [n_docs, L, ...] (each row one document from position 0) -> v [n_docs, L-1, ...] with v[:, i] =
    s_{i+1} - s_i, i.e. v_t for t = 1..L-1. Rows are documents, so no velocity spans a document start, and t = 0
    has no velocity (TASK_P6_E1 test A7)."""
    return S_full[:, 1:].float() - S_full[:, :-1].float()


def position_samples(cfg: dict, ps: dict, eval_idx: np.ndarray, L: int):
    """Fixed samples over eval-half positions t >= 1 (same for every model): anchors, self-similarity occurrences."""
    seed = cfg["e1_seed"]
    n_pos = len(eval_idx) * (L - 1)
    rng = X.rng_for(seed, "anchors")
    anchors = np.sort(rng.choice(n_pos, size=min(cfg["samples"]["anchors"], n_pos), replace=False))
    # self-similarity: types with >= 20 occurrences, 10 deciles of training frequency, 50 types each, 20 occurrences
    toks = ps["pid_tokens"][eval_idx][:, 1:].reshape(-1)
    doc_of = np.repeat(np.arange(len(eval_idx)), L - 1)
    cnt = np.bincount(toks, minlength=49152)
    s = cfg["samples"]["selfsim"]
    elig = np.flatnonzero(cnt >= s["min_occurrences"])
    freq = np.load(cfg["data"]["unigram"])["all"][elig]
    order = elig[np.argsort(freq, kind="stable")]
    deciles = np.array_split(order, 10)
    rng = X.rng_for(seed, "selfsim")
    sel_pos, sel_type, sel_dec = [], [], []
    for di, types in enumerate(deciles):
        for t in np.sort(rng.choice(types, size=min(s["types_per_decile"], len(types)), replace=False)):
            occ = np.flatnonzero(toks == t)
            # different documents where possible: one occurrence per document first, then fill
            _, first = np.unique(doc_of[occ], return_index=True)
            pri = rng.permutation(occ[first])
            rest = rng.permutation(np.setdiff1d(occ, occ[first]))
            pick = np.concatenate([pri, rest])[:s["occurrences"]]
            sel_pos += list(pick)
            sel_type += [t] * len(pick)
            sel_dec += [di] * len(pick)
    return anchors, np.array(sel_pos), np.array(sel_type), np.array(sel_dec)


def run(cfg: dict, model_id: str, max_docs: int = 0, out: Path | None = None, keep_r6: bool | None = None,
        batch_docs: int = 32) -> dict:
    t0 = time.time()
    out = out or model_dir(cfg, model_id)
    out.mkdir(parents=True, exist_ok=True)
    ps = X.probe_sets(cfg)
    L = ps["pid_tokens"].shape[1]
    fit_idx = np.flatnonzero(ps["pid_fit_eval"] == "fit")
    eval_idx = np.flatnonzero(ps["pid_fit_eval"] == "eval")
    ood_n = len(ps["ood_doc"])
    if max_docs:
        fit_idx, eval_idx, ood_n = fit_idx[:max_docs], eval_idx[:max_docs], min(ood_n, max_docs)
    model = X.load_model(cfg, model_id)
    NL, d = X.N_LAYERS, model.cfg.d_model

    # ------------------------------------------------------------- pass 1: fit half -> representations
    mom_fit = [Moments(d) for _ in range(NL)]
    for _, tok in X.doc_batches(ps["pid_tokens"], fit_idx, batch_docs):
        S = X.forward_states(model, tok)[:, 1:]  # t >= 1
        for l in range(NL):
            mom_fit[l].add(S[:, :, l].reshape(-1, d))
        del S
    tfs = [fit_layer(mom_fit[l], rand_seed=cfg["e1_seed"] * 100 + l) for l in range(NL)]
    torch.save(tfs, out / "transforms.pt")
    mats = {rep: [[t.to("cuda", torch.float32) for t in affine(tfs[l], rep, "cuda")] for l in range(NL)]
            for rep in sorted(set(VEL_REPS + DISP_REPS + ["R1"]))}
    print(f"[{model_id}] fit pass done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------- R6
    B = X.r6_table(model).to("cuda")  # [V, NL, d] bf16
    if keep_r6 is None:
        keep_r6 = model_id.endswith("_d") or model_id == "s0_init"
    if keep_r6:
        torch.save(B.cpu(), out / "r6.pt")

    # ------------------------------------------------------------- pass 2: eval half
    toks_eval = ps["pid_tokens"][eval_idx]
    xt = toks_eval[:, 1:].reshape(-1).astype(np.int64)
    xp = toks_eval[:, :-1].reshape(-1).astype(np.int64)
    cnt = np.bincount(xt, minlength=49152)
    type_ids = np.flatnonzero(cnt >= cfg["samples"]["eta_min_count"])
    type_map = np.full(49152, -1, np.int64)
    type_map[type_ids] = np.arange(len(type_ids))
    pair_key = xp * 49152 + xt
    pk, pc = np.unique(pair_key, return_counts=True)
    pair_ids = pk[pc >= cfg["samples"]["eta_min_count"]]
    type_map_g = torch.from_numpy(type_map).cuda()
    pair_ids_g = torch.from_numpy(pair_ids).cuda()
    nT, nP = len(type_ids), len(pair_ids)
    acc = {k: [Moments(d) for _ in range(NL)] for k in ("s_all", "s_type", "delta_type", "v_all", "v_type", "v_pair")}
    s_sums = torch.zeros(NL, nT, d, device="cuda")
    v_sums = torch.zeros(NL, nT, d, device="cuda")
    vp_sums = torch.zeros(NL, nP, d, device="cuda")
    t_cnt = torch.zeros(nT, device="cuda")
    p_cnt = torch.zeros(nP, device="cuda")
    n_pos = len(eval_idx) * (L - 1)
    v_norm = np.zeros((n_pos, NL, len(VEL_REPS)), np.float16)
    v_cos = np.full((n_pos, NL, len(VEL_REPS)), np.nan, np.float16)
    disp = np.zeros((n_pos, NL, 3 * len(DISP_REPS)), np.float16)  # |delta|, |s - mu| (in rep), cos(s, b) (centered)
    norm_sum = torch.zeros(NL, len(BUCKETS), dtype=torch.float64, device="cuda")
    norm_cnt = torch.zeros(len(BUCKETS), dtype=torch.float64)
    mean_norm_sum = torch.zeros(NL, dtype=torch.float64, device="cuda")
    doc_sums = torch.zeros(len(eval_idx), NL, d)
    anchors, ss_pos, ss_type, ss_dec = position_samples(cfg, ps, eval_idx, L)
    if max_docs:
        anchors = anchors[anchors < n_pos]
        keep = ss_pos < n_pos
        ss_pos, ss_type, ss_dec = ss_pos[keep], ss_type[keep], ss_dec[keep]
    A = torch.zeros(len(anchors), NL, d, dtype=torch.bfloat16)
    SS = torch.zeros(len(ss_pos), NL, d, dtype=torch.bfloat16)
    pos0 = 0
    for bi, (sel, tok) in enumerate(X.doc_batches(ps["pid_tokens"], eval_idx, batch_docs)):
        S_full = X.forward_states(model, tok)  # [b, L, NL, d]
        b = S_full.shape[0]
        nb = b * (L - 1)
        # norms (R0), all positions incl. t = 0
        nrm = S_full.float().norm(dim=-1)  # [b, L, NL]
        for k, (a, e) in enumerate(BUCKETS):
            norm_sum[:, k] += nrm[:, a:e].sum((0, 1)).double()
            norm_cnt[k] += b * (e - a)
        S = S_full[:, 1:]
        mean_norm_sum += nrm[:, 1:].sum((0, 1)).double()
        V = velocities(S_full)  # [b, L-1, NL, d], v_t for t = 1..L-1 (within each document)
        tok_t = tok[:, 1:].reshape(-1).cuda()
        tok_p = tok[:, :-1].reshape(-1).cuda()
        ti = type_map_g[tok_t]
        te = ti >= 0
        pkey = tok_p * 49152 + tok_t
        pidx = torch.searchsorted(pair_ids_g, pkey).clamp(max=max(nP - 1, 0))
        pe = (pair_ids_g[pidx] == pkey) if nP else torch.zeros_like(te)
        t_cnt += torch.bincount(ti[te], minlength=nT).float()
        if nP:
            p_cnt += torch.bincount(pidx[pe], minlength=nP).float()
        Sf = S.reshape(nb, NL, d)
        Vf = V.reshape(nb, NL, d)
        sl = slice(pos0, pos0 + nb)
        doc_sums[bi * batch_docs: bi * batch_docs + b] = S.float().sum(1).cpu()
        for l in range(NL):
            s_l, v_l = Sf[:, l], Vf[:, l]
            acc["s_all"][l].add(s_l)
            acc["s_type"][l].add(s_l[te])
            b_l = B[tok_t, l].float()
            dl = s_l.float() - b_l
            acc["delta_type"][l].add(dl[te])
            acc["v_all"][l].add(v_l)
            acc["v_type"][l].add(v_l[te])
            acc["v_pair"][l].add(v_l[pe])
            s_sums[l].index_add_(0, ti[te], s_l[te].float())
            v_sums[l].index_add_(0, ti[te], v_l[te])
            if nP:
                vp_sums[l].index_add_(0, pidx[pe], v_l[pe])
            # velocity norms and curvature per representation
            for r, rep in enumerate(VEL_REPS):
                _, T = mats[rep][l]
                tv = (v_l @ T).reshape(b, L - 1, -1)
                v_norm[sl, l, r] = tv.norm(dim=-1).reshape(-1).cpu().numpy()
                c = torch.nn.functional.cosine_similarity(tv[:, :-1], tv[:, 1:], dim=-1)  # [b, L-2]
                cc = torch.full((b, L - 1), float("nan"), device="cuda")
                cc[:, :-1] = c
                v_cos[sl, l, r] = cc.reshape(-1).cpu().numpy()
            # displacement scalars (centered representations; delta itself is shift free)
            for r, rep in enumerate(DISP_REPS):
                mu, T = mats[rep][l]
                sc, bc = (s_l.float() - mu) @ T, (b_l - mu) @ T
                disp[sl, l, 3 * r] = (sc - bc).norm(dim=-1).cpu().numpy()
                disp[sl, l, 3 * r + 1] = sc.norm(dim=-1).cpu().numpy()
                disp[sl, l, 3 * r + 2] = torch.nn.functional.cosine_similarity(sc, bc, dim=-1).cpu().numpy()
        # samples
        a_in = (anchors >= pos0) & (anchors < pos0 + nb)
        A[np.flatnonzero(a_in)] = Sf[torch.from_numpy(anchors[a_in] - pos0).cuda()].cpu()
        s_in = (ss_pos >= pos0) & (ss_pos < pos0 + nb)
        SS[np.flatnonzero(s_in)] = Sf[torch.from_numpy(ss_pos[s_in] - pos0).cuda()].cpu()
        pos0 += nb
        del S_full, S, V, Sf, Vf
    print(f"[{model_id}] eval pass done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------- pass 3: OOD
    ood_idx = np.arange(ood_n)
    mom_ood = [Moments(d) for _ in range(NL)]
    n_ood_pos = ood_n * (L - 1)
    a_ood = np.sort(X.rng_for(cfg["e1_seed"], "anchors_ood").choice(
        n_ood_pos, size=min(cfg["samples"]["anchors_ood"], n_ood_pos), replace=False))
    AO = torch.zeros(len(a_ood), NL, d, dtype=torch.bfloat16)
    pos0 = 0
    for _, tok in X.doc_batches(ps["ood_tokens"], ood_idx, batch_docs):
        S = X.forward_states(model, tok)[:, 1:]
        nb = S.shape[0] * (L - 1)
        Sf = S.reshape(nb, NL, d)
        for l in range(NL):
            mom_ood[l].add(Sf[:, l])
        a_in = (a_ood >= pos0) & (a_ood < pos0 + nb)
        AO[np.flatnonzero(a_in)] = Sf[torch.from_numpy(a_ood[a_in] - pos0).cuda()].cpu()
        pos0 += nb
    print(f"[{model_id}] ood pass done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------- caches
    doc_of = np.repeat(np.arange(len(eval_idx)), L - 1)
    t_of = np.tile(np.arange(1, L), len(eval_idx))
    np.savez(out / "scalars.npz", v_norm=v_norm, v_cos_next=v_cos, disp=disp, doc=doc_of, t=t_of, tok=xt, prev=xp,
             vel_reps=np.array(VEL_REPS), disp_reps=np.array(DISP_REPS),
             disp_fields=np.array(["delta_norm", "s_norm", "cos_s_b"]))
    torch.save({"anchors": A, "anchor_pos": torch.from_numpy(anchors), "anchor_doc": torch.from_numpy(doc_of[anchors])},
               out / "anchors.pt")
    torch.save({"anchors": AO, "anchor_pos": torch.from_numpy(a_ood),
                "anchor_doc": torch.from_numpy(np.repeat(np.arange(ood_n), L - 1)[a_ood])}, out / "anchors_ood.pt")
    torch.save({"states": SS, "pos": torch.from_numpy(ss_pos), "type": torch.from_numpy(ss_type),
                "decile": torch.from_numpy(ss_dec), "doc": torch.from_numpy(doc_of[ss_pos])}, out / "selfsim.pt")
    torch.save(doc_sums, out / "doc_sums.pt")
    torch.save({"eval": [m.state() for m in acc["s_all"]], "ood": [m.state() for m in mom_ood],
                "v": [m.state() for m in acc["v_all"]]}, out / "moments.pt")

    # ------------------------------------------------------------- metrics from the accumulators
    res = {"model": model_id, "n_eval_docs": int(len(eval_idx)), "n_eval_positions": int(n_pos),
           "n_ood_docs": int(ood_n), "n_types_eta": int(nT), "n_pairs_eta": int(nP), "layers": {}}
    deg_reps = ["R0", "R1", "R3", "R2-256", "R4"]
    for l in range(NL):
        tf = tfs[l]
        lay = {}
        ce, co = acc["s_all"][l].cov().cpu(), mom_ood[l].cov().cpu()
        for rep in REPS:
            if rep == "R0":
                m_eval = second_moment_in(tf, "R0", acc["s_all"][l])
                m_ood = second_moment_in(tf, "R0", mom_ood[l])
            else:
                m_eval, m_ood = cov_in(tf, rep, ce), cov_in(tf, rep, co)
            lam_e, _ = eigh_desc(m_eval)
            lam_o, _ = eigh_desc(m_ood)
            ent = {"probe_id": spectrum_summary(lam_e), "probe_ood": spectrum_summary(lam_o),
                   "eigvals_probe_id": [float(x) for x in lam_e.cpu()]}
            if rep in deg_reps:
                ent["variance"] = variance_summary(torch.diagonal(m_eval) if rep != "R0" else
                                                   torch.diagonal(cov_in(tf, "R1", ce)))
            lay[rep] = ent
        mu = acc["s_all"][l].mean().cpu()
        lay["mean_direction_share"] = float(mu.norm() / (mean_norm_sum[l].cpu() / acc["s_all"][l].n))
        lay["norm_by_position"] = {f"{a}-{e - 1}": float(norm_sum[l, k].cpu() / norm_cnt[k])
                                   for k, (a, e) in enumerate(BUCKETS)}
        # eta^2: states and displacements by token type; velocities by type and by (prev, cur) pair
        eta = {}
        for rep in VEL_REPS:
            _, T = affine(tf, rep)
            Tg = T.to("cuda")
            eta[rep] = {"state_by_type": eta_squared(s_sums[l], t_cnt, acc["s_type"][l], Tg),
                        "velocity_by_type": eta_squared(v_sums[l], t_cnt, acc["v_type"][l], Tg),
                        "velocity_by_pair": eta_squared(vp_sums[l], p_cnt, acc["v_pair"][l], Tg) if nP else None}
            if rep in DISP_REPS:
                d_sums = s_sums[l].double() - t_cnt.double()[:, None] * B[torch.from_numpy(type_ids).cuda(), l].double()
                eta[rep]["displacement_by_type"] = eta_squared(d_sums, t_cnt, acc["delta_type"][l], Tg)
        lay["eta2"] = eta
        lay["velocity_mean_norm"] = {rep: float(np.nanmean(v_norm[:, l, r].astype(np.float32)))
                                     for r, rep in enumerate(VEL_REPS)}
        res["layers"][l] = lay
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = env_fingerprint()
    atomic_write_json(out / "core.json", res)
    print(f"[{model_id}] core done ({res['seconds']}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="configs/e1.yaml")
    a = ap.parse_args()
    from tcelm.utils import limit_gpu_memory

    limit_gpu_memory()
    cfg = X.load_cfg(a.config)
    run(cfg, a.model_id, a.max_docs, Path(a.out) if a.out else None)


if __name__ == "__main__":
    main()

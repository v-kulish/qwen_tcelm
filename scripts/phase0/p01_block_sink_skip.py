#!/usr/bin/env python3
"""P0.1: Block Skip (Full vs. Attention vs. MLP), Logit Lens & 258 Sink-Head Ablation on Prelude 9B.

Obeys all standing Spark rules (run under scripts/memguard.sh with choom -n 300):
  - Commit-pinned Prelude 9B (`post-anneal`), `<eos>` document start, exact UTF-8 byte accounting
  - Multi-genre: en_parl, sv_parl, web25 (CC-MAIN-2025-26)
  - Stores per-document (bits, bytes, tokens) for paired document-bootstrap 95% CIs
  - Smoke-testable on `fixture` (`--rev fixture --smoke 4`)

Outputs:
  reports/phase0/p01_block_sink_skip_<rev>.json
  reports/phase0/p01_block_sink_skip_<rev>.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/dianegative/prelude9b_tests/src")
from prelude9b.env import PAD, provenance, write_json  # noqa: E402
from prelude9b.model import Prelude  # noqa: E402
from prelude9b.scoring import batches, bootstrap_ratio  # noqa: E402

ROOT = Path("/home/dianegative/qwen_tcelm")
DATA_DIR = ROOT / "analysis_cache" / "phase0" / "datasets"
OUT_DIR = ROOT / "reports" / "phase0"
P11_PATH = Path("/home/dianegative/prelude9b_tests/results/p11/post-anneal/p11_heads.json")
LN2 = math.log(2)


def load_eval_sets(n_per_set: int, max_len: int, split: str = "test"):
    sets = {}
    for name in ("en_parl", "sv_parl", "web25"):
        z = np.load(DATA_DIR / f"{name}_{split}.npz", allow_pickle=True)
        n = min(n_per_set, len(z["length"]))
        ids = z["ids"][:n, :max_len].copy()
        length = np.minimum(z["length"][:n], max_len).astype(np.int32)
        nbytes = z["nbytes"][:n, : max_len - 1].copy()
        doc_ids = [str(x) for x in z["doc_id"][:n]]
        sets[name] = (doc_ids, ids, length, nbytes)
    return sets


def concat_sets(sets: dict):
    doc_ids, tags, ids_l, len_l, nb_l = [], [], [], [], []
    maxL = max(v[1].shape[1] for v in sets.values())
    for name, (dids, ids, length, nb) in sets.items():
        pad_w = maxL - ids.shape[1]
        if pad_w > 0:
            ids = np.pad(ids, ((0, 0), (0, pad_w)), constant_values=PAD)
            nb = np.pad(nb, ((0, 0), (0, pad_w)), constant_values=0)
        doc_ids.extend(dids)
        tags.extend([name] * len(dids))
        ids_l.append(ids)
        len_l.append(length)
        nb_l.append(nb)
    return doc_ids, tags, np.concatenate(ids_l, 0), np.concatenate(len_l, 0), np.concatenate(nb_l, 0)


@torch.no_grad()
def eval_per_doc_bits(M: Prelude, ids: np.ndarray, length: np.ndarray, nbytes: np.ndarray, batch_tokens: int = 8192):
    """Returns per-document (bits [N], bytes [N], tokens [N])."""
    N = len(ids)
    bits = np.zeros(N, dtype=np.float64)
    byts = np.zeros(N, dtype=np.float64)
    toks = np.zeros(N, dtype=np.int64)
    for sel in batches(length, batch_tokens):
        Lmax = int(length[sel].max())
        x = torch.from_numpy(ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, length[i] :] = PAD
        _, last = M.forward(x, layers=())
        nll = M.nll(last, x).float().cpu().numpy()
        for j, i in enumerate(sel):
            L = int(length[i]) - 1
            bits[i] = float(nll[j, :L].sum()) / LN2
            byts[i] = float(nbytes[i, :L].sum())
            toks[i] = L
        del last
    return bits, byts, toks


@torch.no_grad()
def eval_logit_lens(M: Prelude, ids: np.ndarray, length: np.ndarray, nbytes: np.ndarray, batch_tokens: int = 8192):
    """One forward pass capturing all 37 states (0..36) -> exact-bytes bpb at every layer."""
    N = len(ids)
    nL = M.n + 1
    bits = np.zeros((nL, N), dtype=np.float64)
    byts = np.zeros(N, dtype=np.float64)
    layers = list(range(nL))
    for sel in batches(length, batch_tokens):
        Lmax = int(length[sel].max())
        x = torch.from_numpy(ids[sel, :Lmax].astype(np.int64))
        for j, i in enumerate(sel):
            x[j, length[i] :] = PAD
        st, _ = M.forward(x, layers=layers)
        for l in layers:
            h_normed = M.base.norm(st[l])
            nll = M.nll(h_normed, x).float().cpu().numpy()
            for j, i in enumerate(sel):
                L = int(length[i]) - 1
                bits[l, i] = float(nll[j, :L].sum()) / LN2
        for i in sel:
            byts[i] = float(nbytes[i, : int(length[i]) - 1].sum())
        del st
    return bits, byts


@contextmanager
def skip_hook(M: Prelude, layer_idx: int, mode: str):
    blk = M.blocks[layer_idx]
    if mode == "full":
        h = blk.register_forward_hook(lambda m, inp, out: inp[0])
    elif mode == "attn":
        h = blk.self_attn.register_forward_hook(lambda m, inp, out: (torch.zeros_like(out[0]), out[1]))
    elif mode == "mlp":
        h = blk.mlp.register_forward_hook(lambda m, inp, out: torch.zeros_like(out))
    else:
        raise ValueError(mode)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def collect_head_means(M: Prelude, ids: np.ndarray, length: np.ndarray, batch_tokens: int = 8192) -> torch.Tensor:
    """Collect dev-set mean pre-o_proj vector [n_layers, n_heads, head_dim] in fp32."""
    n_layers = M.n
    n_heads = M.cfg.num_attention_heads
    head_dim = M.cfg.head_dim
    sums = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float64)
    cnt = 0

    def make_hook(li, valid_lens_ref):
        def fn(m, inp):
            x = inp[0]  # [B, L, n_heads * head_dim]
            B, L, _ = x.shape
            v = x.view(B, L, n_heads, head_dim).float()
            for j, vl in enumerate(valid_lens_ref[0]):
                sums[li] += v[j, :vl].sum(dim=0).double().cpu()
        return fn

    valid_ref = [None]
    hs = [M.blocks[li].self_attn.o_proj.register_forward_pre_hook(make_hook(li, valid_ref)) for li in range(n_layers)]
    try:
        for sel in batches(length, batch_tokens):
            Lmax = int(length[sel].max())
            x = torch.from_numpy(ids[sel, :Lmax].astype(np.int64))
            for j, i in enumerate(sel):
                x[j, length[i] :] = PAD
            valid_ref[0] = [int(length[i]) for i in sel]
            M.forward(x, layers=())
            cnt += sum(valid_ref[0])
    finally:
        for h in hs:
            h.remove()
    return (sums / max(cnt, 1)).to(torch.bfloat16)


@contextmanager
def head_ablation_hooks(M: Prelude, mask_lh: np.ndarray, mode: str, means: torch.Tensor | None = None):
    """mask_lh: bool [n_layers, n_heads] selecting heads to ablate.
    mode in {'zero', 'mean', 'mask_pos0'}."""
    n_heads = M.cfg.num_attention_heads
    head_dim = M.cfg.head_dim
    hs = []
    if mode in ("zero", "mean"):
        for li in range(M.n):
            heads = np.flatnonzero(mask_lh[li])
            if len(heads) == 0:
                continue
            h_idx = torch.tensor(heads, dtype=torch.long, device=M.device)
            mu = None if means is None else means[li, heads].to(M.device)

            def make_pre(hi, mvec):
                def fn(mod, inp):
                    x = inp[0].clone()
                    B, L, _ = x.shape
                    v = x.view(B, L, n_heads, head_dim)
                    if mvec is None:
                        v[:, :, hi, :] = 0
                    else:
                        v[:, :, hi, :] = mvec[None, None, :, :].to(v.dtype)
                    return (v.view(B, L, -1),) + inp[1:]
                return fn

            hs.append(M.blocks[li].self_attn.o_proj.register_forward_pre_hook(make_pre(h_idx, mu)))
    elif mode == "mask_pos0":
        # Per-head 4D float additive mask on selected heads only: block key k=0 for query q >= 1
        cache = {}
        for li in range(M.n):
            heads = np.flatnonzero(mask_lh[li])
            if len(heads) == 0:
                continue
            h_idx = torch.tensor(heads, dtype=torch.long, device=M.device)

            def make_attn_pre(hi, layer_i):
                def fn(mod, args, kwargs):
                    hs_in = kwargs.get("hidden_states", args[0] if args else None)
                    B, L, _ = hs_in.shape
                    key = (layer_i, L, hs_in.dtype)
                    m4 = cache.get(key)
                    if m4 is None:
                        # Standard causal mask [1, n_heads, L, L] with 0 allowed, -inf blocked
                        neg = torch.finfo(hs_in.dtype).min
                        tri = torch.triu(torch.full((L, L), neg, device=hs_in.device, dtype=hs_in.dtype), diagonal=1)
                        m4 = tri[None, None, :, :].expand(1, n_heads, L, L).clone()
                        m4[:, hi, 1:, 0] = neg
                        cache[key] = m4
                    new_kw = dict(kwargs)
                    new_kw["attention_mask"] = m4
                    return args, new_kw
                return fn

            hs.append(M.blocks[li].self_attn.register_forward_pre_hook(make_attn_pre(h_idx, li), with_kwargs=True))
    else:
        raise ValueError(mode)
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def sample_matched_random_heads(sink_mask: np.ndarray, seed: int) -> np.ndarray:
    """Sample same total count (258) of non-sink heads matched per-layer as closely as possible."""
    rng = np.random.default_rng(seed)
    nL, nH = sink_mask.shape
    out = np.zeros_like(sink_mask, dtype=bool)
    deficit = 0
    for l in range(nL):
        need = int(sink_mask[l].sum())
        avail = np.flatnonzero(~sink_mask[l])
        take = min(need, len(avail))
        if take > 0:
            chosen = rng.choice(avail, size=take, replace=False)
            out[l, chosen] = True
        deficit += need - take
    if deficit > 0:
        # Fill remaining deficit from unused non-sink heads closest to layers 20..34
        rem = [(l, h) for l in range(nL) for h in range(nH) if (not sink_mask[l, h]) and (not out[l, h])]
        idx = rng.choice(len(rem), size=min(deficit, len(rem)), replace=False)
        for k in idx:
            l, h = rem[k]
            out[l, h] = True
    return out


def summarize_delta(bits: np.ndarray, base_bits: np.ndarray, byts: np.ndarray, tags: list[str]) -> dict:
    db = bits - base_bits
    res = {"pooled": bootstrap_ratio(db, byts), "bpb": float(bits.sum() / byts.sum()), "by_set": {}}
    arr_tags = np.asarray(tags)
    for s in sorted(set(tags)):
        m = arr_tags == s
        res["by_set"][s] = {
            "delta_bpb_ci": bootstrap_ratio(db[m], byts[m]),
            "bpb": float(bits[m].sum() / byts[m].sum()),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="post-anneal")
    ap.add_argument("--n-per-set", type=int, default=48)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--n-dev-means", type=int, default=24)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    if a.smoke:
        a.n_per_set = a.smoke
        a.max_len = 256
        a.n_dev_means = a.smoke
        a.batch_tokens = 1024

    t0 = time.time()
    print(f"[P0.1] Loading Prelude rev={a.rev} (n_per_set={a.n_per_set}, max_len={a.max_len})...", flush=True)
    M = Prelude(a.rev, attn="sdpa")

    test_sets = load_eval_sets(a.n_per_set, a.max_len, split="test")
    doc_ids, tags, ids, length, nbytes = concat_sets(test_sets)
    dev_sets = load_eval_sets(a.n_dev_means, a.max_len, split="dev")
    _, _, dev_ids, dev_len, _ = concat_sets(dev_sets)

    print(f"[P0.1] Loaded {len(ids)} test docs ({int((length-1).sum())} tok), {len(dev_ids)} dev docs.", flush=True)

    # 1. Baseline + Logit Lens
    print("[P0.1] Step 1/4: Baseline + 37-state logit lens...", flush=True)
    base_bits, base_byts, base_toks = eval_per_doc_bits(M, ids, length, nbytes, a.batch_tokens)
    base_bpb = float(base_bits.sum() / base_byts.sum())
    print(f"  Baseline pooled bpb = {base_bpb:.5f}", flush=True)

    ll_bits, ll_byts = eval_logit_lens(M, ids, length, nbytes, a.batch_tokens)
    logit_lens = {}
    for l in range(M.n + 1):
        logit_lens[str(l)] = {
            "pooled_bpb": round(float(ll_bits[l].sum() / ll_byts.sum()), 5),
            "by_set": {
                s: round(float(ll_bits[l, np.asarray(tags) == s].sum() / ll_byts[np.asarray(tags) == s].sum()), 5)
                for s in sorted(set(tags))
            },
        }
    print(f"  Logit lens L0={logit_lens['0']['pooled_bpb']:.3f} L18={logit_lens['18']['pooled_bpb']:.3f} L36={logit_lens['36']['pooled_bpb']:.5f}", flush=True)

    # 2. Block Skips: full, attn, mlp for all layers
    print("[P0.1] Step 2/4: 36-block skips (full / attn / mlp)...", flush=True)
    layers_to_run = list(range(M.n)) if not a.smoke else [0, 1, 17, 18, 35]
    skips = {"full": {}, "attn": {}, "mlp": {}}
    per_doc_skip_bits = {}
    for b in layers_to_run:
        tb = time.time()
        row_msg = []
        for mode in ("full", "attn", "mlp"):
            with skip_hook(M, b, mode):
                bits, byts, _ = eval_per_doc_bits(M, ids, length, nbytes, a.batch_tokens)
            s = summarize_delta(bits, base_bits, byts, tags)
            skips[mode][str(b)] = s
            per_doc_skip_bits[f"{mode}_b{b}"] = bits.astype(np.float32)
            row_msg.append(f"{mode}={s['pooled'][0]:+.5f}")
        print(f"  block {b:2d} ({time.time()-tb:.1f}s): " + "  ".join(row_msg), flush=True)

    # 3. Sink-head ablation vs matched random heads (zero, mean, mask_pos0)
    print("[P0.1] Step 3/4: Collecting dev head means for mean-ablation...", flush=True)
    head_means = collect_head_means(M, dev_ids, dev_len, a.batch_tokens)

    p11 = json.loads(P11_PATH.read_text())
    sink_scores = np.array(p11["scores"]["sink"])  # (36, 32)
    # Match fixture head count if smoke-testing on tiny_prelude
    if M.cfg.num_attention_heads != sink_scores.shape[1]:
        sink_mask = np.zeros((M.n, M.cfg.num_attention_heads), dtype=bool)
        sink_mask[20:35, 0] = True
    else:
        sink_mask = sink_scores > float(p11["thresholds"]["sink"])
    n_sink = int(sink_mask.sum())
    print(f"[P0.1] Step 4/4: Sink-head ablation ({n_sink} heads) vs 3 matched random draws...", flush=True)

    sink_abl = {"n_sink_heads": n_sink, "sink": {}, "matched_random": []}
    for mode in ("zero", "mean", "mask_pos0"):
        with head_ablation_hooks(M, sink_mask, mode, means=head_means if mode == "mean" else None):
            bits, byts, _ = eval_per_doc_bits(M, ids, length, nbytes, a.batch_tokens)
        s = summarize_delta(bits, base_bits, byts, tags)
        sink_abl["sink"][mode] = s
        print(f"  SINK {mode:10s}: Δbpb = {s['pooled'][0]:+.5f}  CI=[{s['pooled'][1]:+.5f}, {s['pooled'][2]:+.5f}]", flush=True)

    n_draws = 1 if a.smoke else 3
    for seed in range(n_draws):
        rmask = sample_matched_random_heads(sink_mask, seed=100 + seed)
        dres = {"seed": 100 + seed, "n_heads": int(rmask.sum()), "modes": {}}
        for mode in ("zero", "mean", "mask_pos0"):
            with head_ablation_hooks(M, rmask, mode, means=head_means if mode == "mean" else None):
                bits, byts, _ = eval_per_doc_bits(M, ids, length, nbytes, a.batch_tokens)
            s = summarize_delta(bits, base_bits, byts, tags)
            dres["modes"][mode] = s
            print(f"  RAND(s{seed}) {mode:10s}: Δbpb = {s['pooled'][0]:+.5f}", flush=True)
        sink_abl["matched_random"].append(dres)

    suffix = f"{a.rev}{'_smoke' if a.smoke else ''}"
    # Store per-doc arrays (D-062 Q10)
    npz_path = ROOT / "analysis_cache" / "phase0" / f"p01_per_doc_{suffix}.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        doc_id=np.asarray(doc_ids),
        tag=np.asarray(tags),
        base_bits=base_bits.astype(np.float32),
        base_bytes=base_byts.astype(np.float32),
        logit_lens_bits=ll_bits.astype(np.float32),
        **per_doc_skip_bits,
    )

    out = {
        "experiment": "P0.1_Block_Sink_Skip",
        "rev": a.rev,
        "commit": M.commit,
        "n_docs_total": len(ids),
        "n_per_set": a.n_per_set,
        "max_len": a.max_len,
        "baseline_bpb": base_bpb,
        "baseline_by_set": {
            s: float(base_bits[np.asarray(tags) == s].sum() / base_byts[np.asarray(tags) == s].sum())
            for s in sorted(set(tags))
        },
        "logit_lens": logit_lens,
        "skips": skips,
        "sink_ablation": sink_abl,
        "seconds": round(time.time() - t0, 1),
        "provenance": provenance({"rev": a.rev, "smoke": a.smoke}),
    }
    write_json(OUT_DIR / f"p01_block_sink_skip_{suffix}.json", out)

    # Markdown summary
    md = [
        f"# P0.1 — Block Skip (Full vs. Attention vs. MLP) & Sink-Head Ablation (`{suffix}`)",
        "",
        f"- **Commit:** `{M.commit}` | **Docs:** {len(ids)} ({a.n_per_set}/set × 3 genres, max_len={a.max_len}) | **Runtime:** {out['seconds']}s",
        f"- **Baseline bpb:** pooled `{base_bpb:.5f}` ("
        + ", ".join(f"`{k}`={v:.5f}" for k, v in out["baseline_by_set"].items())
        + ")",
        "",
        "## Sink-Head Ablation (258 P11 Sink Heads vs. Matched Random Non-Sink Heads)",
        "",
        "| Target | Mode | Pooled Δbpb | 95% CI | `en_parl` Δbpb | `sv_parl` Δbpb | `web25` Δbpb |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for mode in ("zero", "mean", "mask_pos0"):
        s = sink_abl["sink"][mode]
        md.append(
            f"| **258 Sink Heads** | `{mode}` | **{s['pooled'][0]:+.5f}** | [{s['pooled'][1]:+.5f}, {s['pooled'][2]:+.5f}] | "
            f"{s['by_set']['en_parl']['delta_bpb_ci'][0]:+.5f} | {s['by_set']['sv_parl']['delta_bpb_ci'][0]:+.5f} | "
            f"{s['by_set']['web25']['delta_bpb_ci'][0]:+.5f} |"
        )
        r_vals = [d["modes"][mode]["pooled"][0] for d in sink_abl["matched_random"]]
        r_en = np.mean([d["modes"][mode]["by_set"]["en_parl"]["delta_bpb_ci"][0] for d in sink_abl["matched_random"]])
        r_sv = np.mean([d["modes"][mode]["by_set"]["sv_parl"]["delta_bpb_ci"][0] for d in sink_abl["matched_random"]])
        r_wb = np.mean([d["modes"][mode]["by_set"]["web25"]["delta_bpb_ci"][0] for d in sink_abl["matched_random"]])
        md.append(
            f"| Matched Random (mean {n_draws}d) | `{mode}` | {np.mean(r_vals):+.5f} | range [{min(r_vals):+.5f}, {max(r_vals):+.5f}] | "
            f"{r_en:+.5f} | {r_sv:+.5f} | {r_wb:+.5f} |"
        )

    md += [
        "",
        "## Per-Block Skip Δbpb & Logit Lens",
        "",
        "| Block `b` | Full Δbpb | Attn Δbpb | MLP Δbpb | MLP / Attn Ratio | Logit Lens bpb (`state b+1`) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for b in layers_to_run:
        df = skips["full"][str(b)]["pooled"][0]
        da = skips["attn"][str(b)]["pooled"][0]
        dm = skips["mlp"][str(b)]["pooled"][0]
        rat = dm / max(abs(da), 1e-6)
        ll = logit_lens[str(b + 1)]["pooled_bpb"]
        md.append(f"| {b:2d} | {df:+.5f} | {da:+.5f} | {dm:+.5f} | {rat:5.2f}× | {ll:.4f} |")

    (OUT_DIR / f"p01_block_sink_skip_{suffix}.md").write_text("\n".join(md) + "\n")
    print(f"[P0.1] Complete in {out['seconds']}s -> {OUT_DIR / f'p01_block_sink_skip_{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()

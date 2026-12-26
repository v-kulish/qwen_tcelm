#!/usr/bin/env python3
"""P0.5: Matched Recurrent / Hybrid / Dense Architecture Probes + H9 Matrix-State Readout.

Compares matched dense Transformers, 3:1 GDN hybrids, and pure SSMs on the EXACT same pinned
UTF-8 multi-genre dev/test documents (en_parl, sv_parl, web25):
  - Suite A (X-c): Exact UTF-8 docval bpb stratified by tokenizer-invariant 20-byte repeated
    spans into copy_long (>512B), copy_short (<=512B), non_copy, and per-genre.
  - Suite B (P4/P9): Whitened PCA-256 (R4) dynamics at 5 relative depths (0.15..0.85):
    N7 context variance share, residual autocorr 1/e length, and X2 look-ahead ridge R^2
    for k in {1, 2, 4, 8, 16} comparing z_t, m_t (causal EMA gamma=0.95), [z_t; m_t], and copy baseline.
  - Suite C (H9): Matched 256-dim recurrent matrix-state S_t readout on GDN & Mamba-2 layers:
    compares R^2(z_t), R^2([z_t; m_t]), R^2([z_t; S_t^{256}]) (JL-sketched + dev-fitted PCA-256
    of recurrent matrix state S_t), and R^2([z_t; o_t^{256}]) (active mixer readout S_t q_t).

Runs one model at a time, frees GPU memory completely between models, and writes incremental
per-model JSON checkpoints under analysis_cache/phase0/p05/ so partial runs are resumable.

Outputs:
  reports/phase0/p05_matched_recurrent.json
  reports/phase0/p05_matched_recurrent.md
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/dianegative/prelude9b_tests/src")
from prelude9b.env import PAD as PRELUDE_PAD, provenance, write_json  # noqa: E402
from prelude9b.scoring import bootstrap_ratio  # noqa: E402
from prelude9b.text import tokenizer as prelude_tokenizer  # noqa: E402

ROOT = Path("/home/dianegative/qwen_tcelm")
DATA_DIR = ROOT / "analysis_cache" / "phase0" / "datasets"
CACHE_DIR = ROOT / "analysis_cache" / "phase0" / "p05"
OUT_DIR = ROOT / "reports" / "phase0"
LN2 = math.log(2)

MODEL_SPECS = [
    # (short_key, hf_id_or_path, family, has_recurrent_state)
    ("tcelm_0.48b", "/home/dianegative/qwen_tcelm/runs/baseline_s0/exports/10B_decayed_step009537", "gdn_hybrid", True),
    ("qwen35_0.8b", "Qwen/Qwen3.5-0.8B-Base", "gdn_hybrid", True),
    ("qwen35_2b", "Qwen/Qwen3.5-2B-Base", "gdn_hybrid", True),
    ("smollm2_1.7b", "HuggingFaceTB/SmolLM2-1.7B", "dense", False),
    ("mamba2_2.7b", "AntonV/mamba2-2.7b-hf", "pure_ssm", True),
    ("olmo3_7b", "allenai/Olmo-3-1025-7B", "dense_swa", False),
    ("olmo_hybrid_7b", "allenai/Olmo-Hybrid-7B", "gdn_hybrid", True),
    ("prelude_9b", "openeurollm/prelude-base", "dense", False),
]

REL_DEPTHS = [0.15, 0.35, 0.50, 0.65, 0.85]
KS = [1, 2, 4, 8, 16]
LAGS = [1, 2, 4, 8, 16, 32, 64]
RIDGE_LAMS = [1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


# ------------------------------------------------------------------ Corpus (UTF-8 tokenizer-invariant)
def load_raw_texts(split: str, n_per_set: int) -> list[dict]:
    """Reconstruct exact pinned UTF-8 strings from Phase 0 dataset .npz via Prelude's lossless tokenizer."""
    ptok = prelude_tokenizer()
    docs = []
    for genre in ("en_parl", "sv_parl", "web25"):
        z = np.load(DATA_DIR / f"{genre}_{split}.npz", allow_pickle=True)
        n = min(n_per_set, len(z["length"]))
        for i in range(n):
            L = int(z["length"][i])
            # Strip leading DOC_START (<eos>=2) token
            toks = z["ids"][i, 1:L].tolist()
            text = ptok.decode(toks, skip_special_tokens=False)
            docs.append({"doc_id": str(z["doc_id"][i]), "genre": genre, "text": text})
    return docs


def byte_copy_spans(raw_bytes: bytes, span: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Tokenizer-invariant strictly causal repeated-span mask per UTF-8 byte position.
    Byte b is marked copy if raw_bytes[b-span+1:b+1] occurred strictly earlier at b' < b."""
    n = len(raw_bytes)
    is_copy = np.zeros(n, dtype=bool)
    dist = np.zeros(n, dtype=np.int32)
    seen: dict[bytes, int] = {}
    for b in range(span - 1, n):
        key = raw_bytes[b - span + 1 : b + 1]
        prev = seen.get(key)
        if prev is not None:
            is_copy[b] = True
            dist[b] = b - prev
        seen[key] = b
    return is_copy, dist


def encode_for_model(tok, text: str, max_len: int, prefix_id: int | None):
    """Tokenize text for arbitrary HF model and compute exact per-token UTF-8 byte counts
    and tokenizer-invariant byte-level copy_long (>512B) / copy_short (<=512B) masks."""
    enc = tok(text, add_special_tokens=False, truncation=True, max_length=max_len - (1 if prefix_id is not None else 0))
    ids = enc["input_ids"]
    if len(ids) < 64:
        return None
    # Exact monotonic UTF-8 byte offsets via incremental prefix decode
    # Fast exact approximation check: decode chunks incrementally via offset_mapping if fast tokenizer, else prefix decode
    full_ids = ([prefix_id] + ids) if prefix_id is not None else ids
    n_pred = len(full_ids) - 1
    # Token t in 0..n_pred-1 corresponds to predicting full_ids[t+1]
    start_idx = 1 if prefix_id is not None else 0
    text_ids = full_ids[start_idx:]
    # Decode exact text corresponding to text_ids to get exact UTF-8 byte array
    decoded_full = tok.decode(text_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    raw_b = decoded_full.encode("utf-8")
    b_copy, b_dist = byte_copy_spans(raw_b, span=20)

    cum_b = [0]
    prev_len = 0
    for k in range(1, len(text_ids) + 1):
        bl = len(tok.decode(text_ids[:k], skip_special_tokens=False, clean_up_tokenization_spaces=False).encode("utf-8"))
        prev_len = max(prev_len, bl)
        cum_b.append(prev_len)

    # Align to predicted positions (if prefix_id is None, first predicted token is text_ids[1])
    pred_offset = 0 if prefix_id is not None else 1
    nbytes = np.zeros(n_pred, dtype=np.int16)
    copy_long = np.zeros(n_pred, dtype=bool)
    copy_short = np.zeros(n_pred, dtype=bool)
    non_copy = np.zeros(n_pred, dtype=bool)

    for p in range(n_pred):
        ti = p + pred_offset
        b0, b1 = cum_b[ti], cum_b[ti + 1]
        nb = max(0, b1 - b0)
        nbytes[p] = nb
        if nb > 0 and b1 <= len(b_copy):
            seg_c = b_copy[b0:b1]
            if seg_c.any():
                md = int(b_dist[b0:b1][seg_c].max())
                if md > 512:
                    copy_long[p] = True
                else:
                    copy_short[p] = True
            elif b0 >= 20:
                non_copy[p] = True

    return {
        "ids": np.asarray(full_ids, dtype=np.int64),
        "nbytes": nbytes,
        "copy_long": copy_long,
        "copy_short": copy_short,
        "non_copy": non_copy,
        "has_prefix": prefix_id is not None,
    }


def resolve_prefix_id(tok, model_key: str) -> int | None:
    if model_key == "prelude_9b":
        return 2  # Prelude DOC_START = <eos> = 2
    if tok.bos_token_id is not None:
        return int(tok.bos_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return None


# ------------------------------------------------------------------ Linear algebra helpers (P4 / P9 exact)
def fit_r4_basis(X: torch.Tensor, k: int = 256) -> dict[str, torch.Tensor]:
    """Fit whitened PCA-k (R4) on dev states X [N, d] on GPU."""
    Xf = X.float()
    mu = Xf.mean(0)
    Xc = Xf - mu
    # Covariance in d x d (or SVD if N < d)
    if Xc.shape[0] >= Xc.shape[1]:
        C = (Xc.T @ Xc) / max(Xc.shape[0] - 1, 1)
        evals, evecs = torch.linalg.eigh(C.double())
        idx = torch.argsort(evals, descending=True)[:k]
        ev = evals[idx].clamp(min=1e-6).float()
        V = evecs[:, idx].float()  # [d, k]
    else:
        _, S, Vt = torch.linalg.svd(Xc.double(), full_matrices=False)
        kk = min(k, len(S))
        ev = ((S[:kk] ** 2) / max(Xc.shape[0] - 1, 1)).clamp(min=1e-6).float()
        V = Vt[:kk].T.float()
    return {"mean": mu, "V": V, "inv_std": ev.rsqrt()}


def apply_r4(X: torch.Tensor, basis: dict[str, torch.Tensor]) -> torch.Tensor:
    return ((X.float() - basis["mean"]) @ basis["V"]) * basis["inv_std"]


def apply_pca_unwhitened(X: torch.Tensor, basis: dict[str, torch.Tensor], k: int = 64) -> torch.Tensor:
    kk = min(k, basis["V"].shape[1])
    return (X.float() - basis["mean"]) @ basis["V"][:, :kk]


def causal_ema(z: torch.Tensor, gamma: float = 0.95) -> torch.Tensor:
    """z [D, L, k] -> causal normalized EMA m_t with decay gamma (P4 definition)."""
    D, L, k = z.shape
    out = torch.empty_like(z)
    acc = torch.zeros((D, k), device=z.device, dtype=z.dtype)
    w = 0.0
    for t in range(L):
        acc = gamma * acc + z[:, t]
        w = gamma * w + 1.0
        out[:, t] = acc / w
    return out


def ridge_r2_eval(Xtr, Ytr, Xva, Yva, Xte, Yte) -> tuple[float, float]:
    """Select ridge lambda on val, return (test_R2, best_lam)."""
    xm, ym = Xtr.mean(0, keepdim=True), Ytr.mean(0, keepdim=True)
    Xtr_c, Ytr_c = (Xtr - xm).double(), (Ytr - ym).double()
    Xva_c, Yva_c = (Xva - xm).double(), (Yva - ym).double()
    Xte_c, Yte_c = (Xte - xm).double(), (Yte - ym).double()

    G = Xtr_c.T @ Xtr_c
    evals, U = torch.linalg.eigh(G)
    evals = evals.clamp(min=0.0)
    scale = max(float(evals.mean().item()), 1e-8)
    UtXtY = U.T @ (Xtr_c.T @ Ytr_c)

    best_va, best_B, best_lam = -1e9, None, 1e-2
    va_tot = float((Yva_c ** 2).sum().item()) + 1e-8
    for lam in RIDGE_LAMS:
        B = U @ (UtXtY / (evals[:, None] + lam * scale))
        va_r2 = 1.0 - float(((Yva_c - Xva_c @ B) ** 2).sum().item()) / va_tot
        if va_r2 > best_va:
            best_va, best_B, best_lam = va_r2, B, lam

    te_tot = float((Yte_c ** 2).sum().item()) + 1e-8
    te_r2 = 1.0 - float(((Yte_c - Xte_c @ best_B) ** 2).sum().item()) / te_tot
    return float(te_r2), float(best_lam)


def copy_baseline_r2(Xte, Yte) -> float:
    Yte_c = Yte - Yte.mean(0, keepdim=True)
    ss_tot = float((Yte_c ** 2).sum().item()) + 1e-8
    ss_res = float(((Yte - Xte) ** 2).sum().item())
    return float(1.0 - ss_res / ss_tot)


def variance_and_autocorr(z_test: torch.Tensor) -> dict:
    """z_test [D, L, k] -> N7 between-doc context share + residual autocorr 1/e length."""
    mu_doc = z_test.mean(1, keepdim=True)
    g = z_test.mean((0, 1), keepdim=True)
    tot = float(((z_test - g) ** 2).sum().item()) + 1e-8
    e = z_test - mu_doc
    within = float((e ** 2).sum().item())
    ctx_share = 1.0 - within / tot

    var = float((e ** 2).sum(-1).mean().item()) + 1e-8
    ac = {}
    for lag in LAGS:
        if lag < z_test.shape[1]:
            ac[lag] = float((e[:, :-lag] * e[:, lag:]).sum(-1).mean().item() / var)
    len_1e = None
    ks = [0] + sorted(ac.keys())
    vals = [1.0] + [ac[k] for k in sorted(ac.keys())]
    for i in range(1, len(ks)):
        if vals[i] < math.exp(-1):
            x0, x1 = math.log2(1 + ks[i - 1]), math.log2(1 + ks[i])
            y0, y1 = vals[i - 1], vals[i]
            len_1e = float(2 ** (x0 + (y0 - math.exp(-1)) / max(y0 - y1, 1e-8) * (x1 - x0)) - 1)
            break
    return {
        "context_share": round(ctx_share, 4),
        "autocorr_1e_len": round(len_1e, 2) if len_1e is not None else None,
        "autocorr_lags": {str(k): round(v, 4) for k, v in ac.items()},
    }


# ------------------------------------------------------------------ Model layer introspection
def get_text_config(model):
    return getattr(model.config, "text_config", model.config)


def get_decoder_layers(model):
    base = getattr(model, "model", None) or getattr(model, "backbone", None)
    if base is not None and hasattr(base, "language_model"):
        base = base.language_model
    layers = getattr(base, "layers", None)
    if layers is None:
        raise RuntimeError(f"Could not find layers on {type(model)}")
    return base, layers


def find_recurrent_layer_indices(model) -> list[int]:
    """Identify indices of GDN / linear_attention / Mamba2 mixer layers."""
    _, layers = get_decoder_layers(model)
    cfg = get_text_config(model)
    ltypes = getattr(cfg, "layer_types", None)
    if ltypes is not None:
        return [i for i, t in enumerate(ltypes) if t != "full_attention" and t != "sliding_attention"]
    # Pure Mamba2: every layer has `.mixer`
    rec = []
    for i, lyr in enumerate(layers):
        if hasattr(lyr, "linear_attn") or hasattr(lyr, "mixer"):
            rec.append(i)
    return rec


def get_mixer_module(layer):
    for attr in ("linear_attn", "mixer", "self_attn"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    return None


# ------------------------------------------------------------------ Model evaluation
def evaluate_single_model(
    key: str,
    model_id: str,
    family: str,
    has_rec: bool,
    dev_raw: list[dict],
    test_raw: list[dict],
    max_len_bpb: int,
    L_dyn: int,
    smoke: bool,
) -> dict:
    t0 = time.time()
    print(f"\n[P0.5] === Loading {key} ({model_id}, family={family}) ===", flush=True)

    # Pin Prelude commit for exact reproducibility
    rev_kw = {}
    if key == "prelude_9b":
        rev_kw["revision"] = "87fcd6ea1c131b38ae795661d49126f910ea5ff8"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, **rev_kw)
    prefix_id = resolve_prefix_id(tok, key)

    dev_enc = [e for d in dev_raw if (e := encode_for_model(tok, d["text"], max_len_bpb, prefix_id)) is not None]
    test_enc = []
    test_genres = []
    for d in test_raw:
        e = encode_for_model(tok, d["text"], max_len_bpb, prefix_id)
        if e is not None:
            test_enc.append(e)
            test_genres.append(d["genre"])

    print(f"  Encoded {len(dev_enc)} dev / {len(test_enc)} test docs (prefix_id={prefix_id})", flush=True)

    load_dtype = torch.bfloat16
    load_kw = dict(dtype=load_dtype, device_map="cuda", **rev_kw)
    if family == "pure_ssm":
        # Bypass fla's AutoModel monkey-patch (which breaks bf16 & uses slow Triton conv1d fallback)
        from transformers.models.mamba2.modeling_mamba2 import Mamba2ForCausalLM as HFMamba2ForCausalLM
        model = HFMamba2ForCausalLM.from_pretrained(model_id, **load_kw)
    else:
        load_kw["attn_implementation"] = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    model.eval()
    tcfg = get_text_config(model)
    d_model_size = int(tcfg.hidden_size)
    _, layers = get_decoder_layers(model)
    n_layers = len(layers)
    rec_layers = find_recurrent_layer_indices(model) if has_rec else []
    print(f"  Loaded: n_layers={n_layers}, d={d_model_size}, n_recurrent_layers={len(rec_layers)}", flush=True)

    # Pick 5 relative depths (0-indexed layer outputs, i.e., after layer idx)
    probe_layers = sorted(set(max(0, min(n_layers - 1, int(round(r * n_layers)) - 1)) for r in REL_DEPTHS))

    # Pick up to 3 recurrent layers for H9 (closest to 0.25, 0.50, 0.75)
    h9_layers = []
    if rec_layers:
        for r in (0.25, 0.50, 0.75):
            tgt = int(round(r * n_layers)) - 1
            best = min(rec_layers, key=lambda idx: abs(idx - tgt))
            if best not in h9_layers:
                h9_layers.append(best)

    # ---------------- Suite A: Exact-bytes X-c Copy-Stratified docval bpb on test docs
    print("  [Suite A] Scoring exact-bytes X-c stratified bpb...", flush=True)
    N_te = len(test_enc)
    stats = {
        k: np.zeros(N_te, dtype=np.float64)
        for k in ("bits_all", "bytes_all", "bits_copy_long", "bytes_copy_long", "bits_copy_short", "bytes_copy_short", "bits_noncopy", "bytes_noncopy")
    }
    with torch.no_grad():
        for i, doc in enumerate(test_enc):
            x = torch.from_numpy(doc["ids"]).unsqueeze(0).to("cuda")
            out = model(input_ids=x, use_cache=False)
            logits = out.logits[0, :-1].float()
            targets = x[0, 1:]
            nll = F.cross_entropy(logits, targets, reduction="none").cpu().numpy()
            bt = nll.astype(np.float64) / LN2
            by = doc["nbytes"].astype(np.float64)
            stats["bits_all"][i] = bt.sum()
            stats["bytes_all"][i] = by.sum()
            for cname in ("copy_long", "copy_short", "non_copy"):
                m = doc[cname]
                sk = "noncopy" if cname == "non_copy" else cname
                stats[f"bits_{sk}"][i] = bt[m].sum()
                stats[f"bytes_{sk}"][i] = by[m].sum()
            del out, logits

    suite_a = {}
    for sk in ("all", "copy_long", "copy_short", "noncopy"):
        v = stats[f"bytes_{sk}"] > 0
        suite_a[sk] = bootstrap_ratio(stats[f"bits_{sk}"][v], stats[f"bytes_{sk}"][v], n_boot=1000) if v.sum() else [0.0, 0.0, 0.0]
    arr_g = np.asarray(test_genres)
    suite_a["by_genre"] = {
        g: bootstrap_ratio(stats["bits_all"][arr_g == g], stats["bytes_all"][arr_g == g], n_boot=1000)
        for g in sorted(set(test_genres))
    }
    print(
        f"  Suite A bpb: all={suite_a['all'][0]:.4f} | copy_long(>512B)={suite_a['copy_long'][0]:.4f} | "
        f"copy_short={suite_a['copy_short'][0]:.4f} | noncopy={suite_a['noncopy'][0]:.4f}",
        flush=True,
    )

    # ---------------- Suite B: P4 / P9 Residual Stream Dynamics on docs with len >= L_dyn + 1
    print(f"  [Suite B] Extracting hidden states at layers {probe_layers} (L={L_dyn})...", flush=True)
    dev_dyn = [d for d in dev_enc if len(d["ids"]) >= L_dyn + (1 if d["has_prefix"] else 0)]
    test_dyn = [d for d in test_enc if len(d["ids"]) >= L_dyn + (1 if d["has_prefix"] else 0)]
    if smoke:
        dev_dyn = dev_dyn[:12]
        test_dyn = test_dyn[:12]

    def extract_states_for(docs_list, target_layers):
        """Return dict[layer_idx -> Tensor[N_docs, L_dyn, d] (CPU bf16)]."""
        N = len(docs_list)
        d_model = d_model_size
        buf = {l: torch.empty((N, L_dyn, d_model), dtype=torch.bfloat16) for l in target_layers}
        captured = {}
        hooks = []
        for l in target_layers:
            def _make(li):
                def _h(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[li] = h.detach()
                return _h
            hooks.append(layers[l].register_forward_hook(_make(l)))
        try:
            with torch.no_grad():
                for i, doc in enumerate(docs_list):
                    off = 1 if doc["has_prefix"] else 0
                    x = torch.from_numpy(doc["ids"][: L_dyn + off]).unsqueeze(0).to("cuda")
                    model(input_ids=x, use_cache=False)
                    for l in target_layers:
                        buf[l][i] = captured[l][0, off : off + L_dyn].to(torch.bfloat16).cpu()
                    captured.clear()
        finally:
            for hk in hooks:
                hk.remove()
        return buf

    all_need_layers = sorted(set(probe_layers + h9_layers))
    H_dev = extract_states_for(dev_dyn, all_need_layers)
    H_test = extract_states_for(test_dyn, all_need_layers)

    # Split dev_dyn into train (75%) / val (25%) by doc index for ridge lambda selection
    n_dv = len(dev_dyn)
    n_tr = max(2, int(round(0.75 * n_dv)))
    r4_bases = {}
    suite_b = {}

    for l in all_need_layers:
        X_fit = H_dev[l][:n_tr].reshape(-1, H_dev[l].shape[-1]).to("cuda")
        # Subsample to max 20k tokens for fast exact PCA
        if len(X_fit) > 20000:
            step = max(1, len(X_fit) // 20000)
            X_fit = X_fit[::step]
        basis = fit_r4_basis(X_fit, k=min(256, H_dev[l].shape[-1]))
        r4_bases[l] = basis
        del X_fit

        if l not in probe_layers:
            continue

        Zd = apply_r4(H_dev[l].to("cuda"), basis)  # [N_dev, L_dyn, 256]
        Zt = apply_r4(H_test[l].to("cuda"), basis)  # [N_test, L_dyn, 256]
        Md = causal_ema(Zd, gamma=0.95)
        Mt = causal_ema(Zt, gamma=0.95)
        # Also variance-weighted top-64 PCs (high-SNR unwhitened target & features)
        Pd = apply_pca_unwhitened(H_dev[l].to("cuda"), basis, k=64)
        Pt = apply_pca_unwhitened(H_test[l].to("cuda"), basis, k=64)
        PMd = causal_ema(Pd, gamma=0.95)
        PMt = causal_ema(Pt, gamma=0.95)

        n7 = variance_and_autocorr(Zt)
        n7_pca64 = variance_and_autocorr(Pt)
        x2 = {}
        # Subsample every 4th token (t=32..L-k-1, step 4) for fast, low-autocorrelation ridge probes
        for k in KS:
            t_end = L_dyn - k
            sl = slice(32, t_end, 4)
            z_tr, m_tr, y_tr = Zd[:n_tr, sl].reshape(-1, Zd.shape[-1]), Md[:n_tr, sl].reshape(-1, Md.shape[-1]), Zd[:n_tr, 32 + k : L_dyn : 4].reshape(-1, Zd.shape[-1])
            z_va, m_va, y_va = Zd[n_tr:, sl].reshape(-1, Zd.shape[-1]), Md[n_tr:, sl].reshape(-1, Md.shape[-1]), Zd[n_tr:, 32 + k : L_dyn : 4].reshape(-1, Zd.shape[-1])
            z_te, m_te, y_te = Zt[:, sl].reshape(-1, Zt.shape[-1]), Mt[:, sl].reshape(-1, Mt.shape[-1]), Zt[:, 32 + k : L_dyn : 4].reshape(-1, Zt.shape[-1])

            r2_z, _ = ridge_r2_eval(z_tr, y_tr, z_va, y_va, z_te, y_te)
            r2_m, _ = ridge_r2_eval(m_tr, y_tr, m_va, y_va, m_te, y_te)
            r2_zm, _ = ridge_r2_eval(
                torch.cat([z_tr, m_tr], -1), y_tr,
                torch.cat([z_va, m_va], -1), y_va,
                torch.cat([z_te, m_te], -1), y_te,
            )
            cp = copy_baseline_r2(z_te, y_te)

            # Variance-weighted PCA-64 lookahead (high-SNR)
            p_tr, pm_tr, py_tr = Pd[:n_tr, sl].reshape(-1, Pd.shape[-1]), PMd[:n_tr, sl].reshape(-1, PMd.shape[-1]), Pd[:n_tr, 32 + k : L_dyn : 4].reshape(-1, Pd.shape[-1])
            p_va, pm_va, py_va = Pd[n_tr:, sl].reshape(-1, Pd.shape[-1]), PMd[n_tr:, sl].reshape(-1, PMd.shape[-1]), Pd[n_tr:, 32 + k : L_dyn : 4].reshape(-1, Pd.shape[-1])
            p_te, pm_te, py_te = Pt[:, sl].reshape(-1, Pt.shape[-1]), PMt[:, sl].reshape(-1, PMt.shape[-1]), Pt[:, 32 + k : L_dyn : 4].reshape(-1, Pt.shape[-1])
            pr2_z, _ = ridge_r2_eval(p_tr, py_tr, p_va, py_va, p_te, py_te)
            pr2_zm, _ = ridge_r2_eval(
                torch.cat([p_tr, pm_tr], -1), py_tr,
                torch.cat([p_va, pm_va], -1), py_va,
                torch.cat([p_te, pm_te], -1), py_te,
            )
            pcp = copy_baseline_r2(p_te, py_te)

            x2[str(k)] = {
                "r2_z": round(r2_z, 4),
                "r2_m": round(r2_m, 4),
                "r2_zm": round(r2_zm, 4),
                "copy_r2": round(cp, 4),
                "F3_R2": round(r2_z - cp, 4),
                "ema_gain": round(r2_zm - r2_z, 4),
                "pca64_r2_z": round(pr2_z, 4),
                "pca64_r2_zm": round(pr2_zm, 4),
                "pca64_F3_R2": round(pr2_z - pcp, 4),
                "pca64_ema_gain": round(pr2_zm - pr2_z, 4),
            }

        suite_b[str(l)] = {
            "rel_depth": round((l + 1) / n_layers, 3),
            "is_recurrent_layer": l in rec_layers,
            **n7,
            "pca64_context_share": n7_pca64["context_share"],
            "pca64_autocorr_1e_len": n7_pca64["autocorr_1e_len"],
            "x2": x2,
        }
        print(
            f"    L{l:2d} (r={(l+1)/n_layers:.2f}, rec={l in rec_layers}): ctx(R4/P64)={n7['context_share']:.3f}/{n7_pca64['context_share']:.3f} "
            f"ac1e={n7['autocorr_1e_len']} | k=8 R4: R2(z)={x2['8']['r2_z']:.3f} dEMA={x2['8']['ema_gain']:+.4f} | "
            f"P64: R2(z)={x2['8']['pca64_r2_z']:.3f} R2(zm)={x2['8']['pca64_r2_zm']:.3f} dEMA={x2['8']['pca64_ema_gain']:+.4f}",
            flush=True,
        )
        del Zd, Zt, Md, Mt, Pd, Pt, PMd, PMt
        torch.cuda.empty_cache()

    # ---------------- Suite C (H9): Matched 256-dim Recurrent Matrix-State S_t Readout!
    suite_c = {}
    if h9_layers:
        print(f"  [Suite C / H9] Extracting recurrent matrix states S_t & active readouts o_t at layers {h9_layers}...", flush=True)
        # Step through docs in 16-token chunks with use_cache=True so we read S_t at t = 31, 47, 63, ..., L_dyn-17
        chunk = 16
        probe_ts = list(range(31, L_dyn - 16, chunk))  # text-position indices (0..L_dyn-1)
        P = len(probe_ts)

        uses_cache_params = "cache_params" in inspect.signature(model.forward).parameters

        def fwd_cached(seg_ids, pkv_in):
            if uses_cache_params:
                o = model(input_ids=seg_ids, cache_params=pkv_in, use_cache=True)
            else:
                o = model(input_ids=seg_ids, past_key_values=pkv_in, use_cache=True)
            cache_out = getattr(o, "cache_params", None)
            if cache_out is None:
                cache_out = getattr(o, "past_key_values", None)
            return o, cache_out

        def read_rec_state(pkv_obj, layer_idx: int):
            if hasattr(pkv_obj, "get_recurrent_state"):
                try:
                    return pkv_obj.get_recurrent_state(layer_idx)
                except Exception:
                    pass
            if hasattr(pkv_obj, "layers") and layer_idx < len(pkv_obj.layers):
                lyr_c = pkv_obj.layers[layer_idx]
                if hasattr(lyr_c, "state") and isinstance(lyr_c.state, dict):
                    return lyr_c.state.get("recurrent_state", None)
            return None

        # First probe one tiny step to discover S_t flat dimension and o_t dim per layer
        sketches = {}
        o_dims = {}
        s_raw_dims = {}
        with torch.no_grad():
            x0 = torch.from_numpy(dev_dyn[0]["ids"][:32]).unsqueeze(0).to("cuda")
            o_cap = {}
            hooks = []
            for l in h9_layers:
                mx = get_mixer_module(layers[l])
                def _mk(li):
                    def _hk(_m, _in, out):
                        t = out[0] if isinstance(out, tuple) else out
                        o_cap[li] = t.detach()
                    return _hk
                hooks.append(mx.register_forward_hook(_mk(l)))
            try:
                out0, pkv = fwd_cached(x0, None)
            finally:
                for hk in hooks:
                    hk.remove()
            rng_s = torch.Generator(device="cuda").manual_seed(202605)
            for l in h9_layers:
                st = read_rec_state(pkv, l)
                if st is None:
                    print(f"    WARNING: layer {l} returned None recurrent_state; skipping H9 for this layer.", flush=True)
                    continue
                d_s = int(st[0].numel())
                s_raw_dims[l] = d_s
                o_dims[l] = int(o_cap[l].shape[-1])
                sketch_dim = min(1024, d_s)
                if d_s > sketch_dim:
                    idx_map = torch.randint(0, sketch_dim, (d_s,), generator=rng_s, device="cuda")
                    sign_map = (torch.randint(0, 2, (d_s,), generator=rng_s, device="cuda", dtype=torch.float32) * 2.0 - 1.0)
                    sketches[l] = (idx_map, sign_map, sketch_dim)
                else:
                    sketches[l] = None
            del out0, pkv, o_cap
            torch.cuda.empty_cache()

        valid_h9 = [l for l in h9_layers if l in s_raw_dims]

        def count_sketch_batch(vecs_2d: torch.Tensor, spec) -> torch.Tensor:
            """vecs_2d: [B, d_s] -> [B, sketch_dim] via exact seeded CountSketch."""
            if spec is None:
                return vecs_2d.float()
            idx_map, sign_map, sdim = spec
            B = vecs_2d.shape[0]
            out = torch.zeros((B, sdim), device=vecs_2d.device, dtype=torch.float32)
            out.scatter_add_(1, idx_map.unsqueeze(0).expand(B, -1), vecs_2d.float() * sign_map.unsqueeze(0))
            return out / math.sqrt(sdim)

        def collect_h9_for(docs_list):
            N = len(docs_list)
            S_buf = {l: torch.empty((N, P, sketches[l][2] if sketches[l] else s_raw_dims[l]), dtype=torch.float32) for l in valid_h9}
            O_buf = {l: torch.empty((N, P, o_dims[l]), dtype=torch.bfloat16) for l in valid_h9}

            o_cap = {}
            hooks = []
            for l in valid_h9:
                mx = get_mixer_module(layers[l])
                def _mk(li):
                    def _hk(_m, _in, out):
                        t = out[0] if isinstance(out, tuple) else out
                        o_cap[li] = t.detach()
                    return _hk
                hooks.append(mx.register_forward_hook(_mk(l)))

            # Fixed-length exact batching (zero padding — all docs share same prefix offset & L_dyn!)
            bs_h9 = 4 if d_model_size >= 3584 else 8
            try:
                with torch.no_grad():
                    for i0 in range(0, N, bs_h9):
                        batch_docs = docs_list[i0 : i0 + bs_h9]
                        B = len(batch_docs)
                        off = 1 if batch_docs[0]["has_prefix"] else 0
                        ids_batch = torch.from_numpy(
                            np.stack([d["ids"][: L_dyn + off] for d in batch_docs], axis=0)
                        ).to("cuda")
                        pkv = None
                        cur_pos = 0
                        for pi, t_txt in enumerate(probe_ts):
                            target_end = off + t_txt + 1  # inclusive of text token t_txt
                            seg = ids_batch[:, cur_pos:target_end]
                            out, pkv = fwd_cached(seg, pkv)
                            for l in valid_h9:
                                st = read_rec_state(pkv, l).reshape(B, -1)
                                S_buf[l][i0 : i0 + B, pi] = count_sketch_batch(st, sketches[l]).cpu()
                                O_buf[l][i0 : i0 + B, pi] = o_cap[l][:, -1].to(torch.bfloat16).cpu()
                            o_cap.clear()
                            cur_pos = target_end
                        del pkv, ids_batch
            finally:
                for hk in hooks:
                    hk.remove()
            return S_buf, O_buf

        S_dev, O_dev = collect_h9_for(dev_dyn)
        S_test, O_test = collect_h9_for(test_dyn)

        for l in valid_h9:
            # Fit matched 256-d whitened PCA strictly on dev[:n_tr] for BOTH S_t and o_t
            k_dim = min(256, H_dev[l].shape[-1])
            s_basis = fit_r4_basis(S_dev[l][:n_tr].reshape(-1, S_dev[l].shape[-1]).to("cuda"), k=min(k_dim, S_dev[l].shape[-1]))
            o_basis = fit_r4_basis(O_dev[l][:n_tr].reshape(-1, O_dev[l].shape[-1]).to("cuda"), k=min(k_dim, O_dev[l].shape[-1]))

            Zd = apply_r4(H_dev[l].to("cuda"), r4_bases[l])
            Zt = apply_r4(H_test[l].to("cuda"), r4_bases[l])
            Md = causal_ema(Zd, gamma=0.95)
            Mt = causal_ema(Zt, gamma=0.95)

            # High-SNR variance-weighted PCA-64 target AND matched 64-d energy-normalized features
            Pd = apply_pca_unwhitened(H_dev[l].to("cuda"), r4_bases[l], k=64)
            Pt = apply_pca_unwhitened(H_test[l].to("cuda"), r4_bases[l], k=64)
            PMd = causal_ema(Pd, gamma=0.95)
            PMt = causal_ema(Pt, gamma=0.95)

            Sd_z = apply_r4(S_dev[l].to("cuda"), s_basis)  # [N_dev, P, 256]
            St_z = apply_r4(S_test[l].to("cuda"), s_basis)  # [N_test, P, 256]
            Od_z = apply_r4(O_dev[l].to("cuda"), o_basis)
            Ot_z = apply_r4(O_test[l].to("cuda"), o_basis)

            PSd = apply_pca_unwhitened(S_dev[l].to("cuda"), s_basis, k=64)
            PSt = apply_pca_unwhitened(S_test[l].to("cuda"), s_basis, k=64)
            POd = apply_pca_unwhitened(O_dev[l].to("cuda"), o_basis, k=64)
            POt = apply_pca_unwhitened(O_test[l].to("cuda"), o_basis, k=64)

            # Match total RMS energy per 64-d feature block strictly on dev[:n_tr] so ridge treats z, m, S, Sq identically
            def _norm_block(tr_ref, d_arr, t_arr):
                rms = tr_ref.float().pow(2).mean().sqrt().clamp(min=1e-6)
                return d_arr / rms, t_arr / rms

            pt_idx = torch.tensor(probe_ts, dtype=torch.long, device="cuda")
            Pd_n, Pt_n = _norm_block(Pd[:n_tr, pt_idx], Pd, Pt)
            PMd_n, PMt_n = _norm_block(PMd[:n_tr, pt_idx], PMd, PMt)
            PSd_n, PSt_n = _norm_block(PSd[:n_tr], PSd, PSt)
            POd_n, POt_n = _norm_block(POd[:n_tr], POd, POt)

            h9_k = {}
            for k in KS:
                y_idx = pt_idx + k
                z_tr = Zd[:n_tr, pt_idx].reshape(-1, Zd.shape[-1])
                m_tr = Md[:n_tr, pt_idx].reshape(-1, Md.shape[-1])
                s_tr = Sd_z[:n_tr].reshape(-1, Sd_z.shape[-1])
                o_tr = Od_z[:n_tr].reshape(-1, Od_z.shape[-1])
                y_tr = Zd[:n_tr, y_idx].reshape(-1, Zd.shape[-1])

                z_va = Zd[n_tr:, pt_idx].reshape(-1, Zd.shape[-1])
                m_va = Md[n_tr:, pt_idx].reshape(-1, Md.shape[-1])
                s_va = Sd_z[n_tr:].reshape(-1, Sd_z.shape[-1])
                o_va = Od_z[n_tr:].reshape(-1, Od_z.shape[-1])
                y_va = Zd[n_tr:, y_idx].reshape(-1, Zd.shape[-1])

                z_te = Zt[:, pt_idx].reshape(-1, Zt.shape[-1])
                m_te = Mt[:, pt_idx].reshape(-1, Mt.shape[-1])
                s_te = St_z.reshape(-1, St_z.shape[-1])
                o_te = Ot_z.reshape(-1, Ot_z.shape[-1])
                y_te = Zt[:, y_idx].reshape(-1, Zt.shape[-1])

                r2_z, _ = ridge_r2_eval(z_tr, y_tr, z_va, y_va, z_te, y_te)
                r2_zm, _ = ridge_r2_eval(torch.cat([z_tr, m_tr], -1), y_tr, torch.cat([z_va, m_va], -1), y_va, torch.cat([z_te, m_te], -1), y_te)
                r2_zs, _ = ridge_r2_eval(torch.cat([z_tr, s_tr], -1), y_tr, torch.cat([z_va, s_va], -1), y_va, torch.cat([z_te, s_te], -1), y_te)
                r2_zo, _ = ridge_r2_eval(torch.cat([z_tr, o_tr], -1), y_tr, torch.cat([z_va, o_va], -1), y_va, torch.cat([z_te, o_te], -1), y_te)
                r2_s_only, _ = ridge_r2_eval(s_tr, y_tr, s_va, y_va, s_te, y_te)

                # Matched 64-d energy-normalized features -> PCA-64 target (n/p > 10, zero whitening noise!)
                pz_tr = Pd_n[:n_tr, pt_idx].reshape(-1, Pd_n.shape[-1])
                pm_tr = PMd_n[:n_tr, pt_idx].reshape(-1, PMd_n.shape[-1])
                ps_tr = PSd_n[:n_tr].reshape(-1, PSd_n.shape[-1])
                po_tr = POd_n[:n_tr].reshape(-1, POd_n.shape[-1])
                py_tr = Pd[:n_tr, y_idx].reshape(-1, Pd.shape[-1])

                pz_va = Pd_n[n_tr:, pt_idx].reshape(-1, Pd_n.shape[-1])
                pm_va = PMd_n[n_tr:, pt_idx].reshape(-1, PMd_n.shape[-1])
                ps_va = PSd_n[n_tr:].reshape(-1, PSd_n.shape[-1])
                po_va = POd_n[n_tr:].reshape(-1, POd_n.shape[-1])
                py_va = Pd[n_tr:, y_idx].reshape(-1, Pd.shape[-1])

                pz_te = Pt_n[:, pt_idx].reshape(-1, Pt_n.shape[-1])
                pm_te = PMt_n[:, pt_idx].reshape(-1, PMt_n.shape[-1])
                ps_te = PSt_n.reshape(-1, PSt_n.shape[-1])
                po_te = POt_n.reshape(-1, POt_n.shape[-1])
                py_te = Pt[:, y_idx].reshape(-1, Pt.shape[-1])

                pr2_z, _ = ridge_r2_eval(pz_tr, py_tr, pz_va, py_va, pz_te, py_te)
                pr2_zm, _ = ridge_r2_eval(torch.cat([pz_tr, pm_tr], -1), py_tr, torch.cat([pz_va, pm_va], -1), py_va, torch.cat([pz_te, pm_te], -1), py_te)
                pr2_zs, _ = ridge_r2_eval(torch.cat([pz_tr, ps_tr], -1), py_tr, torch.cat([pz_va, ps_va], -1), py_va, torch.cat([pz_te, ps_te], -1), py_te)
                pr2_zo, _ = ridge_r2_eval(torch.cat([pz_tr, po_tr], -1), py_tr, torch.cat([pz_va, po_va], -1), py_va, torch.cat([pz_te, po_te], -1), py_te)
                pr2_s_only, _ = ridge_r2_eval(ps_tr, py_tr, ps_va, py_va, ps_te, py_te)

                h9_k[str(k)] = {
                    "r2_z": round(r2_z, 4),
                    "r2_zm": round(r2_zm, 4),
                    "r2_z_S256": round(r2_zs, 4),
                    "r2_z_Sq256": round(r2_zo, 4),
                    "r2_S256_only": round(r2_s_only, 4),
                    "S256_minus_EMA": round(r2_zs - r2_zm, 4),
                    "Sq256_minus_EMA": round(r2_zo - r2_zm, 4),
                    "p64_r2_z": round(pr2_z, 4),
                    "p64_r2_zm": round(pr2_zm, 4),
                    "p64_r2_z_S256": round(pr2_zs, 4),
                    "p64_r2_z_Sq256": round(pr2_zo, 4),
                    "p64_r2_S_only": round(pr2_s_only, 4),
                    "p64_S256_minus_EMA": round(pr2_zs - pr2_zm, 4),
                    "p64_Sq256_minus_EMA": round(pr2_zo - pr2_zm, 4),
                }

            suite_c[str(l)] = {
                "rel_depth": round((l + 1) / n_layers, 3),
                "S_raw_dim": s_raw_dims[l],
                "matched_dim": int(Sd_z.shape[-1]),
                "horizons": h9_k,
            }
            hk8 = h9_k["8"]
            print(
                f"    [H9] L{l:2d} (S={s_raw_dims[l]}->256d): k=8 P64 R2(z)={hk8['p64_r2_z']:.3f} "
                f"R2(z+m)={hk8['p64_r2_zm']:.3f} R2(z+S256)={hk8['p64_r2_z_S256']:.3f}({hk8['p64_S256_minus_EMA']:+.4f}) "
                f"R2(z+Sq)={hk8['p64_r2_z_Sq256']:.3f}({hk8['p64_Sq256_minus_EMA']:+.4f}) | R4 S-EMA={hk8['S256_minus_EMA']:+.4f}",
                flush=True,
            )
            del Zd, Zt, Md, Mt, Pd, Pt, PMd, PMt, Sd_z, St_z, Od_z, Ot_z, PSd, PSt, POd, POt, Pd_n, Pt_n, PMd_n, PMt_n, PSd_n, PSt_n, POd_n, POt_n
            torch.cuda.empty_cache()

    res = {
        "key": key,
        "model_id": model_id,
        "family": family,
        "n_layers": n_layers,
        "hidden_size": d_model_size,
        "n_recurrent_layers": len(rec_layers),
        "n_dev_dyn": len(dev_dyn),
        "n_test_dyn": len(test_dyn),
        "n_test_bpb": len(test_enc),
        "suite_a_xc_bpb": suite_a,
        "suite_b_p4_p9": suite_b,
        "suite_c_h9_matrix_state": suite_c,
        "seconds": round(time.time() - t0, 1),
    }

    del model, H_dev, H_test
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all", help="Comma-separated model keys or 'all'")
    ap.add_argument("--n-dev-per-set", type=int, default=20)
    ap.add_argument("--n-test-per-set", type=int, default=20)
    ap.add_argument("--max-len-bpb", type=int, default=1024)
    ap.add_argument("--L-dyn", type=int, default=512)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    if a.smoke:
        a.n_dev_per_set = max(4, a.smoke)
        a.n_test_per_set = max(4, a.smoke)
        a.max_len_bpb = 256
        a.L_dyn = 128

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_raw = load_raw_texts("dev", a.n_dev_per_set)
    test_raw = load_raw_texts("test", a.n_test_per_set)
    print(f"[P0.5] Loaded {len(dev_raw)} dev / {len(test_raw)} test pinned UTF-8 docs.", flush=True)

    wanted = None if a.models == "all" else set(a.models.split(","))
    all_results = {}
    t_all = time.time()

    for key, mid, fam, has_rec in MODEL_SPECS:
        if wanted is not None and key not in wanted:
            continue
        cpath = CACHE_DIR / f"{key}{'_smoke' if a.smoke else ''}.json"
        if cpath.exists() and not a.force:
            print(f"[P0.5] Loading cached result for {key} -> {cpath}", flush=True)
            all_results[key] = json.loads(cpath.read_text())
            continue
        try:
            r = evaluate_single_model(key, mid, fam, has_rec, dev_raw, test_raw, a.max_len_bpb, a.L_dyn, bool(a.smoke))
            write_json(cpath, r)
            all_results[key] = r
        except Exception as e:
            print(f"[P0.5] ERROR on {key} ({mid}): {type(e).__name__}: {e}", flush=True)
            all_results[key] = {"key": key, "model_id": mid, "family": fam, "error": f"{type(e).__name__}: {e}"}

    # Summarize & evaluate H9 verdict (both whitened R4 and high-SNR PCA-64)
    h9_max_gain_r4 = {}
    h9_max_gain_p64 = {}
    for k, r in all_results.items():
        if "suite_c_h9_matrix_state" in r and r["suite_c_h9_matrix_state"]:
            gains_r4, gains_p64 = [], []
            for ldata in r["suite_c_h9_matrix_state"].values():
                for hk in ("4", "8", "16"):
                    if hk in ldata["horizons"]:
                        h = ldata["horizons"][hk]
                        gains_r4.append(max(h["S256_minus_EMA"], h["Sq256_minus_EMA"]))
                        if "p64_S256_minus_EMA" in h:
                            gains_p64.append(max(h["p64_S256_minus_EMA"], h["p64_Sq256_minus_EMA"]))
            h9_max_gain_r4[k] = round(max(gains_r4), 4) if gains_r4 else 0.0
            h9_max_gain_p64[k] = round(max(gains_p64), 4) if gains_p64 else 0.0

    suffix = "_smoke" if a.smoke else ""
    out = {
        "experiment": "P0.5_Matched_Recurrent_Hybrid_Dense",
        "models": all_results,
        "h9_max_state_gain_over_ema_k4_16": h9_max_gain_r4,
        "h9_max_state_gain_over_ema_p64_k4_16": h9_max_gain_p64,
        "seconds": round(time.time() - t_all, 1),
        "provenance": provenance({"models": a.models, "smoke": a.smoke}),
    }
    write_json(OUT_DIR / f"p05_matched_recurrent{suffix}.json", out)

    md = [
        f"# P0.5 — Matched Recurrent / Hybrid / Dense Probes & `H9` Matrix-State Readout{suffix}",
        "",
        f"- **Docs:** {len(dev_raw)} dev / {len(test_raw)} test (pinned UTF-8 `en_parl`, `sv_parl`, `web25`) | **Runtime:** {out['seconds']}s",
        "",
        "## Suite A: Exact UTF-8 `docval bpb` & Tokenizer-Invariant `X-c` Copy Stratification",
        "",
        "| Model | Family | All bpb | Copy Long (>512B) | Copy Short (<=512B) | Non-Copy | `en_parl` | `sv_parl` | `web25` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _, _, _ in MODEL_SPECS:
        r = all_results.get(key)
        if not r or "error" in r:
            continue
        sa = r["suite_a_xc_bpb"]
        bg = sa["by_genre"]
        md.append(
            f"| `{key}` | {r['family']} | **{sa['all'][0]:.4f}** | {sa['copy_long'][0]:.4f} | "
            f"{sa['copy_short'][0]:.4f} | {sa['noncopy'][0]:.4f} | "
            f"{bg.get('en_parl', [0])[0]:.4f} | {bg.get('sv_parl', [0])[0]:.4f} | {bg.get('web25', [0])[0]:.4f} |"
        )

    md += [
        "",
        "## Suite B: Mid-Depth (`r≈0.50`) `P4`/`P9` Dynamics & Look-Ahead (`k=8`)",
        "",
        "| Model | Family | Layer (`r`) | Ctx (R4 / P64) | Autocorr `1/e` (R4 / P64) | R4 `R²(z)` / `ΔEMA` | P64 `R²(z)` | P64 `R²([z;m])` | P64 `F3` | P64 `ΔEMA` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _, _, _ in MODEL_SPECS:
        r = all_results.get(key)
        if not r or "error" in r or not r.get("suite_b_p4_p9"):
            continue
        sb = r["suite_b_p4_p9"]
        mid_l = min(sb.keys(), key=lambda l: abs(sb[l]["rel_depth"] - 0.50))
        m = sb[mid_l]
        x8 = m["x2"]["8"]
        md.append(
            f"| `{key}` | {r['family']} | L{mid_l} ({m['rel_depth']:.2f}) | "
            f"{m['context_share']:.3f} / {m.get('pca64_context_share', 0):.3f} | "
            f"{m['autocorr_1e_len']} / {m.get('pca64_autocorr_1e_len')} | "
            f"{x8['r2_z']:.3f} / {x8['ema_gain']:+.4f} | "
            f"{x8.get('pca64_r2_z', 0):.3f} | {x8.get('pca64_r2_zm', 0):.3f} | "
            f"{x8.get('pca64_F3_R2', 0):+.3f} | {x8.get('pca64_ema_gain', 0):+.4f} |"
        )

    md += [
        "",
        "## Suite C (`H9`): Matched 256-Dim Matrix State `S_t` & Active Readout `S_t q_t` vs. Causal EMA `m_t` (`k=8`)",
        "",
        "| Model | Layer (`r`) | Raw `S_t` dim | P64 `R²(z)` | P64 `R²([z;m])` | P64 `R²([z;S256])` (`Δ vs EMA`) | P64 `R²([z;Sq256])` (`Δ vs EMA`) | R4 `S256 - EMA` | R4 `Sq256 - EMA` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _, _, _ in MODEL_SPECS:
        r = all_results.get(key)
        if not r or "error" in r or not r.get("suite_c_h9_matrix_state"):
            continue
        for l, ld in r["suite_c_h9_matrix_state"].items():
            h8 = ld["horizons"]["8"]
            md.append(
                f"| `{key}` | L{l} ({ld['rel_depth']:.2f}) | {ld['S_raw_dim']} | "
                f"{h8.get('p64_r2_z', 0):.3f} | {h8.get('p64_r2_zm', 0):.3f} | "
                f"**{h8.get('p64_r2_z_S256', 0):.3f}** ({h8.get('p64_S256_minus_EMA', 0):+.4f}) | "
                f"**{h8.get('p64_r2_z_Sq256', 0):.3f}** ({h8.get('p64_Sq256_minus_EMA', 0):+.4f}) | "
                f"{h8['S256_minus_EMA']:+.4f} | {h8['Sq256_minus_EMA']:+.4f} |"
            )

    (OUT_DIR / f"p05_matched_recurrent{suffix}.md").write_text("\n".join(md) + "\n")
    print(f"\n[P0.5] Complete in {out['seconds']}s -> {OUT_DIR / f'p05_matched_recurrent{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()

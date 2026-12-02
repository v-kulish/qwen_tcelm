"""Velocity artifacts (TASK_P6_E1 §7.5) from the per-position scalars of the core pass.

Artifact features of position t (model independent, from the tokens):
  is_punct(x_t), log train freq of x_t and x_{t-1}, log(1+t), word_start(x_t) (leading space, or the previous token
  ends with a newline), contains_newline(x_t), is_digit(x_t), byte length of x_t, log(1 + distance to the previous
  / next sentence boundary), is_punct(x_{t-1}).
Sentence boundary: a token containing '.', '?' or '!' followed by whitespace or a newline (inside the token, or at
its end with the next token starting with whitespace).
Regressions: OLS of |v_t| and log|v_t| on all features (held-out R^2, document split), a gradient-boosted-tree
regressor on the same features (nonlinear upper bound), per-feature Spearman correlations. Curvature: angle between
v_t and v_{t+1} at sentence boundaries, at newline tokens and inside sentences.
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache

import numpy as np

from tcelm.analysis import extract as X

FEATURES = ["is_punct", "logf_cur", "logf_prev", "log1p_t", "word_start", "has_newline", "is_digit", "byte_len",
            "log1p_dist_prev_boundary", "log1p_dist_next_boundary", "is_punct_prev"]


@lru_cache(maxsize=1)
def vocab_props(vocab: int = 49152) -> dict:
    from transformers import AutoTokenizer

    from tcelm.eval.export_hf import TOKENIZER

    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    texts = [tok.convert_tokens_to_string([t]) if t is not None else ""
             for t in tok.convert_ids_to_tokens(list(range(vocab)))]

    def punct_ws(s):
        return len(s) > 0 and all(unicodedata.category(c).startswith("P") or c.isspace() for c in s)

    p = {"is_punct": np.array([punct_ws(s) for s in texts]),
         "has_newline": np.array(["\n" in s for s in texts]),
         "is_digit": np.array([s.strip().isdigit() for s in texts]),
         "byte_len": np.array([len(s.encode("utf-8")) for s in texts], dtype=np.float64),
         "starts_ws": np.array([len(s) > 0 and s[0].isspace() for s in texts]),
         "ends_newline": np.array([s.endswith("\n") for s in texts]),
         # sentence punctuation followed by whitespace inside the token / sentence punctuation as the last char
         "sent_inner": np.array([any(c in ".?!" and i + 1 < len(s) and s[i + 1].isspace()
                                     for i, c in enumerate(s)) for s in texts]),
         "sent_end": np.array([len(s) > 0 and s.rstrip(" ")[-1:] in (".", "?", "!") and not s.endswith(" ")
                               for s in texts])}
    return p


def boundaries(tokens: np.ndarray) -> np.ndarray:
    """tokens [n_docs, L] -> bool [n_docs, L]: position i is a sentence boundary token."""
    p = vocab_props()
    inner = p["sent_inner"][tokens]
    nxt_ws = np.zeros_like(inner)
    nxt_ws[:, :-1] = p["starts_ws"][tokens[:, 1:]]
    return inner | (p["sent_end"][tokens] & nxt_ws)


def features(cfg: dict, tokens: np.ndarray) -> np.ndarray:
    """Artifact features for positions t >= 1 of each row: [n_docs * (L - 1), len(FEATURES)] (doc-major)."""
    p = vocab_props()
    n, L = tokens.shape
    logf = np.log(np.load(cfg["data"]["unigram"])["all"].astype(np.float64) + 1.0)
    bnd = boundaries(tokens)
    t = np.arange(L)
    prev_b = np.full((n, L), -1)
    next_b = np.full((n, L), L)
    for r in range(n):
        idx = np.flatnonzero(bnd[r])
        # previous boundary strictly before t, next boundary at or after t
        k = np.searchsorted(idx, t, side="left")
        prev_b[r] = np.where(k > 0, idx[np.maximum(k - 1, 0)], -1)
        next_b[r] = np.where(k < len(idx), idx[np.minimum(k, len(idx) - 1)], L)
    cur, prv = tokens[:, 1:], tokens[:, :-1]
    tt = np.broadcast_to(t[1:], cur.shape)
    word_start = p["starts_ws"][cur] | p["ends_newline"][prv]
    f = np.stack([p["is_punct"][cur], logf[cur], logf[prv], np.log1p(tt), word_start, p["has_newline"][cur],
                  p["is_digit"][cur], p["byte_len"][cur], np.log1p(tt - prev_b[:, 1:]),
                  np.log1p(next_b[:, 1:] - tt), p["is_punct"][prv]], -1).astype(np.float64)
    return f.reshape(-1, len(FEATURES))


def position_classes(tokens: np.ndarray) -> np.ndarray:
    """0 = inside a sentence, 1 = sentence boundary token, 2 = newline token (paragraph), for positions t >= 1."""
    p = vocab_props()
    cur = tokens[:, 1:]
    cls = np.zeros(cur.shape, np.int8)
    cls[boundaries(tokens)[:, 1:]] = 1
    cls[p["has_newline"][cur]] = 2
    return cls.reshape(-1)


def _r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def regress(cfg: dict, scal: dict, tokens_eval: np.ndarray, gbt_max: int = 60000) -> dict:
    """Per layer and representation: held-out R^2 of OLS and GBT for |v| and log|v|, per-feature Spearman, and
    curvature by position class."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor

    F = features(cfg, tokens_eval)
    cls = position_classes(tokens_eval)
    doc = scal["doc"]
    nd = doc.max() + 1
    perm = X.rng_for(cfg["e1_seed"], "velocity/split").permutation(nd)
    train_docs = np.zeros(nd, bool)
    train_docs[perm[: nd // 2]] = True
    tr, te = train_docs[doc], ~train_docs[doc]
    Fa = np.concatenate([F, np.ones((len(F), 1))], 1)
    rng = X.rng_for(cfg["e1_seed"], "velocity/gbt")
    gtr = rng.choice(np.flatnonzero(tr), size=min(gbt_max, tr.sum()), replace=False)
    gte = rng.choice(np.flatnonzero(te), size=min(gbt_max, te.sum()), replace=False)
    reps = [str(r) for r in scal["vel_reps"]]
    vn, vc = scal["v_norm"], scal["v_cos_next"]
    out = {}
    for l in range(vn.shape[1]):
        out[l] = {}
        for r, rep in enumerate(reps):
            y = vn[:, l, r].astype(np.float64)
            res = {}
            for name, target in (("norm", y), ("log_norm", np.log(np.maximum(y, 1e-12)))):
                if target.std() == 0:
                    res[name] = None
                    continue
                coef, *_ = np.linalg.lstsq(Fa[tr], target[tr], rcond=None)
                ols = _r2(target[te], Fa[te] @ coef)
                g = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(F[gtr], target[gtr])
                res[name] = {"ols_r2_heldout": ols, "gbt_r2_heldout": _r2(target[gte], g.predict(F[gte]))}
            res["spearman"] = {f: (float(spearmanr(F[:, k], y).statistic) if F[:, k].std() > 0 and y.std() > 0
                                   else float("nan")) for k, f in enumerate(FEATURES)}
            c = vc[:, l, r].astype(np.float64)
            ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
            res["curvature_deg"] = {name: {"mean": float(np.nanmean(ang[cls == k])),
                                           "median": float(np.nanmedian(ang[cls == k])),
                                           "n": int(np.isfinite(ang[cls == k]).sum())}
                                    for k, name in enumerate(["inside_sentence", "sentence_boundary", "newline"])}
            out[l][rep] = res
    return out

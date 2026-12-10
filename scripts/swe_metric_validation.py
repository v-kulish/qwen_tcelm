"""Which intrinsic tokenizer metric tracks the change in loss? (the planner's addendum 2026-12-09 evening §3; CPU,
descriptive)

  SWELLM_SRC=<pinned 0.2.0 src> .venv/bin/python scripts/swe_metric_validation.py metrics   # tokenizer metrics per subset
  .venv/bin/python scripts/swe_metric_validation.py analyse                                 # needs Bm s0's docval_sub
  -> reports/swe/metric_validation.json, reports/swe/tokenizer_metric_validation.md (written by hand from it)

Units: three arms against A (B128 = B_128k, B64 = B_64k, Bm128 = Bm_128k) x the 15 language and genre subsets of
docval = 45 points. Δbpb = the arm's docval bpb on the subset − the mean of A's three seeds; each subset's noise is
A's SD there.
Per-subset metric differences (tokenizer − A_128k), computed on each subset's text with swellm's definitions (the
reference analyzer is B_128k's lexicon, as in swellm's D-058 metrics; frequency bands from the v2 sample's Swedish
counts; `~/swe_llm` read only):
- overhead: tokens / A's tokens − 1 (the frozen eval sets' own token counts);
- single-token share of word occurrences, by band (top 10k / 10k-100k / rarer) and overall;
- rare-form stem visibility (D-058 metric 4 within the subset);
- boundary precision and recall against the analyzer's stem-ending and compound boundaries (metric 3);
- block shares of the subset's tokens (seed, merged, fill, affix, single_char, byte_fallback);
- robustness (§2): non-local damage under OCR 3% and under old spelling, and the token cost of old spelling, per
  tokenizer (one value per arm, so they vary only between arms).
Analysis: Spearman correlations of Δbpb with each metric difference, pooled (45) and within each arm (15); partial
Spearman correlations controlling for overhead (rank residuals). Descriptive: the points are not independent.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SWE = Path.home() / "swe_llm"
SUBSETS = ["val_da", "val_nb", "val_nn", "val_is", "val_de", "val_en", "val_sv_old", "val_genre_web", "val_genre_news",
           "val_genre_blog_forum", "val_genre_admin_legal", "val_genre_reference", "val_genre_academic",
           "val_genre_fiction", "val_genre_unk"]
ARMS = {"B128": ("B_128k", "swe_B128_s0_d25"), "B64": ("B_64k", "swe_B64_s0_d25"), "Bm128": ("Bm_128k", "swe_Bm128_s0_d25")}
TOKS = ["A_128k", "B_128k", "B_64k", "Bm_128k"]
OUT = ROOT / "reports" / "swe" / "metric_validation.json"


def _setup():
    from tcelm.tokenizer import swellm_src

    if str(swellm_src()) not in sys.path:
        sys.path.insert(0, str(swellm_src()))
    import swellm.bm_compare as C

    C.COUNTS_V2 = SWE / "data" / "work" / "tokb_v2"     # read only
    C.GOLD_TOK = SWE / "frozen" / "tokenizers" / "B_128k"
    C.EVAL = SWE / "frozen" / "eval"
    return C


def metrics_for(tname: str) -> dict:
    import pyarrow.parquet as pq

    from tcelm.tokenizer import get_tokenizer

    C = _setup()
    d = SWE / "frozen" / "tokenizers" / tname
    tok = get_tokenizer(f"swe:{tname}")
    bt, _ = C.byte_table(d)
    lab = C.blocks(d)
    G = C.gold_analyzer()
    rank, low = C.band_rank("swe")
    sets = json.loads((SWE / "frozen" / "eval" / tname / "sets.json").read_text())["sets"]
    dtype = json.loads((SWE / "frozen" / "eval" / tname / "stream_meta.json").read_text())["dtype"]
    cache = {}

    def enc(s):
        r = cache.get(s)
        if r is None:
            r = cache[s] = tok.encode(s)
        return r

    out = {}
    for s in SUBSETS:
        texts = pq.read_table(SWE / "frozen" / "eval" / "A_128k" / f"{s}.texts.parquet", columns=["text"]).column(0).to_pylist()
        wc = Counter()
        for x in texts:
            wc.update(w for w in C.PRE.findall(x) if C.IS_WORD.fullmatch(w))
        single = defaultdict(lambda: [0, 0])
        bd = [0, 0, 0]
        forms, stem_of = defaultdict(set), {}
        for w, n in wc.items():
            core = w[1:] if w.startswith(" ") else w
            b = C.band_of(rank.get(core.lower()))
            ids = enc(w)
            single[b][0] += n * (len(ids) == 1)
            single[b][1] += n
            g = C.gold_pieces(G, w)
            if g is None:
                continue
            nb, cuts, an = g
            off = 1 if w.startswith(" ") else 0
            tc, pos = set(), -off
            for i in ids[:-1]:
                pos += len(bt[i])
                if 0 < pos < nb:
                    tc.add(pos)
            bd[0] += n * len(tc & cuts)
            bd[1] += n * len(tc)
            bd[2] += n * len(cuts)
            if G.lex_analyses(core.lower()) and an[0][1] == "stem":
                stem_of[w] = an[0][0]
                forms[an[0][0]].add(core.lower())
        vis = tot = 0
        for w, st in stem_of.items():
            core = (w[1:] if w.startswith(" ") else w).lower()
            if len(forms[st]) < 2 or low.get(core, 0) >= 100:
                continue
            tot += wc[w]
            vis += wc[w] * any(bt[i].decode("utf-8", "replace").lstrip(" ").lower() == st for i in enc(w))
        toks = np.fromfile(SWE / "frozen" / "eval" / tname / f"{s}.bin", dtype=dtype)
        labs = Counter(lab[toks[toks > 0]].tolist())
        nt = sum(labs.values())
        out[s] = {"n_tokens": sets[s]["n_tokens"], "n_bytes": sets[s]["n_bytes"],
                  "single_token": {b: v[0] / v[1] for b, v in single.items() if v[1]} |
                                  {"all": sum(v[0] for v in single.values()) / max(1, sum(v[1] for v in single.values()))},
                  "boundary_precision": bd[0] / max(1, bd[1]), "boundary_recall": bd[0] / max(1, bd[2]),
                  "stem_vis_rare": vis / tot if tot else None, "stem_vis_rare_occurrences": tot,
                  "blocks": {k: v / nt for k, v in labs.items()}}
    return {"tokenizer": tname, "encoder": type(tok.inner).__name__, "subsets": out}


def cmd_metrics():
    with ProcessPoolExecutor(4) as ex:
        res = {r["tokenizer"]: r for r in ex.map(metrics_for, TOKS)}
    rob = json.loads((ROOT / "reports" / "swe" / "tok_robustness.json").read_text())["results"]
    robust = {t: {"nonlocal_ocr3": rob[t]["val_sv:ocr3"]["nonlocal"], "nonlocal_old": rob[t]["val_sv:old"]["nonlocal"],
                  "cost_old": rob[t]["val_sv:old"]["tokens_ratio"] - 1, "cost_ocr3": rob[t]["val_sv:ocr3"]["tokens_ratio"] - 1}
              for t in TOKS}
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data.update({"metrics": res, "robustness": robust})
    OUT.write_text(json.dumps(data, indent=1))
    print("metrics written for", list(res))


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    x, y = _rank(np.asarray(x)), _rank(np.asarray(y))
    return float(np.corrcoef(x, y)[0, 1])


def partial_spearman(x, y, z):
    rx, ry, rz = _rank(np.asarray(x)), _rank(np.asarray(y)), _rank(np.asarray(z))
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def cmd_analyse():
    data = json.loads(OUT.read_text())
    M, R = data["metrics"], data["robustness"]
    sub = lambda run: json.loads((ROOT / "reports" / "eval" / "swe" / run / "docval_sub.json").read_text())["sets"]
    A = [sub(f"swe_A128_s{i}_d25") for i in range(3)]
    pts = []
    for arm, (tname, run) in ARMS.items():
        p = ROOT / "reports" / "eval" / "swe" / run / "docval_sub.json"
        if not p.exists():
            print(f"skip {arm}: no {p}")
            continue
        S = sub(run)
        for s in SUBSETS:
            a = [x[s]["bpb"] for x in A]
            m, ma = M[tname]["subsets"][s], M["A_128k"]["subsets"][s]
            row = {"arm": arm, "subset": s, "dbpb": S[s]["bpb"] - float(np.mean(a)), "a_sd": float(np.std(a, ddof=1)),
                   "overhead": m["n_tokens"] / ma["n_tokens"] - 1,
                   "single_all": m["single_token"]["all"] - ma["single_token"]["all"],
                   "single_top10k": m["single_token"].get("top10k", 0) - ma["single_token"].get("top10k", 0),
                   "single_10k_100k": m["single_token"].get("10k-100k", 0) - ma["single_token"].get("10k-100k", 0),
                   "single_rarer": m["single_token"].get("rarer", 0) - ma["single_token"].get("rarer", 0),
                   "boundary_precision": m["boundary_precision"] - ma["boundary_precision"],
                   "boundary_recall": m["boundary_recall"] - ma["boundary_recall"],
                   "stem_vis_rare": (m["stem_vis_rare"] or 0) - (ma["stem_vis_rare"] or 0),
                   **{f"block_{b}": m["blocks"].get(b, 0) - ma["blocks"].get(b, 0)
                      for b in ("seed", "merged", "fill", "affix", "single_char", "byte_fallback")},
                   **{k: R[tname][k] - R["A_128k"][k] for k in R[tname]}}
            pts.append(row)
    keys = [k for k in pts[0] if k not in ("arm", "subset", "dbpb", "a_sd")]
    corr = {}
    for k in keys:
        x = [p[k] for p in pts]
        y = [p["dbpb"] for p in pts]
        o = [p["overhead"] for p in pts]
        c = {"pooled": spearman(x, y) if np.ptp(x) > 1e-12 else None,
             "partial_overhead": partial_spearman(x, y, o) if k != "overhead" and np.ptp(x) > 1e-12 else None}
        for arm in ARMS:
            q = [p for p in pts if p["arm"] == arm]
            xs = [p[k] for p in q]
            c[arm] = spearman(xs, [p["dbpb"] for p in q]) if len(q) > 2 and np.ptp(xs) > 1e-12 else None
        # within subset: both sides minus the subset's mean over the arms, so only the arms' differences on the same
        # text remain (the subset's own difficulty and noise level cancel)
        sm = {s: (np.mean([p[k] for p in pts if p["subset"] == s]), np.mean([p["dbpb"] for p in pts if p["subset"] == s]))
              for s in {p["subset"] for p in pts}}
        xd = [p[k] - sm[p["subset"]][0] for p in pts]
        yd = [p["dbpb"] - sm[p["subset"]][1] for p in pts]
        c["within_subset"] = spearman(xd, yd) if np.ptp(xd) > 1e-12 else None
        corr[k] = c
    data.update({"points": pts, "spearman": corr})
    OUT.write_text(json.dumps(data, indent=1))
    for k, c in sorted(corr.items(), key=lambda kv: -abs(kv[1]["pooled"] or 0)):
        print(f"{k:22s} " + " ".join(f"{a}={v:+.2f}" if v is not None else f"{a}=  -  " for a, v in c.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "analyse"])
    a = ap.parse_args()
    cmd_metrics() if a.cmd == "metrics" else cmd_analyse()

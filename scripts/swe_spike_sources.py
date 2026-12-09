"""Where do the swe trunks' loss spikes come from? (planner's task 2026-12-09 evening §5; CPU, descriptive)

  .venv/bin/python scripts/swe_spike_sources.py [--workers 8] [--random 400] [--out reports/swe/spike_sources.json]

1. Spike batches. Spikes as in scripts/swe_seed_noise.py (ce above its centred 51-step rolling median by more than
   3 robust SDs; trunk steps after warmup, up to the trunk's end). The logged step s is the s-th update, whose loss is
   that of 0-based batch s - 1, which reads tokens [(s - 1) 2^20, s 2^20] of the run's stream (no skip ranges). Its
   documents come from the stream's doc_index; their ids are the 10B list's ordinals, the same in every stream.
2. Across tokenizers. B128, B64 (and Bm) read A's documents at other steps. Each document gets A's batch index (where
   A reads its first token). For every spike batch of an arm, the share of its tokens whose documents A reads in an
   A spike batch (spiking in any A seed, and in all three), against the same share for every non-spike batch of
   that arm (the null). A text cause shows as spike batches sharing A's spike documents far above the null.
3. Documents. Per document of the spike batches (all runs together) and of random non-spike batches: source,
   genre, era, length, zlib compression ratio, the share of non-letters and of digits, the longest run without
   whitespace, U+FFFD and other encoding damage, OCR markers, table / list lines, and exact duplicate lines within
   the document. Per batch: the token-weighted mean of each feature, its maximum, and near-duplicate documents within
   the batch (identical first 200 bytes). Spike against random batches as the AUC of each feature.
4. If one class of documents explains most shared spikes: a candidate filter rule and what it would remove (documents
   and bytes per source), over the screen region. Nothing is rebuilt.
Texts are A's tokens decoded with A's tokenizer (exact bytes). Output: numbers only, no text.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from swe_seed_noise import load, spikes_and_clips  # noqa: E402

SWE = ROOT / "data" / "swe"
R = ROOT / "reports" / "swe" / "runs"
TPS = 2 ** 20
WARMUP = 500
RUNS = {  # name: (trunk metrics dir, stream, trunk end)
    "A s0": (R / "swe_A128_s0", "A_128k/10B", 1891), "A s1": (R / "swe_A128_s1", "A_128k/10B", 1891),
    "A s2": (R / "swe_A128_s2", "A_128k/10B", 1891), "B128 s0": (R / "swe_B128_s0", "B_128k/10B", 2099),
    "B64 s0": (R / "swe_B64_s0", "B_64k/10B", 2179), "Bm s0": (R / "swe_Bm128_s0", "Bm_128k/10B_screen25", 1912)}
CLIP = 1.0


def stream_dir(s: str) -> Path:
    return SWE / "data" / "tokenized" / s / "train"


def batch_docs(doc_index: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Document ordinals in batch b and the tokens each contributes."""
    lo, hi = b * TPS, (b + 1) * TPS + 1
    d0 = int(np.searchsorted(doc_index, lo, "right") - 1)
    d1 = int(np.searchsorted(doc_index, hi, "left"))
    ords = np.arange(d0, d1)
    starts = doc_index[d0:d1]
    ends = np.append(doc_index[d0 + 1:d1], [doc_index[d1] if d1 < len(doc_index) else hi])
    toks = np.minimum(ends, hi) - np.maximum(starts, lo)
    return ords, toks


OCR = re.compile(r"(¬|ſ|\b[a-zåäö]-\s*\n\s*[a-zåäö]|[Il1]{3,}|\b[a-zåäö]{1,2}\s[a-zåäö]{1,2}\s[a-zåäö]{1,2}\s[a-zåäö]{1,2}\b)")
DAMAGE = re.compile(r"(Ã[\x80-\xbf]|Â[\x80-\xbf]|â€|�)")


def features(text: str) -> dict:
    b = text.encode("utf-8")
    n = max(len(text), 1)
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    runs = re.findall(r"\S+", text)
    lines = [x for x in text.split("\n") if x.strip()]
    nl = max(len(lines), 1)
    table = sum(1 for x in lines if x.count("|") >= 2 or x.count("\t") >= 2) / nl
    lst = sum(1 for x in lines if re.match(r"\s*([-*•·▪–]|\d+[.)])\s", x)) / nl
    dup = 1 - len(set(lines)) / nl if lines else 0.0
    return {"bytes": len(b), "compress": len(zlib.compress(b, 6)) / max(len(b), 1),
            "nonletter": 1 - letters / n, "digit": digits / n, "longest_run": max((len(r) for r in runs), default=0),
            "damage_per_kb": 1000 * len(DAMAGE.findall(text)) / max(len(b), 1),
            "ocr_per_kb": 1000 * len(OCR.findall(text)) / max(len(b), 1), "table_lines": table, "list_lines": lst,
            "dup_lines": dup, "short_lines": sum(1 for x in lines if len(x) < 30) / nl}


def _batch_job(args):
    b, = args
    from tcelm.tokenizer import get_tokenizer

    global _A
    try:
        _A
    except NameError:
        _A = (get_tokenizer("swe:A_128k"), np.load(stream_dir("A_128k/10B") / "doc_index.npy", mmap_mode="r"),
              np.load(stream_dir("A_128k/10B") / "doc_meta.npz"))
    tok, di, meta = _A
    from tcelm.data.loader import TokenStream

    ts = TokenStream(stream_dir("A_128k/10B"))
    ords, ntok = batch_docs(np.asarray(di), b)
    docs = []
    heads = {}
    for o, t in zip(ords, ntok):
        s, e = int(di[o]), int(di[o + 1]) if o + 1 < len(di) else ts.n_tokens
        ids = ts.read(s, e - s).astype(np.int64)
        text = tok.decode([int(i) for i in ids if i != 0])
        f = features(text)
        h = text[:200]
        heads[h] = heads.get(h, 0) + 1
        docs.append({"ord": int(o), "tok_in_batch": int(t), "source": int(meta["source"][o]), "genre": int(meta["genre"][o]),
                     "era": int(meta["era"][o]), "n_bytes": int(meta["n_bytes"][o]), **f})
    w = np.array([d["tok_in_batch"] for d in docs], dtype=float)
    w /= w.sum()
    agg = {}
    for k in ("compress", "nonletter", "digit", "longest_run", "damage_per_kb", "ocr_per_kb", "table_lines", "list_lines",
              "dup_lines", "short_lines"):
        v = np.array([d[k] for d in docs], dtype=float)
        agg[f"{k}_mean"] = float((w * v).sum())
        agg[f"{k}_max"] = float(v.max())
    comp = np.array([d["compress"] for d in docs])
    agg["tok_share_compress_lt_0.25"] = float(w[comp < 0.25].sum())
    agg["tok_share_largest_doc"] = float(w.max())
    full = np.array([d["n_bytes"] for d in docs], dtype=float)
    agg["tok_share_docs_over_50kB"] = float(w[full > 50_000].sum())
    agg["largest_doc_kB"] = float(full.max() / 1000)
    names = meta["source_names"].tolist()
    for k, nm in enumerate(names):
        agg[f"src_{nm}"] = float(w[np.array([d["source"] for d in docs]) == k].sum())
    agg["n_docs"] = len(docs)
    agg["near_dup_docs"] = int(sum(c - 1 for c in heads.values() if c > 1))
    return {"batch": b, "agg": agg, "docs": docs}


def auc(pos: list[float], neg: list[float]) -> float:
    x = np.array(pos + neg)
    r = x.argsort().argsort().astype(float) + 1
    # ties: average ranks
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = r[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--random", type=int, default=400)
    ap.add_argument("--out", default="reports/swe/spike_sources.json")
    a = ap.parse_args()
    t0 = time.time()
    out = {"settings": {"tokens_per_step": TPS, "warmup": WARMUP, "spike_rule": "scripts/swe_seed_noise.py"}, "runs": {}}
    # 1. spike batches per run
    spikes, dis = {}, {}
    for name, (mdir, stream, te) in RUNS.items():
        if not (mdir / "metrics.jsonl").exists():
            continue
        tr = load(mdir)["train"]
        r = spikes_and_clips(tr, WARMUP, te, CLIP)
        spikes[name] = [s - 1 for s in r.get("spike_steps", [])]  # 0-based batch index
        dis[name] = np.load(stream_dir(stream) / "doc_index.npy")
        out["runs"][name] = {"stream": stream, "trunk_end": te, "spike_batches": spikes[name],
                             "n_spikes": len(spikes[name]), "clip_events": r.get("clip_events"),
                             "grad_norm_p99": r.get("grad_norm_p99")}
    # A's batch of every document (where A reads the document's first token)
    diA = dis["A s0"]
    a_batch_of_doc = (diA // TPS).astype(np.int64)
    A_names = [n for n in spikes if n.startswith("A ")]
    near = lambda b, S: any(abs(b - x) <= 1 for x in S)
    a_any = sorted(set().union(*[set(spikes[n]) for n in A_names]))
    a_all = sorted(b for b in spikes["A s0"] if all(near(b, spikes[n]) for n in A_names))
    out["A_spike_batches"] = {"any_seed": len(a_any), "all_seeds": len(a_all), "all_seeds_list": a_all}
    a_any_set, a_all_set = set(a_any), set(a_all)
    # 2. cross-tokenizer overlap
    out["cross_tokenizer"] = {}
    for name in spikes:
        di = dis[name]
        te = RUNS[name][2]
        def share(b, S):
            ords, ntok = batch_docs(di, b)
            inA = np.array([a_batch_of_doc[o] in S for o in ords])
            return float(ntok[inA].sum() / ntok.sum())
        sp = set(spikes[name])
        rest = [b for b in range(WARMUP, te) if b not in sp and not near(b, sp)]
        res = {}
        for lab, S in (("A_any", a_any_set), ("A_all", a_all_set)):
            obs = [share(b, S) for b in spikes[name]]
            null = [share(b, S) for b in rest]
            res[lab] = {"spike_mean_share": float(np.mean(obs)) if obs else None,
                        "spike_batches_majority": int(sum(x > 0.5 for x in obs)),
                        "null_mean_share": float(np.mean(null)), "null_frac_majority": float(np.mean([x > 0.5 for x in null])),
                        "n_spikes": len(obs)}
        out["cross_tokenizer"][name] = res
    # 3. documents of spike batches (A's numbering) against random non-spike A batches
    spike_A_batches = sorted(a_any_set)
    rng = np.random.default_rng(0)
    pool = [b for b in range(WARMUP, 1891) if b not in a_any_set and not near(b, a_any_set)]
    rand = sorted(rng.choice(pool, min(a.random, len(pool)), replace=False).tolist())
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_batch_job, [(b,) for b in spike_A_batches + rand], chunksize=4))
    by = {r["batch"]: r for r in res}
    keys = list(res[0]["agg"])
    groups = {"A_any": spike_A_batches, "A_all": sorted(a_all_set)}
    out["batch_features"] = {}
    for g, bs in groups.items():
        out["batch_features"][g] = {k: {"spike_median": float(np.median([by[b]["agg"][k] for b in bs])),
                                        "random_median": float(np.median([by[b]["agg"][k] for b in rand])),
                                        "auc": auc([by[b]["agg"][k] for b in bs], [by[b]["agg"][k] for b in rand])}
                                    for k in keys}
    # per-document view: the document with the most extreme compression in each spike batch, by source
    names = np.load(stream_dir("A_128k/10B") / "doc_meta.npz")["source_names"].tolist()
    def src_share(bs):
        tot = {}
        for b in bs:
            for d in by[b]["docs"]:
                tot[names[d["source"]]] = tot.get(names[d["source"]], 0) + d["tok_in_batch"]
        s = sum(tot.values())
        return {k: v / s for k, v in sorted(tot.items(), key=lambda x: -x[1])}
    out["source_token_share"] = {"spike_A_all": src_share(sorted(a_all_set)), "random": src_share(rand)}
    def top_docs(bs):
        rows = []
        for b in bs:
            ds = sorted(by[b]["docs"], key=lambda d: d["compress"])
            d = ds[0]
            rows.append({"batch": b, "source": names[d["source"]], "genre": d["genre"], "compress": d["compress"],
                         "tok_in_batch": d["tok_in_batch"], "dup_lines": d["dup_lines"], "longest_run": d["longest_run"],
                         "table_lines": d["table_lines"], "digit": d["digit"], "ord": d["ord"]})
        return rows
    out["most_repetitive_doc_per_spike_batch"] = top_docs(sorted(a_all_set))
    out["random_most_repetitive_doc_compress"] = sorted(min(d["compress"] for d in by[b]["docs"]) for b in rand)
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("A_spike_batches", "cross_tokenizer")}, indent=1))
    for g in groups:
        top = sorted(out["batch_features"][g].items(), key=lambda kv: -abs(kv[1]["auc"] - 0.5))[:10]
        print(g, [(k, round(v["auc"], 3), round(v["spike_median"], 4), round(v["random_median"], 4)) for k, v in top])
    print(f"-> {a.out} ({out['seconds']} s)")


if __name__ == "__main__":
    main()

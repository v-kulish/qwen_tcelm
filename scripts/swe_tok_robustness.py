"""Tokenizer robustness to small input corruptions (the planner's addendum 2026-12-09 evening §2; CPU, descriptive).

  SWELLM_SRC=<pinned swellm 0.2.0 src> .venv/bin/python scripts/swe_tok_robustness.py [--docs 2000] [--workers 5] \
      [--out reports/swe/tok_robustness.json]

Tokenizers: A_128k, B_128k, B_64k, Bm_128k, Bm_64k, each through tcelm.tokenizer (swellm 0.2.0; B-family encoders
asserted). swellm's analyzer (B_128k's lexicon, as swellm's own metric code uses) and gold_pieces() are reused read
only. Text: 2,000 `val_sv` documents (numpy default_rng(0)) and all of `val_sv_old` (the natural case, clean only).

Perturbations (rule set fixed here; every random choice from default_rng([variant, document])):
- ocr1 / ocr3: k = round(p x letters) character confusions at non-overlapping sites drawn uniformly from all sites of
  the table: rn<->m, cl<->d, li<->h, e<->c, u<->n, å->a, ä->a, ö->o, and word-internal s->f (a misread long s).
- title: every word's first letter upper-cased. upper: spans of 3-8 consecutive words upper-cased, about 10% of words.
  lowerstart: the first letter of every sentence (document start, or after . ! ? and whitespace) lower-cased.
- old (pre-1906 spelling, applied to every matching lower-case word, in this order): (1) word list: värld->verld,
  världen->verlden, själv->sjelf, själva->sjelfva, gärna->gerna, hjärta->hjerta, hjärtat->hjertat, stjärna->stjerna;
  (2) hv-: vad, var, vem, vems, vilken, vilket, vilka, varför, vart, varifrån, varken, varje, varandra, vardera,
  varpå, varav, varmed, varvid, vartill -> hv + word; (3) qv-: word-initial kv -> qv; (4) neuter -tt -> -dt when the
  word minus "tt" plus "d" is a lexicon form (gott->godt, rött->rödt, brett->bredt); (5) intervocalic v -> fv
  (hava->hafva, leva->lefva, över->öfver); (6) word-final v after a vowel -> f (av->af, gav->gaf).
- sar_space / sar_hyphen (särskrivning): 20% of compound word occurrences (the analyzer's best compound split,
  >= 2 pieces) split at its first compound boundary, with a space or with a hyphen.

Metrics, per tokenizer and perturbation (word = a letter pre-token of the shared pre-tokenization regex; every
tokenizer encodes pre-tokens independently, checked against whole-document encodes):
- tokens: total tokens perturbed / clean, and tokens per word of each text;
- nonlocal: among words the perturbation changed (edit spans from difflib), the share whose token boundaries change
  outside the clean tokens that overlap the edited characters (perturbed boundaries mapped back to clean offsets);
  not defined for `upper` (every character edited);
- stem_kept: among changed words whose clean segmentation shows the analyzer's lexicon stem as a token (swellm's
  metric-4 test), the share whose perturbed segmentation still has that stem token; all edits, and edits outside
  the stem;
- fallback: the share of changed words (>= 3 letters) that end up in single-character or byte pieces only.
"""
from __future__ import annotations

import argparse
import difflib
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TOKS = ["A_128k", "B_128k", "B_64k", "Bm_128k", "Bm_64k"]
VARIANTS = ["clean", "ocr1", "ocr3", "title", "upper", "lowerstart", "old", "sar_space", "sar_hyphen"]
OCR_TABLE = [("rn", "m"), ("m", "rn"), ("cl", "d"), ("d", "cl"), ("li", "h"), ("h", "li"), ("e", "c"), ("c", "e"),
             ("u", "n"), ("n", "u"), ("å", "a"), ("ä", "a"), ("ö", "o")]
OLD_WORDS = {"värld": "verld", "världen": "verlden", "själv": "sjelf", "själva": "sjelfva", "gärna": "gerna",
             "hjärta": "hjerta", "hjärtat": "hjertat", "stjärna": "stjerna"}
HV = {"vad", "var", "vem", "vems", "vilken", "vilket", "vilka", "varför", "vart", "varifrån", "varken", "varje",
      "varandra", "vardera", "varpå", "varav", "varmed", "varvid", "vartill"}
VOW = set("aeiouyåäö")


def _swellm():
    from tcelm.tokenizer import swellm_root, swellm_src

    if str(swellm_src()) not in sys.path:
        sys.path.insert(0, str(swellm_src()))
    import regex

    from swellm.tok_a import PRETOK_REGEX
    from swellm.tokb.analyze import Analyzer

    g = swellm_root() / "frozen" / "tokenizers" / "B_128k"
    st = json.loads((g / "tokb_state.json").read_text())
    lex = pickle.load(open(g / "tokb_lexicon.pkl", "rb"))
    G = Analyzer(lex, set(st["dalin_forms"]), set(st["english_skip"]), st["prefer"])
    return regex.compile(PRETOK_REGEX), regex.compile(r" ?[\p{L}\p{M}]+"), G


def load_texts(n_docs: int) -> dict:
    import pyarrow.parquet as pq

    from tcelm.tokenizer import swellm_root

    ev = swellm_root() / "frozen" / "eval" / "A_128k"
    sv = pq.read_table(ev / "val_sv.texts.parquet", columns=["text"]).column("text").to_pylist()
    pick = sorted(np.random.default_rng(0).choice(len(sv), n_docs, replace=False).tolist())
    old = pq.read_table(ev / "val_sv_old.texts.parquet", columns=["text"]).column("text").to_pylist()
    return {"val_sv": [sv[i] for i in pick], "val_sv_old": old, "val_sv_pick": pick}


# ------------------------------------------------------------------------------------------------ perturbations
def perturb(doc: str, variant: str, seed: list, PRE, ISW, G) -> list[tuple[str, str]]:
    """(clean pre-token, perturbed text) per pre-token of the document; the perturbed text may hold several
    pre-tokens (särskrivning)."""
    pts = PRE.findall(doc)
    out = [(p, p) for p in pts]
    if variant == "clean":
        return out
    rng = np.random.default_rng(seed)
    words = [i for i, p in enumerate(pts) if ISW.fullmatch(p)]

    def core(p):
        return p[1:] if p.startswith(" ") else p

    def lead(p):
        return " " if p.startswith(" ") else ""

    if variant in ("ocr1", "ocr3"):
        p = 0.01 if variant == "ocr1" else 0.03
        letters = sum(len(core(pts[i])) for i in words)
        sites = []
        for i in words:
            c = core(pts[i])
            for a, b in OCR_TABLE:
                j = c.find(a)
                while j >= 0:
                    sites.append((i, j, a, b))
                    j = c.find(a, j + 1)
            for j in range(1, len(c) - 1):
                if c[j] == "s":
                    sites.append((i, j, "s", "f"))
        k = min(round(p * letters), len(sites))
        order = rng.permutation(len(sites))
        used, chosen = {}, []
        for o in order:
            if len(chosen) >= k:
                break
            i, j, a, b = sites[o]
            span = set(range(j, j + len(a)))
            if used.get(i, set()) & span:
                continue
            used.setdefault(i, set()).update(span)
            chosen.append(sites[o])
        by = {}
        for i, j, a, b in chosen:
            by.setdefault(i, []).append((j, a, b))
        for i, eds in by.items():
            c = core(pts[i])
            for j, a, b in sorted(eds, reverse=True):
                c = c[:j] + b + c[j + len(a):]
            out[i] = (pts[i], lead(pts[i]) + c)
    elif variant == "title":
        for i in words:
            c = core(pts[i])
            out[i] = (pts[i], lead(pts[i]) + c[:1].upper() + c[1:])
    elif variant == "upper":
        i = 0
        while i < len(words):
            if rng.random() < 0.10 / 5.5:  # spans of 3-8 words (mean 5.5) start at this rate: about 10% of words
                L = int(rng.integers(3, 9))
                for w in words[i:i + L]:
                    out[w] = (pts[w], pts[w].upper())
                i += L
            else:
                i += 1
    elif variant == "lowerstart":
        start = True
        for i, p in enumerate(pts):
            if ISW.fullmatch(p):
                if start:
                    c = core(p)
                    out[i] = (p, lead(p) + c[:1].lower() + c[1:])
                start = False
            elif p.strip() in (".", "!", "?"):
                start = True
    elif variant == "old":
        for i in words:
            c = core(pts[i])
            if not c.islower():
                continue
            w = OLD_WORDS.get(c, c)
            if w in HV:
                w = "hv" + w
            if w.startswith("kv"):
                w = "qv" + w[2:]
            if w.endswith("tt") and len(w) > 3 and G.lex_analyses(w[:-2] + "d"):
                w = w[:-2] + "dt"
            w = "".join("fv" if (ch == "v" and 0 < j < len(w) - 1 and w[j - 1] in VOW and w[j + 1] in VOW) else ch
                        for j, ch in enumerate(w))
            if len(w) >= 2 and w[-1] == "v" and w[-2] in VOW:
                w = w[:-1] + "f"
            if w != c:
                out[i] = (pts[i], lead(pts[i]) + w)
    elif variant in ("sar_space", "sar_hyphen"):
        sep = " " if variant == "sar_space" else "-"
        for i in words:
            c = core(pts[i])
            if not c.islower() or len(c) < 6:
                continue
            comp = G.compound(c)
            if not comp or len(comp) < 2 or rng.random() >= 0.20:
                continue
            cut = len(comp[0][0])
            out[i] = (pts[i], lead(pts[i]) + c[:cut] + sep + c[cut:])
    return out


# ------------------------------------------------------------------------------------------------ metrics
def boundaries(ids, tb) -> list[int]:
    b, pos = [], 0
    for i in ids[:-1]:
        pos += int(tb[i])
        b.append(pos)
    return b


def edit_spans(a: str, b: str):
    """Byte-level edit spans between clean a and perturbed b: list of (a0, a1, b0, b1)."""
    A, B = a.encode(), b.encode()
    sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
    return [(i1, i2, j1, j2) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def map_back(x: int, spans) -> int | None:
    """A perturbed byte offset in clean coordinates; None strictly inside an edited span or at an insertion point."""
    shift = 0
    for a0, a1, b0, b1 in spans:
        if x < b0 or (x == b0 and b0 < b1):
            break
        if b0 < x < b1 or x == b0 == b1:
            return None
        shift = a1 - b1  # x >= b1
    return x + shift


def run_tokenizer(args) -> dict:
    name, texts_path, n_docs = args
    from tcelm.tokenizer import get_tokenizer

    PRE, ISW, G = _swellm()
    tok = get_tokenizer(f"swe:{name}")
    tb = tok.token_bytes()
    texts = json.load(open(texts_path))
    cache = {}

    def enc(s):
        r = cache.get(s)
        if r is None:
            r = cache[s] = tok.encode(s)
        return r

    def enc_multi(s):
        ids = []
        for p in PRE.findall(s):
            ids += enc(p)
        return ids

    from swellm.bm_compare import gold_pieces

    tokstr = [tok.decode([i]).lstrip(" ").lower() for i in range(tok.vocab_size)]

    def stem_of(p):
        g = gold_pieces(G, p)
        if g is None:
            return None
        c = (p[1:] if p.startswith(" ") else p).lower()
        an = g[2]
        if G.lex_analyses(c) and an[0][1] == "stem":
            return an[0][0]
        return None

    res = {"tokenizer": name, "encoder": type(tok.inner).__name__, "provenance": tok.provenance()}
    # pre-token encoding equals whole-document encoding (checked on 30 documents)
    res["pretoken_equals_document"] = all(tok.encode(d) == enc_multi(d) for d in texts["val_sv"][:30])
    for set_name in ("val_sv", "val_sv_old"):
        docs = texts[set_name]
        variants = VARIANTS if set_name == "val_sv" else ["clean"]
        for vi, var in enumerate(variants):
            ntok = nwords = 0
            changed = nonlocal_ = defined = 0
            stem_n = stem_k = stem_out_n = stem_out_k = 0
            fb_n = fb = 0
            for d, doc in enumerate(docs):
                for cp, pp in perturb(doc, var, [vi, d], PRE, ISW, G):
                    pids = enc_multi(pp) if pp != cp else enc(cp)
                    ntok += len(pids)
                    nwords += sum(1 for x in PRE.findall(pp) if ISW.fullmatch(x))
                    if pp == cp or not ISW.fullmatch(cp):
                        continue
                    changed += 1
                    cids = enc(cp)
                    spans = edit_spans(cp, pp)
                    cb, pb = boundaries(cids, tb), boundaries(pids, tb)
                    # the clean tokens overlapping the edits
                    starts = [0] + cb
                    ends = cb + [len(cp.encode())]
                    inside = []
                    for a0, a1, b0, b1 in spans:
                        lo = max([s for s in starts if s <= a0] or [0])
                        hi = min([e for e in ends if e >= max(a1, a0 + 1)] or [len(cp.encode())])
                        inside.append((lo, hi))
                    if var != "upper":
                        defined += 1
                        out_c = {x for x in cb if not any(lo < x < hi for lo, hi in inside)}
                        mp = [map_back(x, spans) for x in pb]
                        out_p = {x for x in mp if x is not None and not any(lo < x < hi for lo, hi in inside)}
                        nonlocal_ += out_c != out_p
                    st = stem_of(cp)
                    if st is not None and any(tokstr[i] == st for i in cids):
                        stem_n += 1
                        kept = any(tokstr[i] == st for i in pids)
                        stem_k += kept
                        stl = len(st.encode()) + (1 if cp.startswith(" ") else 0)
                        if all(a0 >= stl for a0, a1, b0, b1 in spans):
                            stem_out_n += 1
                            stem_out_k += kept
                    core = pp.strip()
                    if len(core) >= 3:
                        fb_n += 1
                        fb += all(len(tokstr[i].strip()) <= 1 for i in pids)
            key = f"{set_name}:{var}"
            res[key] = {"docs": len(docs), "tokens": ntok, "words": nwords, "tokens_per_word": ntok / max(1, nwords),
                        "changed_words": changed, "nonlocal": nonlocal_ / max(1, defined) if defined else None,
                        "stem_words": stem_n, "stem_kept": stem_k / max(1, stem_n),
                        "stem_words_edit_outside_stem": stem_out_n, "stem_kept_edit_outside_stem":
                            stem_out_k / max(1, stem_out_n), "fallback": fb / max(1, fb_n)}
            print(name, key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items()},
                  flush=True)
    for var in VARIANTS[1:]:
        res[f"val_sv:{var}"]["tokens_ratio"] = res[f"val_sv:{var}"]["tokens"] / res["val_sv:clean"]["tokens"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tokenizers", nargs="+", default=TOKS)
    ap.add_argument("--out", default="reports/swe/tok_robustness.json")
    a = ap.parse_args()
    t0 = time.time()
    texts = load_texts(a.docs)
    tp = Path(a.out).with_suffix(".texts.tmp.json")
    tp.write_text(json.dumps(texts))
    try:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(run_tokenizer, [(t, str(tp), a.docs) for t in a.tokenizers]))
    finally:
        tp.unlink(missing_ok=True)
    out = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "docs_val_sv": a.docs, "val_sv_pick_seed": 0,
           "variants": VARIANTS, "results": {r["tokenizer"]: r for r in results}, "seconds": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f"-> {a.out} ({out['seconds']} s)")


if __name__ == "__main__":
    main()

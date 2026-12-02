"""Formatting robustness (TASK_P6_E1 §7.6).

Four harmless variants of each probe_fmt document (each applied alone) to the text of its first 512 tokens:
  V1 a single newline between paragraphs becomes a double newline
  V2 straight quotes become curly quotes (" -> opening / closing by context, ' -> right single quote)
  V3 one space after sentence-ending punctuation becomes two
  V4 a trailing space at the end of every line
Alignment: both versions are split into whitespace-separated words; words are matched in order (difflib on the
word sequences) and must be identical; each word maps to its last token. Unmatched words are dropped and counted.
Words before a document's first edit are identical by causality and are excluded (measured from the first edit
on); documents a variant does not change are skipped. Measures at aligned word-final tokens, in R1, R3 and R4: normalized distance |s - s'| / mean |s| and cosine, and the
same for velocities between consecutive aligned words. Reported for all aligned words and for "far" words (>= 5
words from any edit). Scale reference: the same distance between word-aligned positions of two unrelated documents.
"""
from __future__ import annotations

import difflib
import re

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.analysis.representations import affine

VARIANTS = ["V1", "V2", "V3", "V4"]
FMT_REPS = ["R1", "R3", "R4"]


def variant(text: str, v: str) -> str:
    if v == "V1":
        return re.sub(r"(?<!\n)\n(?!\n)", "\n\n", text)
    if v == "V2":
        t = re.sub(r'(^|[\s(\[{])"', lambda m: m.group(1) + "“", text)
        t = t.replace('"', "”")
        return t.replace("'", "’")
    if v == "V3":
        return re.sub(r"([.?!]) (?=\S)", r"\1  ", text)
    if v == "V4":
        return re.sub(r"(?<! )\n", " \n", text) + (" " if not text.endswith(" ") else "")
    raise ValueError(v)


def words(text: str):
    """[(word, start, end)] for whitespace-separated words."""
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def word_last_tokens(text: str, tok) -> tuple[list[int], list, list[str]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    ends = np.array([e for _, e in offs])
    starts = np.array([s for s, _ in offs])
    ws = words(text)
    last = []
    for _, s, e in ws:
        k = np.flatnonzero((starts < e) & (ends >= e))
        k = k[0] if len(k) else int(np.searchsorted(ends, e, side="left"))
        last.append(int(min(k, len(ids) - 1)))
    gaps = [text[(ws[i - 1][2] if i else 0):ws[i][1]] for i in range(len(ws))]
    return ids, last, [w for w, _, _ in ws], gaps


def align(wa, wb):
    """Index pairs (i, j) of identical words, in order."""
    sm = difflib.SequenceMatcher(a=wa, b=wb, autojunk=False)
    return [(blk.a + k, blk.b + k) for blk in sm.get_matching_blocks() for k in range(blk.size)]


def edit_distance_of_words(pairs, wa, ga, wb, gb) -> np.ndarray:
    """For each aligned original word: distance (in words) to the nearest edit (changed gap or unmatched word)."""
    n = len(wa)
    edits = set(range(n)) - {i for i, _ in pairs}
    pmap = dict(pairs)
    for i, j in pairs:
        if ga[i] != gb[j]:
            edits.add(i)
    e = np.array(sorted(edits))
    if len(e) == 0:
        return np.full(len(pairs), 10 ** 6), None
    idx = np.array([i for i, _ in pairs])
    return np.abs(idx[:, None] - e[None, :]).min(1), int(e[0])


@torch.no_grad()
def run(cfg: dict, model, tfs, ps: dict, max_docs: int = 0) -> dict:
    from transformers import AutoTokenizer

    from tcelm.eval.export_hf import TOKENIZER

    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    fmt = ps["fmt_idx"][: max_docs or None]
    mats = {rep: [affine(tfs[l], rep, "cuda", torch.float32) for l in range(X.N_LAYERS)] for rep in FMT_REPS}
    acc = {v: {"dist": [], "cos": [], "vdist": [], "vcos": [], "far": [], "unmatched": 0, "words": 0}
           for v in VARIANTS + ["unrelated"]}
    cache = {}

    def states_and_words(text):
        ids, last, ws, gaps = word_last_tokens(text, tok)
        S = X.forward_states(model, torch.tensor([ids]))[0]  # [len, NL, d]
        return S[last], ws, gaps

    def rep_vec(S):  # [n, NL, d] -> {rep: [n, NL, k]}
        return {rep: torch.stack([(S[:, l].float() - mats[rep][l][0]) @ mats[rep][l][1] for l in range(X.N_LAYERS)], 1)
                for rep in FMT_REPS}

    for di in fmt:
        text = tok.decode(ps["pid_tokens"][di].astype(np.int64).tolist())
        S0, w0, g0 = states_and_words(text)
        R0 = rep_vec(S0)
        cache[int(di)] = (R0, w0)
        for v in VARIANTS:
            S1, w1, g1 = states_and_words(variant(text, v))
            R1v = rep_vec(S1)
            pairs = align(w0, w1)
            acc[v]["unmatched"] += len(w0) - len(pairs)
            acc[v]["words"] += len(w0)
            dist_e, first = edit_distance_of_words(pairs, w0, g0, w1, g1)
            if first is None:  # the variant does not change this document
                continue
            # words before the first edit are identical by causality: measure from the first edit on
            keep = np.array([i >= first for i, _ in pairs])
            pairs, far = [p for p, k in zip(pairs, keep) if k], dist_e[keep] >= 5
            if len(pairs) < 3:
                continue
            ia = torch.tensor([i for i, _ in pairs], device="cuda")
            ib = torch.tensor([j for _, j in pairs], device="cuda")
            dist, cos, vdist, vcos = {}, {}, {}, {}
            for rep in FMT_REPS:
                a, b = R0[rep][ia], R1v[rep][ib]  # [n, NL, k]
                scale = a.norm(dim=-1).mean(0)  # [NL]
                dist[rep] = (a - b).norm(dim=-1) / scale
                cos[rep] = torch.nn.functional.cosine_similarity(a, b, dim=-1)
                va, vb = a[1:] - a[:-1], b[1:] - b[:-1]
                vscale = va.norm(dim=-1).mean(0)
                vdist[rep] = (va - vb).norm(dim=-1) / vscale
                vcos[rep] = torch.nn.functional.cosine_similarity(va, vb, dim=-1)
            acc[v]["dist"].append({r: x.cpu() for r, x in dist.items()})
            acc[v]["cos"].append({r: x.cpu() for r, x in cos.items()})
            acc[v]["vdist"].append({r: x.cpu() for r, x in vdist.items()})
            acc[v]["vcos"].append({r: x.cpu() for r, x in vcos.items()})
            acc[v]["far"].append(torch.from_numpy(far))
    # unrelated-document reference: each document vs the next one, aligned by word index
    keys = list(cache)
    for a_i, b_i in zip(keys, keys[1:] + keys[:1]):
        (Ra, wa), (Rb, wb) = cache[a_i], cache[b_i]
        n = min(len(wa), len(wb))
        acc["unrelated"]["dist"].append({rep: ((Ra[rep][:n] - Rb[rep][:n]).norm(dim=-1)
                                               / Ra[rep][:n].norm(dim=-1).mean(0)).cpu() for rep in FMT_REPS})
    out = {"n_docs": int(len(fmt)), "variants": {}}
    for v in VARIANTS + ["unrelated"]:
        a = acc[v]
        res = {"unmatched_words": a["unmatched"], "words": a["words"]} if v != "unrelated" else {}
        for rep in FMT_REPS:
            per = {}
            for l in range(X.N_LAYERS):
                d_all = torch.cat([x[rep][:, l] for x in a["dist"]]).numpy()
                ent = {"median_dist": float(np.median(d_all))}
                if v != "unrelated":
                    far = torch.cat(a["far"]).numpy()
                    c_all = torch.cat([x[rep][:, l] for x in a["cos"]]).numpy()
                    vd = torch.cat([x[rep][:, l] for x in a["vdist"]]).numpy()
                    vc = torch.cat([x[rep][:, l] for x in a["vcos"]]).numpy()
                    ent.update(median_dist_far=float(np.median(d_all[far])) if far.any() else None,
                               median_cos=float(np.median(c_all)),
                               median_cos_far=float(np.median(c_all[far])) if far.any() else None,
                               median_vel_dist=float(np.median(vd)), median_vel_cos=float(np.median(vc)),
                               n_aligned=int(len(d_all)), n_far=int(far.sum()))
                per[l] = ent
            res[rep] = per
        out["variants"][v] = res
    # the reported (not gating) number: median far distance as a fraction of the unrelated-document distance
    for v in VARIANTS:
        for rep in FMT_REPS:
            for l in range(X.N_LAYERS):
                e = out["variants"][v][rep][l]
                ref = out["variants"]["unrelated"][rep][l]["median_dist"]
                e["far_over_unrelated"] = (e["median_dist_far"] / ref) if e.get("median_dist_far") is not None else None
    return out

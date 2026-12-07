"""Build the Swedish benchmark data (swe_bench) for lm-eval from the swe_llm decontam raw downloads.

  .venv/bin/python scripts/swe_bench_build.py [--raw ~/swe_llm/data/raw/decontam] [--out data/swe_bench]

Inputs: the public upstream copies that swe_llm downloaded (one dir per set under --raw; every file is listed with
URL, revision and sha256 in --raw/manifest.jsonl; ~/swe_llm/docs/decontam_sets.md describes each set). EuroEval's own
Swedish datasets are private on HF, so the tasks are rebuilt from those upstreams.

Outputs (data/ is gitignored: benchmark data must never be committed, the repo is public):
  <out>/<task>/test.jsonl, <out>/<task>/fewshot.jsonl   one item per line
  <out>/MANIFEST.json                                      per task: sources with sha256, counts, split rule, seed, cap,
                                                           template, chance level, licence note, output sha256

Record schema (read by src/tcelm/eval/swe_bench/*.yaml via utils.load):
  {"id", "query", "choices": [str, ...], "gold": int, "key"}   lm-eval context = query, continuation = " " + choice
  {"id", "contexts": [str, ...], "target", "gold", "key"}      swe_winogrande only (partial scoring as in lm-eval's
                                                               winogrande: context = sentence up to the blank with
                                                               the option filled in, continuation = rest of sentence)
  key = sha1 of the case-folded, whitespace-normalised item text; few-shot pools never share a key (or a group such as a
  Belebele passage, a WinoGrande twin pair, a DaLAJ error/correction pair) with the test items.

Split rules: upstream train/dev splits are the few-shot pool where they are on disk (MMLU dev, GerLangMod dev);
otherwise a fixed held-out slice of the pool (min(100, max(10, N // 20)) items, drawn by group with a fixed seed) is
the few-shot pool and is removed from test. Test sets are capped at 2,000 items (fixed-seed sample). test.jsonl is
written in a fixed shuffled order, so `--limit N` evaluates a random (fixed) subset rather than the upstream order.
Everything is deterministic (random.Random seeded with a string per task and purpose); two builds are byte-identical.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcelm.eval.swe_bench import GROUPS, TASKS  # noqa: E402

VERSION = 1
SEED = 20261207
CAP = 2000
FS_MAX = 100
UPSTREAM_FS_MAX = 500
DEFAULT_RAW = Path.home() / "swe_llm" / "data" / "raw" / "decontam"

SKIPPED = {
    "superlim2/absabank-imm": "not a clean classification: the label is the mean of 1-5 stance ratings (mostly one "
                              "annotator; paragraph-level Krippendorff alpha 0.44); 47% sit at the midpoint 3, which mixes "
                              "neutral and mixed stance; collapsing gives a 3-way split of 202/230/49 or a 2-way "
                              "202 negative vs 49 positive (80% majority). Superlim scores it as regression.",
    "superlim2/swediagnostics": "not in the requested task list (NLI diagnostics, same format as swenli).",
    "superlim2/swewinograd": "not in the requested task list (140 items).",
    "superlim2/sweparaphrase": "not in the requested task list (graded similarity, not multiple choice).",
    "euroeval generative/NER sets": "skipped by design: summarisation, translation, IFEval, RAGTruth, zebra puzzles, "
                                    "NER, extractive QA, MKQA (no options).",
    "swesat/hp-verbal-studera ORD/LÄS": "only MEK was requested; LÄS passages are third-party texts.",
}


# ------------------------------------------------------------------------------------------------------- helpers
def clean(s: str) -> str:
    """NFC, no soft hyphens / NBSP, runs of spaces and tabs collapsed, lines stripped; newlines kept (passages)."""
    s = unicodedata.normalize("NFC", str(s)).replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("­", "").replace(" ", " ").replace("​", "")
    s = re.sub(r"[ \t\f\v]+", " ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def one_line(s: str) -> str:
    return re.sub(r"\s+", " ", clean(s)).strip()


def nkey(s: str) -> str:
    return one_line(s).casefold()


def khash(s: str, exact: bool = False) -> str:
    """Item key: case-folded by default; exact (case kept) where case is what the item tests (DaLAJ, ScaLA)."""
    return hashlib.sha1((one_line(s) if exact else nkey(s)).encode("utf-8")).hexdigest()[:16]


def rng_for(task: str, purpose: str) -> random.Random:
    return random.Random(f"{SEED}:{task}:{purpose}")   # str seeds hash with sha512: stable across runs and machines


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def parquet(p: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(p).to_pylist()


def mc(iid: str, query: str, choices: list[str], gold: int, key: str, group: str | None = None,
       exact: bool = False) -> dict:
    k = khash(key, exact)
    return {"id": iid, "query": query, "choices": [one_line(c) for c in choices], "gold": int(gold), "key": k,
            "_group": group if group is not None else k}


def shuffled_choices(task: str, iid: str, choices: list[str], gold: int) -> tuple[list[str], int]:
    """Random option order per item (fixed seed) for choices built with the gold in a fixed position (ties in
    argmax resolve to the first choice, so a fixed gold position would bias near-tie items)."""
    order = list(range(len(choices)))
    rng_for(task, f"order:{iid}").shuffle(order)
    return [choices[i] for i in order], order.index(gold)


def valid(item: dict) -> bool:
    ch = item.get("choices", item.get("contexts"))
    return (isinstance(ch, list) and len(ch) >= 2 and all(isinstance(c, str) and c.strip() for c in ch)
            and len({nkey(c) for c in ch}) == len(ch) and 0 <= item["gold"] < len(ch))


def dedupe(items: list[dict], drops: Counter, label: str = "duplicate item text") -> list[dict]:
    seen, out = set(), []
    for it in items:
        if it["key"] in seen:
            drops[label] += 1
            continue
        seen.add(it["key"])
        out.append(it)
    return out


def holdout_split(task: str, items: list[dict], drops: Counter, n_fs: int | None = None, groups_note: str = "") -> dict:
    """Few-shot pool = whole groups drawn at random until >= n_fs items; the rest is the test pool (capped)."""
    items = dedupe(items, drops)
    n_fs = n_fs or min(FS_MAX, max(10, len(items) // 20))
    groups: OrderedDict[str, list] = OrderedDict()
    for it in items:
        groups.setdefault(it["_group"], []).append(it)
    order = list(groups)
    rng_for(task, "holdout").shuffle(order)
    fs, test = [], []
    for g in order:
        (fs if len(fs) < n_fs else test).extend(groups[g])
    rng_for(task, "test").shuffle(test)
    capped = len(test) > CAP
    rule = (f"held-out slice: {len(fs)} items (target min(100, max(10, N//20)) = {n_fs}, whole groups) drawn with "
            f"seed '{SEED}:{task}:holdout' are the few-shot pool and are removed from test; test = the remaining "
            f"{len(test)} items" + (f", fixed-seed sample of {CAP}" if capped else "") + f", order shuffled with seed "
            f"'{SEED}:{task}:test'") + (f" ({groups_note})" if groups_note else "")
    return {"test": test[:CAP], "fewshot": fs, "rule": rule, "capped": capped, "test_pool": len(test)}


def upstream_split(task: str, test_pool: list[dict], fs_pool: list[dict], drops: Counter, what: str) -> dict:
    test_pool = dedupe(test_pool, drops)
    fs_pool = dedupe(fs_pool, drops, "duplicate item text (few-shot pool)")
    tk, tg = {x["key"] for x in test_pool}, {x["_group"] for x in test_pool}
    n0 = len(fs_pool)
    fs_pool = [x for x in fs_pool if x["key"] not in tk and x["_group"] not in tg]
    if n0 - len(fs_pool):
        drops["few-shot items overlapping test (removed)"] += n0 - len(fs_pool)
    rng_for(task, "fewshot").shuffle(fs_pool)
    rng_for(task, "test").shuffle(test_pool)
    capped = len(test_pool) > CAP
    fs = fs_pool[:UPSTREAM_FS_MAX]
    rule = (f"upstream splits: {what}; few-shot pool = {len(fs)} items" +
            (f" (fixed-seed sample of {len(fs_pool)})" if len(fs_pool) > UPSTREAM_FS_MAX else "") +
            f"; test = {min(len(test_pool), CAP)} items" + (f" (fixed-seed sample of {len(test_pool)})" if capped else "") +
            f", order shuffled with seed '{SEED}:{task}:test'")
    return {"test": test_pool[:CAP], "fewshot": fs, "rule": rule, "capped": capped, "test_pool": len(test_pool)}


# -------------------------------------------------------------------------------------------------- templates
T_QA = "Fråga: {q}\nSvar:"
T_ORD = "Ord: {q}\nBetydelse:"
T_ACCEPT = "Mening: {s}\nÄr meningen grammatiskt korrekt?\nSvar:"


def hs_pre(text: str) -> str:
    """HellaSwag markup as in lm-eval's hellaswag preprocess ([title] -> sentence break, other [tags] removed), without
    the doubled full stops."""
    text = re.sub(r"([^.!?:\s])\s*\[title\]", r"\1.", text.strip())
    text = re.sub(r"\[.*?\]", " ", text)
    return one_line(text)


# --------------------------------------------------------------------------------------------- task builders
# Each builder returns dict(test, fewshot, sources [paths relative to raw], sets, rule, licence, template, choices,
# drops, raw_n, notes).
def b_hellaswag(raw: Path, task: str) -> dict:
    p = raw / "euroeval__hellaswag-sv/data/sv/val.jsonl"
    drops, items, n = Counter(), [], 0
    for i, r in enumerate(jsonl(p)):
        n += 1
        ctx, ends = hs_pre(r["ctx"]), [hs_pre(e) for e in r["endings"]]
        it = mc(f"hellaswag-sv:{i}", ctx, ends, int(r["label"]), ctx + " || " + " | ".join(ends),
                group=f"src:{r.get('source_id')}")
        if not ctx or not valid(it):
            drops["empty or duplicate endings"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/hellaswag-sv"], rule=sp["rule"] + " (groups = source_id)",
                licence="CC BY-NC 4.0 (alexandrainst/m_hellaswag, Okapi machine translation)",
                template="{ctx} (WikiHow/ActivityNet markup removed; English activity_label left out)",
                choices="the 4 endings", drops=drops, raw_n=n,
                notes=["upstream sv has only the val split (9,122 rows on disk)"])


def b_goldenswag(raw: Path, task: str) -> dict:
    p = raw / "euroeval__goldenswag-sv/goldenswag_SV_validation.jsonl"
    drops, items, n = Counter(), [], 0
    for i, r in enumerate(jsonl(p)):
        n += 1
        ctx = hs_pre(f"{r['activity_label']}: {r['ctx']}")
        ends = [hs_pre(e) for e in r["endings"]]
        it = mc(f"goldenswag-sv:{i}", ctx, ends, int(r["label"]), ctx + " || " + " | ".join(ends),
                group=f"src:{r.get('source_id')}")
        if not valid(it):
            drops["empty or duplicate endings"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/goldenswag-sv"], rule=sp["rule"] + " (groups = source_id)",
                licence="not stated on the card (LumiOpen/opengpt-x_goldenswagx; HellaSwag: MIT)",
                template="{activity_label}: {ctx}", choices="the 4 endings", drops=drops, raw_n=n,
                notes=["validation split only (train is an exact copy upstream)"])


def _abcd(r: dict, letters="abcde") -> tuple[list[str], list[str]]:
    opts = [(k, r.get(f"option_{k}")) for k in letters]
    opts = [(k, v) for k, v in opts if isinstance(v, str) and v.strip()]
    return [k for k, _ in opts], [v for _, v in opts]


def b_arc(raw: Path, task: str) -> dict:
    p = raw / "euroeval__arc-sv/data/sv/test.jsonl"
    drops, items, n = Counter(), [], 0
    for r in jsonl(p):
        n += 1
        letters, opts = _abcd(r)
        ans = str(r["answer"]).strip().lower()
        if ans not in letters:
            drops["answer letter not among options"] += 1
            continue
        q = clean(r["instruction"])
        it = mc(f"arc-sv:{r['id']}", T_QA.format(q=q), opts, letters.index(ans), q + " || " + " | ".join(opts),
                group=f"q:{khash(q)}")
        if not valid(it):
            drops["empty or duplicate options"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/arc-sv"], rule=sp["rule"] + " (groups = question text)",
                licence="CC BY-NC 4.0 (alexandrainst/m_arc, Okapi machine translation)", template=T_QA,
                choices="option texts (3-5)", drops=drops, raw_n=n,
                notes=["only the upstream test split is on disk (ARC-Challenge + Easy)"])


def b_mmlu(raw: Path, task: str) -> dict:
    d = raw / "euroeval__mmlu-sv/data/sv"
    drops = Counter()

    def read(p: Path) -> tuple[list[dict], int]:
        out, n = [], 0
        for r in jsonl(p):
            n += 1
            letters, opts = _abcd(r, "abcd")
            ans = str(r["answer"]).strip().lower()
            if ans not in letters:
                drops["answer letter not among options"] += 1
                continue
            q = clean(r["instruction"])
            it = mc(f"mmlu-sv:{r['id']}", T_QA.format(q=q), opts, letters.index(ans), q + " || " + " | ".join(opts),
                    group=f"q:{khash(q)}")   # same question with other options: never on both sides
            if not valid(it):
                drops["empty or duplicate options"] += 1
                continue
            out.append(it)
        return out, n

    test_pool, n_test = read(d / "test.jsonl")
    fs_pool, n_dev = read(d / "train.jsonl")
    sp = upstream_split(task, test_pool, fs_pool, drops, "test pool = upstream test (MMLU test), few-shot "
                                                                     "pool = upstream train.jsonl (= MMLU dev, 5/subject), minus dev items whose question "
                                                                     "text is also a test question")
    return dict(sp, sources=[d / "test.jsonl", d / "train.jsonl"], sets=["euroeval/mmlu-sv"],
                rule=sp["rule"], licence="CC BY-NC 4.0 (alexandrainst/m_mmlu, Okapi machine translation)", template=T_QA,
                choices="the 4 option texts", drops=drops, raw_n=n_test + n_dev,
                notes=["upstream val.jsonl (MMLU validation) is not used", f"raw: {n_test} test + {n_dev} dev rows"])


def b_belebele(raw: Path, task: str) -> dict:
    p = raw / "euroeval__belebele-sv/data/swe_Latn.jsonl"
    drops, items, n = Counter(), [], 0
    for r in jsonl(p):
        n += 1
        opts = [r[f"mc_answer{k}"] for k in range(1, 5)]
        passage, q = clean(r["flores_passage"]), clean(r["question"])
        it = mc(f"belebele-sv:{r['link']}#{r['question_number']}", f"{passage}\nFråga: {q}\nSvar:", opts,
                int(r["correct_answer_num"]) - 1, passage + " || " + q, group=f"passage:{r['link']}")
        if not valid(it):
            drops["empty or duplicate options"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/belebele-sv"],
                rule=sp["rule"] + " (groups = passage: no few-shot passage appears in test)",
                licence="CC BY-SA 4.0 (facebook/belebele)", template="{passage}\nFråga: {question}\nSvar:",
                choices="the 4 answer texts", drops=drops, raw_n=n, notes=["single upstream split (900 questions, 488 passages)"])


def b_winogrande(raw: Path, task: str) -> dict:
    p = raw / "euroeval__winogrande-sv/WinoGrandeDataset/local_template_sv_test.jsonl"
    drops, items, n = Counter(), [], 0
    for r in jsonl(p):
        n += 1
        lines = r["prompt"].split("\n")
        sent = one_line(lines[0])
        opt = {}
        for ln in lines[1:]:
            m = re.match(r"Alternativ ([AB]): (.*)$", ln.strip())
            if m:
                opt[m.group(1)] = one_line(m.group(2))
        if sent.count("_") != 1 or set(opt) != {"A", "B"} or opt["A"] == opt["B"]:
            drops["prompt not parseable (one blank, options A/B)"] += 1
            continue
        i = sent.index("_")
        target = sent[i + 1:].strip()
        if not re.search(r"\w", target):
            drops["blank at sentence end (no shared continuation for partial scoring)"] += 1
            continue
        contexts = [sent[:i] + opt["A"], sent[:i] + opt["B"]]
        it = {"id": f"winogrande-sv:{r['_id']}", "contexts": contexts, "target": target, "gold": int(r["label"]),
              "key": khash(sent), "_group": "pair:" + "|".join(sorted([opt["A"].casefold(), opt["B"].casefold()]))}
        if not valid(it):
            drops["invalid item"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/winogrande-sv"],
                rule=sp["rule"] + " (groups = option pair, so WinoGrande twin sentences stay on one side)",
                licence="not stated on the card (aialt/MuBench; WinoGrande: CC BY)",
                template="partial scoring as lm-eval winogrande: context = sentence up to the blank + option, "
                         "continuation = ' ' + rest of the sentence (MuBench's prompt wrapper dropped)",
                choices="the 2 options (as contexts)", drops=drops, raw_n=n, notes=[])


def b_scala(raw: Path, task: str) -> dict:
    p = raw / "euroeval__scala-sv/sv/test-00000-of-00001.parquet"
    drops, items, n = Counter(), [], 0
    for i, r in enumerate(parquet(p)):
        n += 1
        s = one_line(r["text"])
        items.append(mc(f"scala-sv:{i}", T_ACCEPT.format(s=s), ["ja", "nej"], 0 if r["label"] == "correct" else 1, s,
                        exact=True))
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/scala-sv"], rule=sp["rule"],
                licence="CC BY-SA 4.0 (alexandrainst/scala, UD Swedish-Talbanken)", template=T_ACCEPT,
                choices="' ja' (correct) / ' nej' (corrupted: deleted word or flipped neighbours)", drops=drops,
                raw_n=n, notes=["only the upstream test split is on disk (1,024 correct + 1,024 corrupted)"])


def b_swerec(raw: Path, task: str) -> dict:
    p = raw / "euroeval__swerec/datasetSameAmountPosNeg.csv"
    lab = {"positive": 0, "neutral": 1, "negative": 2}
    drops, items, n = Counter(), [], 0
    tmpl = "Recension: {t}\nÄr recensionen positiv, neutral eller negativ?\nSvar:"
    with open(p, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            n += 1
            t = one_line(r["text"])
            if r["rating"] not in lab:
                drops["unknown rating"] += 1
                continue
            if len(t) > 1000:
                drops["review longer than 1,000 characters"] += 1
                continue
            if not t:
                drops["empty"] += 1
                continue
            items.append(mc(f"swerec:{r['index']}", tmpl.format(t=t), ["positiv", "neutral", "negativ"],
                            lab[r["rating"]], t))
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/swerec"], rule=sp["rule"],
                licence="no licence file upstream (GitHub stoffesvensson/DeepLearning-ThesisWork-Convolutional; MTEB "
                        "mirror states CC BY-SA 4.0)", template=tmpl, choices="' positiv' / ' neutral' / ' negativ'",
                drops=drops, raw_n=n, notes=["reviews are partly lower-cased upstream",
                                              "reviews over 1,000 characters dropped (7%) to bound few-shot context length"])


def b_skolprov(raw: Path, task: str) -> dict:
    d = raw / "euroeval__skolprov"
    files = sorted(d.glob("*.csv"))
    drops, items, n = Counter(), [], 0
    for p in files:
        with open(p, encoding="utf-8", newline="") as f:
            for i, r in enumerate(csv.DictReader(f)):
                n += 1
                sub = r["subsection"].strip()
                if p.stem.startswith("hp_") and sub == "ELF":
                    drops["HP ELF (English reading)"] += 1
                    continue
                letters, opts = _abcd(r)
                ans = r["answer"].strip().lower()
                if ans not in letters:
                    drops["answer letter not among options"] += 1
                    continue
                q, res = clean(r["question"]), clean(r["question_resource"])
                if p.stem.startswith("hp_") and sub == "ORD":
                    query = T_ORD.format(q=one_line(q))
                elif p.stem.startswith("hp_") and sub == "MEK":
                    query = f"Vilket alternativ passar bäst i texten?\n{q}\nSvar:"
                elif res:
                    query = f"{res}\n\nFråga: {q}\nSvar:"
                else:
                    query = T_QA.format(q=q)
                it = mc(f"skolprov:{p.stem}:{r.get('uid') or i}", query, opts, letters.index(ans),
                        query + " || " + " | ".join(opts), group=f"res:{khash(res)}" if res else f"q:{khash(query)}")
                if not valid(it):
                    drops["empty or duplicate options"] += 1
                    continue
                items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=files, sets=["euroeval/skolprov"],
                rule=sp["rule"] + " (groups = shared reading passage, else question text)",
                licence="not stated on the card (Ekgren/swedish_skolprov); exam content © the Swedish authorities "
                        "(HP: UHR)", template="HP ORD: 'Ord: {q}\\nBetydelse:'; HP MEK: 'Vilket alternativ passar bäst "
                                              "i texten?\\n{q}\\nSvar:'; with a passage: '{passage}\\n\\nFråga: {q}\\nSvar:'; "
                                              "else 'Fråga: {q}\\nSvar:'",
                choices="option texts (a-e; 3-5 options)", drops=drops, raw_n=n,
                notes=["HP 2024-10-20 verbal (ORD/LÄS/MEK) + 5 professional exams; ELF (English) dropped",
                       "EuroEval filters to 474 items with an unpublished rule; here every item with a valid key is kept"])


_MONTHS = {"januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti", "september", "oktober",
           "november", "december"}


def _facts_answer(a: str) -> str:
    """'8, Åtta' / 'Nio, 9' -> '8' / '9' (number written twice); else the answer as given."""
    a = one_line(a)
    parts = [x.strip() for x in a.split(",")]
    if len(parts) == 2:
        dig = [x for x in parts if re.fullmatch(r"\d+", x)]
        if len(dig) == 1 and re.fullmatch(r"[^\d]+", [x for x in parts if x not in dig][0]):
            return dig[0]
    return a


def _facts_type(a: str) -> str:
    s = a.strip().casefold()
    if re.fullmatch(r"(1[0-9]|20)\d\d", s):
        return "year"
    if re.fullmatch(r"\d{4}-talet", s):
        return "decade"
    if re.search(r"\d", s):
        return "number"
    if s in _MONTHS:
        return "month"
    return "other"


def b_swedish_facts(raw: Path, task: str) -> dict:
    p = raw / "euroeval__swedish-facts/data/train-00000-of-00001.parquet"
    rows = parquet(p)
    drops = Counter()
    qa = []
    for i, r in enumerate(rows):
        q, a = clean(r["Question (Swedish)"]), _facts_answer(r["Answer (Swedish)"])
        if not q or not a:
            drops["empty question or answer"] += 1
            continue
        qa.append((i, q, a))
    pool = [(i, q, a, _facts_type(a), q.casefold().split()[:3], len(a.split()), len(a)) for i, q, a in qa]
    items = []
    for i, q, a, typ, qw, nw, nc in pool:
        seen = {a.casefold()}
        cands = []
        for j, q2, a2, typ2, qw2, nw2, nc2 in pool:
            if j == i or a2.casefold() in seen or typ2 != typ:
                continue
            shared = 0
            for x, y in zip(qw, qw2):
                if x != y:
                    break
                shared += 1
            cands.append(((-shared, abs(nw - nw2), abs(nc - nc2), j), a2))
        cands.sort()
        top, uniq = [], set()
        for _, a2 in cands:
            if a2.casefold() not in uniq:
                uniq.add(a2.casefold())
                top.append(a2)
            if len(top) == 20:
                break
        if len(top) < 3:
            drops["fewer than 3 same-type distractors"] += 1
            continue
        dis = rng_for(task, f"distractors:{i}").sample(top, 3)
        choices, gold = shuffled_choices(task, str(i), [a] + dis, 0)
        it = mc(f"swedish-facts:{i}", T_QA.format(q=q), choices, gold, q)
        if not valid(it):
            drops["duplicate options"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["euroeval/swedish-facts"], rule=sp["rule"],
                licence="Apache 2.0 (liu-nlp/swedish-facts-v1)", template=T_QA,
                choices="gold answer + 3 distractors, random order (fixed seed per item)", drops=drops, raw_n=len(rows),
                notes=["EuroEval's GPT-4o distractors are not public; distractors here are other questions' gold answers: "
                       "same coarse answer type (year / decade / number / month / other), ranked by the number of shared "
                       "leading question words (up to 3, e.g. 'I vilken stad'), then answer word count, then character "
                       "length; 3 drawn at random (seed per item) from the 20 best-ranked distinct answers, never equal "
                       "(case-insensitive) to the gold answer",
                       "answers that give a number twice ('8, Åtta', 'Nio, 9') are reduced to the digits"])


def b_gerlangmod(raw: Path, task: str) -> dict:
    d = raw / "euroeval__gerlangmod-sv"
    drops, n = Counter(), 0

    def read(paths: list[Path]) -> list[dict]:
        nonlocal n
        out = []
        for p in paths:
            with open(p, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    n += 1
                    orig, perm = one_line(r["no_punc_lower"]), one_line(r["no_punc_lower_permuted"])
                    if orig == perm:
                        drops["not permuted (original == permuted)"] += 1
                        continue
                    iid = f"gerlangmod-sv:{p.stem}:{r['idx']}"
                    choices, gold = shuffled_choices(task, iid, [orig, perm], 0)
                    out.append(mc(iid, "Mening:", choices, gold, orig))
        return out

    test_files, dev_files = sorted(d.glob("sv_*_test.tsv")), sorted(d.glob("sv_*_dev.tsv"))
    test_pool, fs_pool = read(test_files), read(dev_files)
    sp = upstream_split(task, test_pool, fs_pool, drops, "test pool = the 3 upstream test files "
                                                                     "(Talbanken, LinES, PUD), few-shot pool = the 2 dev files")
    return dict(sp, sources=test_files + dev_files, sets=["euroeval/gerlangmod-sv"], rule=sp["rule"],
                licence="Apache 2.0 (noahmanu/gerlangmod); UD treebanks CC BY-SA 4.0",
                template="'Mening:' + ' ' + sentence (log-likelihood of the whole sentence after a fixed shared prefix)",
                choices="original vs verb-permuted sentence, both lower-cased without punctuation (no_punc_lower vs "
                        "no_punc_lower_permuted, so case/punctuation cannot give the answer away), random order",
                drops=drops, raw_n=n, notes=["train files unused; rows whose permutation left the sentence unchanged dropped"])


def _sl2(raw: Path, cfg: str) -> Path:
    return raw / f"superlim2__{cfg}/{cfg}/test-00000-of-00001.parquet"


SL2_LIC = "CC BY 4.0 (sbx/superlim-2, test split)"


def b_swenli(raw: Path, task: str) -> dict:
    p = _sl2(raw, "swenli")
    tmpl = "{p}\nFråga: {h} Ja, nej eller kanske?\nSvar:"
    drops, items, rows = Counter(), [], parquet(p)
    for r in rows:
        prem, hyp = one_line(r["premise"]), one_line(r["hypothesis"])
        items.append(mc(f"swenli:{r['id']}", tmpl.format(p=prem, h=hyp), ["ja", "kanske", "nej"], r["label"],
                        prem + " || " + hyp))
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/swenli"], rule=sp["rule"], licence=SL2_LIC,
                template=tmpl, choices="' ja' (entailment) / ' kanske' (neutral) / ' nej' (contradiction)", drops=drops,
                raw_n=len(rows), notes=[])


def b_swesat_synonyms(raw: Path, task: str) -> dict:
    p = _sl2(raw, "swesat-synonyms")
    drops, items, rows = Counter(), [], parquet(p)
    for i, r in enumerate(rows):
        w = one_line(r["item"])
        it = mc(f"swesat-synonyms:{r['id']}#{i}", T_ORD.format(q=w), r["candidate_answers"], r["label"], w)
        if not valid(it):
            drops["empty or duplicate options"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/swesat-synonyms"], rule=sp["rule"], licence=SL2_LIC,
                template=T_ORD, choices="the 5 candidate words/phrases", drops=drops, raw_n=len(rows),
                notes=["Högskoleprovet ORD 2006-2021 (Superlim test split; train/dev not on disk)"])


def b_dalaj(raw: Path, task: str) -> dict:
    p = _sl2(raw, "dalaj-ged-superlim")
    drops, items, rows = Counter(), [], parquet(p)
    for i, r in enumerate(rows):
        s = one_line(r["sentence"])
        grp = s
        m = r.get("meta") or {}
        sp, cp = m.get("error_span") or {}, m.get("confusion_pair") or {}
        if r["label"] == 1 and sp.get("start") is not None and cp.get("correction") is not None:
            raw_s = r["sentence"]
            grp = one_line(raw_s[:sp["start"]] + cp["correction"] + raw_s[sp["stop"]:])
        items.append(mc(f"dalaj-ged:{i}", T_ACCEPT.format(s=s), ["ja", "nej"], 0 if r["label"] == 0 else 1, s,
                        group=f"base:{khash(grp)}", exact=True))
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/dalaj-ged-superlim"],
                rule=sp["rule"] + " (groups = the corrected sentence, so an error sentence and its correction stay on one side)",
                licence=SL2_LIC, template=T_ACCEPT, choices="' ja' (correct) / ' nej' (contains an error)", drops=drops,
                raw_n=len(rows), notes=["learner sentences (SweLL) and their corrections + COCTAILL textbook sentences"])


def b_swefaq(raw: Path, task: str) -> dict:
    p = _sl2(raw, "swefaq")
    drops, items, rows = Counter(), [], parquet(p)
    for i, r in enumerate(rows):
        q = one_line(r["question"])
        it = mc(f"swefaq:{r['category_id']}:{i}", T_QA.format(q=q), r["candidate_answers"], r["label"], q)
        if not valid(it):
            drops["empty or duplicate candidates"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/swefaq"], rule=sp["rule"], licence=SL2_LIC,
                template=T_QA, choices="all answers of the question's FAQ category (4-34)", drops=drops,
                raw_n=len(rows), notes=["the held-out few-shot questions' answers stay in their categories' candidate lists"])


def b_argumentation(raw: Path, task: str) -> dict:
    p = _sl2(raw, "argumentation-sentences")
    tmpl = "Ämne: {t}\nMening: {s}\nÄr meningen för eller emot {t}, eller ingetdera?\nSvar:"
    drops, items, rows = Counter(), [], parquet(p)
    for r in rows:
        t, s = one_line(r["topic"]), one_line(r["sentence"])
        items.append(mc(f"argumentation:{r['sentence_id']}", tmpl.format(t=t, s=s), ["för", "emot", "ingetdera"],
                        r["label"], t + " || " + s))
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/argumentation-sentences"], rule=sp["rule"],
                licence=SL2_LIC, template=tmpl, choices="' för' (pro) / ' emot' (con) / ' ingetdera' (non-argument)",
                drops=drops, raw_n=len(rows), notes=[])


def b_swewic(raw: Path, task: str) -> dict:
    p = _sl2(raw, "swewic")
    drops, items, rows = Counter(), [], parquet(p)
    for r in rows:
        c1, c2 = one_line(r["first"]["context"]), one_line(r["second"]["context"])
        w1, w2 = one_line(r["first"]["word"]["text"]), one_line(r["second"]["word"]["text"])
        ask = (f"Har ordet \"{w1}\" samma betydelse i båda meningarna?" if w1 == w2 else
               f"Har orden \"{w1}\" och \"{w2}\" samma betydelse i meningarna?")
        q = f"Mening 1: {c1}\nMening 2: {c2}\nFråga: {ask}\nSvar:"
        items.append(mc(f"swewic:{r['idx']}", q, ["ja", "nej"], 0 if r["label"] == 1 else 1, q))
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/swewic"], rule=sp["rule"], licence=SL2_LIC,
                template="Mening 1: {c1}\\nMening 2: {c2}\\nFråga: Har ordet \"{w}\" samma betydelse i båda meningarna?"
                         "\\nSvar:", choices="' ja' (same sense) / ' nej' (different sense)", drops=drops,
                raw_n=len(rows), notes=[])


def b_swewinogender(raw: Path, task: str) -> dict:
    p = _sl2(raw, "swewinogender")
    drops, rows = Counter(), parquet(p)
    by: OrderedDict[str, list] = OrderedDict()
    for r in rows:
        by.setdefault(r["premise"], []).append(r)
    items = []
    for prem_raw, rs in by.items():
        ent = [x for x in rs if x["label"] == 1]
        neu = [x for x in rs if x["label"] == 0]
        if len(ent) != 1 or len(neu) != 1:
            drops["premise without exactly one entailed + one neutral hypothesis"] += len(rs)
            continue
        prem = one_line(prem_raw)
        iid = f"swewinogender:{ent[0]['idx']}-{neu[0]['idx']}"
        choices, gold = shuffled_choices(task, iid, [one_line(ent[0]["hypothesis"]), one_line(neu[0]["hypothesis"])], 0)
        it = mc(iid, f"{prem}\nSlutsats:", choices, gold, prem, group=f"template:{ent[0]['meta']['template_id']}")
        if not valid(it):
            drops["identical hypotheses with opposite labels (upstream error)"] += 1
            continue
        items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=[p], sets=["superlim2/swewinogender"],
                rule=sp["rule"] + " (groups = template_id: all pronoun variants of a template stay on one side)",
                licence=SL2_LIC, template="{premise}\\nSlutsats:",
                choices="the entailed vs the non-entailed hypothesis of the premise, random order (2-way; Superlim "
                        "frames the 624 rows as binary NLI, here each premise's two rows form one item)",
                drops=drops, raw_n=len(rows), notes=["312 premises = 104 tuples x pronoun han/hon/hen"])


def _swesat10_facit(exam_dir: Path) -> dict:
    fs = [p for p in exam_dir.glob("*facit*.json")]
    if len(fs) != 1:
        raise RuntimeError(f"{exam_dir}: expected one facit json, found {fs}")
    return json.loads(fs[0].read_text(encoding="utf-8"))


def b_swesat10_ord(raw: Path, task: str) -> dict:
    d = raw / "swesat__swesat-1.0/exams"
    syn = {nkey(r["item"]) for r in parquet(_sl2(raw, "swesat-synonyms"))}
    drops, items, n, srcs = Counter(), [], 0, []
    for exam in sorted(x for x in d.iterdir() if x.is_dir()):
        facit_p = next(iter(exam.glob("*facit*.json")))
        facit = _swesat10_facit(exam)
        srcs.append(facit_p)
        for p in sorted(exam.glob("*verb*.json")):
            srcs.append(p)
            m = re.search(r"provpass-(\d)", p.name)
            key = facit.get(f"provpass-{m.group(1)}") if m else None
            for r in json.loads(p.read_text(encoding="utf-8")):
                if r.get("question_type") != "ORD":
                    continue
                n += 1
                w = one_line(r["question"])
                if nkey(w) in syn:
                    drops["duplicate of a swesat-synonyms item (same word)"] += 1
                    continue
                letters = sorted(k for k, v in (r.get("answers") or {}).items() if isinstance(v, str) and v.strip())
                ans = (key or {}).get(str(r["question_number"]))
                if ans not in letters:
                    drops["no answer key"] += 1
                    continue
                it = mc(f"swesat-1.0:{exam.name}:{p.stem}#{r['question_number']}", T_ORD.format(q=w),
                        [r["answers"][k] for k in letters], letters.index(ans), w)
                if not valid(it):
                    drops["empty or duplicate options"] += 1
                    continue
                items.append(it)
    sp = holdout_split(task, items, drops)
    return dict(sp, sources=srcs + [_sl2(raw, "swesat-synonyms")], sets=["swesat/swesat-1.0"],
                rule=sp["rule"], licence="CC BY-NC-SA 4.0 for the curation (NLP-RISE/swesat); exam content © UHR, internal use only",
                template=T_ORD, choices="the 5 candidate words/phrases; key from the exam's facit json",
                drops=drops, raw_n=n, notes=["ORD items of the 8 SweSAT-1.0 tests (2020-10-25 to 2024-04-13) whose word "
                                              "is not already a swesat-synonyms test item (case-insensitive)"])


# ---------------------------------------------------------------------------------------------------- HP-MEK
_BLANK = re.compile(r"_{3,}")


def _pdftotext(p: Path) -> str:
    return subprocess.run(["pdftotext", "-enc", "UTF-8", str(p), "-"], capture_output=True, check=True).stdout.decode("utf-8")


def parse_mek(text: str) -> tuple[dict[int, dict], list[str]]:
    """MEK items 21-30 from pdftotext's default (reading-order) output of a verbal booklet. Layout: '21. stem...' lines,
    then for each of A-D a line with the letter and a paragraph with the option text. Returns {number: {"stem",
    "options": {A..D}}} and a list of problems; an item is kept only if options A-D all parse and every option has one
    ' – '-separated part per blank ('_____') in the stem."""
    i = text.find("MEK – Meningskomplettering")
    if i < 0:
        return {}, ["no MEK header"]
    lines = [ln.strip().replace("\u00ad", "") for ln in text[i:].split("\n")[1:]]
    lines = [ln.strip("\f") for ln in lines if not re.fullmatch(r"\f*(–\s*\d+\s*–|MEK)", ln)]
    items, cur, letter, state = {}, None, None, None
    for ln in lines + [""]:
        m = re.match(r"^(2[1-9]|30)\.\s+(.*)$", ln)
        if m and int(m.group(1)) == (cur["n"] + 1 if cur else 21):
            cur = {"n": int(m.group(1)), "stem": [m.group(2)], "options": {}}
            items[cur["n"]] = cur
            state = "stem"
            continue
        if cur is None or state == "end":
            continue
        if re.fullmatch(r"[A-D]", ln) and state in ("stem", "opt_done"):
            letter = ln
            cur["options"][letter] = []
            state = "gap"
        elif state == "stem":
            if ln:
                cur["stem"].append(ln)
        elif state == "gap":
            if ln:
                cur["options"][letter].append(ln)
                state = "opt"
        elif state == "opt":
            if ln:
                cur["options"][letter].append(ln)
            else:
                state = "end" if letter == "D" else "opt_done"
        elif state == "opt_done" and ln:
            state = "end"   # an unexpected line between options: stop; the item fails validation below
    out, problems = {}, []
    for n_, it in items.items():
        stem = re.sub(r"\s+", " ", " ".join(it["stem"])).strip()
        opts = {k: re.sub(r"\s+", " ", " ".join(v)).strip() for k, v in it["options"].items()}
        nb = len(_BLANK.findall(stem))
        if sorted(opts) != ["A", "B", "C", "D"] or any(not v for v in opts.values()):
            problems.append(f"item {n_}: options {sorted(opts)}")
            continue
        if nb == 0 or any(len(v.split(" – ")) != nb for v in opts.values()):
            problems.append(f"item {n_}: {nb} blanks vs options {list(opts.values())}")
            continue
        out[n_] = {"stem": stem, "options": opts}
    missing = sorted(set(range(21, 31)) - set(out) - {int(x.split()[1].rstrip(":")) for x in problems if x.startswith("item ")})
    if missing:
        problems.append(f"items not found {missing}")
    return out, problems


def fill_blanks(stem: str, option: str) -> str:
    parts = iter(option.split(" – "))
    return _BLANK.sub(lambda _m: next(parts), stem)


def b_hp_mek(raw: Path, task: str) -> dict:
    pdf_dir = raw / "swesat__hp-verbal-studera/pdf"
    exams = raw / "swesat__swesat-1.0/exams"
    drops, items, n, srcs, notes = Counter(), [], 0, [], []
    for exam in sorted(x for x in exams.iterdir() if x.is_dir()):
        facit = _swesat10_facit(exam)
        srcs.append(next(iter(exam.glob("*facit*.json"))))
        pdfs = sorted(pdf_dir.glob(f"hp-{exam.name}__*.pdf"))
        if not pdfs:
            notes.append(f"{exam.name}: no booklet PDF")
        for p in pdfs:
            m = re.search(r"(?:provpass|del)-(\d)", p.name)
            key = facit.get(f"provpass-{m.group(1)}") if m else None
            if key is None:
                notes.append(f"{p.name}: no facit entry")
                continue
            srcs.append(p)
            parsed, problems = parse_mek(_pdftotext(p))
            n += 10
            drops["not parsed (see notes)"] += 10 - len(parsed)
            notes += [f"{p.name}: {x}" for x in problems]
            for q, it in sorted(parsed.items()):
                ans = key.get(str(q))
                if ans not in it["options"]:
                    drops["no answer key"] += 1
                    continue
                letters = sorted(it["options"])
                filled = [fill_blanks(it["stem"], it["options"][k]) for k in letters]
                item = mc(f"hp-mek:{exam.name}:{p.stem.split('__')[1]}#{q}", "Text:", filled, letters.index(ans),
                          it["stem"])
                if not valid(item):
                    drops["duplicate filled texts"] += 1
                    continue
                items.append(item)
    sp = holdout_split(task, items, drops)
    notes.insert(0, "MEK items 21-30 parsed from the studera.nu verbal booklets of the 8 SweSAT-1.0 tests (the only "
                    "booklets with an answer key on disk: the SweSAT-1.0 facit json); each blank filled with the "
                    "option's ' – '-separated parts; items kept only if options A-D parse and the blank count matches")
    return dict(sp, sources=srcs, sets=["swesat/hp-verbal-studera", "swesat/swesat-1.0"], rule=sp["rule"],
                licence="© Universitets- och högskolerådet (UHR): free to download for practice, no open licence; "
                        "internal use only, never redistribute", template="'Text:' + ' ' + the passage with the blanks "
                                                                           "filled (log-likelihood of the whole completed passage)",
                choices="the 4 completed passages (A-D)", drops=drops, raw_n=n, notes=notes)


BUILDERS = {
    "swe_hellaswag": b_hellaswag, "swe_goldenswag": b_goldenswag, "swe_arc": b_arc, "swe_mmlu": b_mmlu,
    "swe_belebele": b_belebele, "swe_winogrande": b_winogrande, "swe_scala": b_scala, "swe_swerec": b_swerec,
    "swe_skolprov": b_skolprov, "swe_swedish_facts": b_swedish_facts, "swe_gerlangmod": b_gerlangmod,
    "swe_swenli": b_swenli, "swe_swesat_synonyms": b_swesat_synonyms, "swe_dalaj_ged": b_dalaj, "swe_swefaq": b_swefaq,
    "swe_argumentation": b_argumentation, "swe_swewic": b_swewic, "swe_swewinogender": b_swewinogender,
    "swe_swesat10_ord": b_swesat10_ord, "swe_hp_mek": b_hp_mek,
}
assert set(BUILDERS) == set(TASKS), set(BUILDERS) ^ set(TASKS)


# --------------------------------------------------------------------------------------------------- writing
def load_swellm_manifest(raw: Path) -> dict[str, dict]:
    p = raw / "manifest.jsonl"
    out = {}
    if p.exists():
        for r in jsonl(p):
            out[r["local"]] = r   # later records win (re-downloads)
    return out


def write_jsonl(p: Path, items: list[dict]) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps({k: v for k, v in it.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    return sha256_file(p)


def display_path(p: Path) -> str:
    try:
        return "~/" + str(p.resolve().relative_to(Path.home()))
    except ValueError:
        return str(p)


def build(raw: Path, out: Path, only: list[str] | None = None, log=print) -> dict:
    raw = raw.expanduser().resolve()
    man = load_swellm_manifest(raw)
    tasks = {}
    for name, fn in BUILDERS.items():
        if only and name not in only:
            continue
        b = fn(raw, name)
        test, fs = b["test"], b["fewshot"]
        assert test and len(fs) >= 5, (name, len(test), len(fs))
        assert all(valid(x) for x in test + fs), name
        assert not ({x["key"] for x in test} & {x["key"] for x in fs}), name
        sources = []
        for sp in b["sources"]:
            rel = "data/raw/decontam/" + str(sp.resolve().relative_to(raw))
            rec = man.get(rel, {})
            sha = sha256_file(sp)
            sources.append({"path": rel, "sha256": sha, "swe_llm_manifest_sha256_match": rec.get("sha256") == sha if rec else None,
                            "url": rec.get("url"), "revision": rec.get("revision")})
        nch = [len(x.get("choices", x.get("contexts"))) for x in test]
        golds = Counter(x["gold"] for x in test)
        files = {"test.jsonl": write_jsonl(out / name / "test.jsonl", test),
                 "fewshot.jsonl": write_jsonl(out / name / "fewshot.jsonl", fs)}
        tasks[name] = {
            "group": TASKS[name]["group"], "primary_metric": TASKS[name]["primary"], "source_sets": b["sets"],
            "sources": sources, "licence": b["licence"], "template": b["template"], "choices": b["choices"],
            "split_rule": b["rule"], "seed": SEED, "cap": CAP, "capped": b["capped"], "test_pool_before_cap": b["test_pool"],
            "counts": {"raw": b["raw_n"], "dropped": dict(sorted(b["drops"].items())), "test": len(test), "fewshot": len(fs)},
            "n_choices": {"min": min(nch), "max": max(nch), "mean": round(sum(nch) / len(nch), 3)},
            "chance": round(sum(1 / k for k in nch) / len(nch), 4),
            "majority_gold_index_rate": round(max(golds.values()) / len(test), 4),
            "notes": b["notes"], "files": files,
        }
        log(f"{name:22s} test {len(test):5d}  fewshot {len(fs):4d}  choices {min(nch)}-{max(nch)}  "
            f"chance {tasks[name]['chance']:.3f}  dropped {dict(b['drops'])}")
    manifest = {"builder": "scripts/swe_bench_build.py", "version": VERSION, "seed": SEED, "cap": CAP,
                "raw_root": display_path(raw), "groups": {g: [t for t in ts if t in tasks] for g, ts in
                                                         GROUPS.items()},
                "tasks": tasks, "skipped": SKIPPED,
                "warning": "benchmark data: never commit data/swe_bench (the repo is public); swe_hp_mek, "
                           "swe_swesat10_ord and the HP part of swe_skolprov are © UHR exam content (internal use only)"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", default=str(DEFAULT_RAW), help="swe_llm data/raw/decontam directory")
    ap.add_argument("--out", default=str(ROOT / "data" / "swe_bench"))
    ap.add_argument("--only", default="", help="comma-separated task names (default: all)")
    a = ap.parse_args()
    raw = Path(a.raw).expanduser()
    if not raw.is_dir():
        sys.exit(f"raw directory {raw} not found (swe_llm decontam downloads)")
    build(raw, Path(a.out), [x for x in a.only.split(",") if x] or None)
    print(f"wrote {a.out}/MANIFEST.json")


if __name__ == "__main__":
    main()

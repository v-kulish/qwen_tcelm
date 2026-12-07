"""swe_bench (Swedish lm-eval tasks built from the swe_llm decontam downloads): the builder is deterministic, few-shot
pools are disjoint from the test items, every item is a valid multiple-choice item, the YAMLs load in lm-eval's
TaskManager with include_path, and the comparison statistics match bench_flag's conventions. CPU only; the data tests
skip without ~/swe_llm/data/raw/decontam (or $SWE_DECONTAM_RAW)."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

from tcelm.eval.swe_bench import GROUPS, TASKS

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SWE_DECONTAM_RAW") or Path.home() / "swe_llm" / "data" / "raw" / "decontam")
HAVE_RAW = (RAW / "manifest.jsonl").exists()
raw = pytest.mark.skipif(not HAVE_RAW, reason="swe_llm decontam raw downloads not on this machine")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _digests(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    if not HAVE_RAW:
        pytest.skip("swe_llm decontam raw downloads not on this machine")
    b = _script("swe_bench_build")
    a, c = tmp_path_factory.mktemp("swe_bench_a"), tmp_path_factory.mktemp("swe_bench_b")
    b.build(RAW, a, log=lambda *_: None)
    b.build(RAW, c, log=lambda *_: None)
    return a, c


@raw
def test_builder_is_deterministic(builds):
    a, c = builds
    da, dc = _digests(a), _digests(c)
    assert len(da) == 2 * len(TASKS) + 1   # test + fewshot per task, MANIFEST.json
    assert da == dc


@raw
def test_items_valid_and_fewshot_disjoint(builds):
    d = builds[0]
    man = json.loads((d / "MANIFEST.json").read_text())
    assert set(man["tasks"]) == set(TASKS)
    for t in TASKS:
        test, fs = _read(d / t / "test.jsonl"), _read(d / t / "fewshot.jsonl")
        assert 0 < len(test) <= 2000 and len(fs) >= 5, t
        for it in test + fs:
            ch = it["choices"] if "choices" in it else it["contexts"]
            assert len(ch) >= 2 and all(isinstance(c, str) and c.strip() for c in ch), (t, it["id"])
            assert len(set(ch)) == len(ch), (t, it["id"])
            assert isinstance(it["gold"], int) and 0 <= it["gold"] < len(ch), (t, it["id"])
            assert ("query" in it) != ("target" in it), (t, it["id"])
        assert len({x["id"] for x in test + fs}) == len(test) + len(fs), t
        assert not {x["key"] for x in test} & {x["key"] for x in fs}, t
        # the scored text itself never repeats between the pools (the query for most tasks; the choices where the
        # query is a fixed prefix, e.g. GerLangMod / HP-MEK; the sentence for WinoGrande)
        def text(x):
            if "contexts" in x:
                return x["contexts"][0] + x["target"]
            return x["query"] + ("|".join(x["choices"]) if len(x["query"]) < 10 else "")
        assert not {text(x) for x in test} & {text(x) for x in fs}, t
        m = man["tasks"][t]
        assert m["counts"]["test"] == len(test) and m["counts"]["fewshot"] == len(fs)
        assert m["files"]["test.jsonl"] == hashlib.sha256((d / t / "test.jsonl").read_bytes()).hexdigest()
        assert all(s["sha256"] and s["swe_llm_manifest_sha256_match"] for s in m["sources"]), t
        assert 0 < m["chance"] < 1


@raw
def test_yamls_load_in_task_manager(builds, monkeypatch):
    from lm_eval.tasks import TaskManager

    monkeypatch.setenv("TCELM_SWE_BENCH_DIR", str(builds[0]))
    monkeypatch.chdir(builds[1])   # the loader must not depend on the working directory
    tm = TaskManager(include_path=str(ROOT / "src" / "tcelm" / "eval" / "swe_bench"))
    assert set(TASKS) | set(GROUPS) <= set(tm.all_tasks)
    loaded = tm.load(list(GROUPS))
    assert set(loaded["tasks"]) == set(TASKS)
    assert {g: sorted(c) for g, c in loaded["group_map"].items()} == {g: sorted(ts) for g, ts in GROUPS.items()}
    man = json.loads((builds[0] / "MANIFEST.json").read_text())["tasks"]
    for name, task in loaded["tasks"].items():
        docs = list(task.test_docs())
        assert len(docs) == man[name]["counts"]["test"]
        assert len(list(task.fewshot_docs())) == man[name]["counts"]["fewshot"]
        doc = docs[0]
        ctx = task.fewshot_context(doc, num_fewshot=2)
        reqs = task.construct_requests(doc, ctx, metadata=(name, 0, 1))
        n_choices = len(doc["choices"] if "choices" in doc else doc["contexts"])
        assert len(reqs) == n_choices, name
        for r in reqs:
            context, cont = r.arguments
            assert cont.startswith(" ") and cont.strip(), name
            assert context.count("\n\n") >= 2, name   # two few-shot examples before the item


def test_compare_statistics(tmp_path):
    cmp = _script("swe_bench_compare")

    def res(vals: dict[str, float]) -> dict:
        return {"limit": 200, "tasks": {t: {"metric": "acc", "value": v, "stderr": 0.01,
                                            "all": {"acc,none": v, "acc_norm,none": v + 0.01}} for t, v in vals.items()}}

    ref = [{"swe_scala": 0.50 + d, "swe_swewic": 0.60 + d / 2, "swe_bench": 0.5} for d in (0.0, 0.02, -0.02, 0.01, -0.01)]
    paths = []
    for i, r in enumerate(ref):
        p = tmp_path / f"ref{i}.json"
        p.write_text(json.dumps(res(r)))
        paths.append(str(p))
    arm = tmp_path / "arm.json"
    arm.write_text(json.dumps(res({"swe_scala": 0.45, "swe_swewic": 0.60, "swe_bench": 0.4})))
    r = cmp.compare([str(arm)], paths)
    assert r["n_comparisons"] == 2 and "swe_bench" not in r["tasks"]
    s = r["tasks"]["swe_scala"]
    sd = math.sqrt(sum(d * d for d in (0.0, 0.02, -0.02, 0.01, -0.01)) / 4)
    assert math.isclose(s["ref_mean"], 0.50) and math.isclose(s["ref_sd"], sd)
    assert math.isclose(s["z"], -0.05 / sd)
    assert math.isclose(s["t"], s["z"] / math.sqrt(1.2))   # bench_flag: t = z / sqrt(1 + 1/n), 4 df
    from scipy.stats import t as student_t

    assert math.isclose(s["p_two_sided"], 2 * student_t.sf(abs(s["t"]), 4))
    assert math.isclose(s["p_holm"], min(1.0, 2 * s["p_two_sided"]))   # the smaller of 2 p values: x K
    assert s["flag_z_below_-2"] and r["regressions_z_below_-2"] == ["swe_scala"]
    assert math.isclose(r["tasks"]["swe_swewic"]["diff"], 0.0, abs_tol=1e-12)
    md = cmp.markdown(r)
    assert "K = 2" in md and "swe_scala" in md

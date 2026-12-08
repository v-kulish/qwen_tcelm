"""Minimal-pair scoring (swe prereg amendment 2 §4): correctness by summed log-probability, ties, per-byte secondary,
swe_blimp categories and the excluded phenomena; DaLAJ correction spacing."""
from tcelm.eval import minimal_pairs as M


def test_score_and_summarize():
    items = [{"id": "a", "group": "ART. NOUN AGR. SG.", "good": "en katt", "bad": "ett katt"},
             {"id": "b", "group": "V3", "good": "nu går han", "bad": "nu han går"},
             {"id": "c", "group": "RESUMPTION 2", "good": "x yy", "bad": "xx y"},
             {"id": "d", "group": "DOUBLE DEF.", "good": "den stora katten", "bad": "stora katten"}]
    lp = {"en katt": -5.0, "ett katt": -7.0, "nu går han": -9.0, "nu han går": -8.0, "x yy": -4.0, "xx y": -4.0,
          "den stora katten": -12.0, "stora katten": -10.0}
    rows = M.score_items(items, lambda ss: [(lp[s], len(s.split())) for s in ss])
    c = {r["id"]: r["correct"] for r in rows}
    assert c == {"a": 1.0, "b": 0.0, "c": 0.5, "d": 0.0}
    # per byte: "den stora katten" -12/16 = -0.75 > "stora katten" -10/12 = -0.833
    assert {r["id"]: r["correct_per_byte"] for r in rows}["d"] == 1.0
    s = M.summarize(rows, "swe_blimp")
    assert s["all"]["n"] == 4 and abs(s["all"]["acc"] - 1.5 / 4) < 1e-12
    assert s["overall"]["n"] == 3 and abs(s["overall"]["acc"] - 1 / 3) < 1e-12  # RESUMPTION 2 left out
    assert s["categories"]["agreement_definiteness"]["n"] == 2 and s["categories"]["order_dependencies"]["n"] == 1
    assert s["excluded"]["RESUMPTION 2"]["acc"] == 0.5 and s["excluded"]["EMBEDDED V3 OBJ."] is None


def test_blimp_categories():
    assert M.blimp_category("ADJ. NOUN AGR. NUM. PL.") == "agreement_definiteness"
    assert M.blimp_category("DOUBLE DEF.") == "agreement_definiteness"
    assert M.blimp_category("EMBEDDED V2 AdvP.") == "order_dependencies"
    assert M.blimp_category("PARTICLE OBJ. ORDER") == "order_dependencies"


def test_dalaj_correction_spacing():
    f = M._apply_correction
    assert f("Är de verkligen viktigaste", 16, 16, "det") == "Är de verkligen det viktigaste"
    assert f("deras byrå där giftermålet", 11, 11, ",") == "deras byrå, där giftermålet"
    assert f("Även Europeiska Kommissionen har", 16, 28, "kommissionen") == "Även Europeiska kommissionen har"


def test_ended_texts_pair_rule():
    """Stage 2's gated ending (prereg amendment 3): "." on both only where neither sentence has final punctuation."""
    assert M.ended_texts("en katt", "ett katt", "pair") == ("en katt.", "ett katt.")
    assert M.ended_texts("Han kom.", "Han kom", "pair") == ("Han kom.", "Han kom")  # DaLAJ: the correction is the "."
    assert M.ended_texts("Kom hit!", "Kom hit?", "pair") == ("Kom hit!", "Kom hit?")
    assert M.ended_texts("a", "b", "none") == ("a", "b") and M.ended_texts("a", "b", "eos") == ("a", "b")
    assert M.ended_texts("a", "b.", "period") == ("a.", "b..")


def _toy_encode(s):
    return [ord(c) % 50 + 1 for c in s]


def test_build_ids_prefix_and_default():
    ids, c = M.build_ids("ab", _toy_encode, 0)
    assert ids == [0] + _toy_encode("ab") and c == 1  # the registered scoring: lone EOS, nothing appended
    ids, c = M.build_ids("ab", _toy_encode, 0, add_eos=True)
    assert ids[-1] == 0 and c == 1
    ids, c = M.build_ids("ab.", _toy_encode, 0, prefix="Här.", add_eos=True)
    assert c == len(_toy_encode("Här.")) and ids == _toy_encode("Här. ab.") + [0]
    import pytest
    with pytest.raises(ValueError):  # a context that does not tokenize as a prefix is refused
        M.build_ids("x", lambda s: [len(s)], 0, prefix="ab")


def test_sum_scored_identical_and_context_excluded():
    import torch

    g = torch.Generator().manual_seed(0)
    emb = torch.randn(60, 60, generator=g)

    def logits_fn(x):  # a causal toy model: each position's logits depend on the tokens so far
        h = emb[x].cumsum(1)
        return h @ emb.T

    a, c = M.build_ids("en katt.", _toy_encode, 0, prefix="Här.", add_eos=True)
    b, _ = M.build_ids("en katt.", _toy_encode, 0, prefix="Här.", add_eos=True)
    d, _ = M.build_ids("ett katt.", _toy_encode, 0, prefix="Här.", add_eos=True)
    out = M.sum_scored(logits_fn, [a, b, d], [c, c, c], device="cpu")
    assert out[0] == out[1]  # identical sentences score identically
    assert out[0][1] == len(a) - c  # the context tokens are not counted
    lp = torch.log_softmax(logits_fn(torch.tensor([a]))[:, :-1].float(), -1)[0]
    ref = sum(float(lp[p - 1, a[p]]) for p in range(c, len(a)))
    assert abs(out[0][0] - ref) < 1e-6
    rows = M.score_items([{"id": "s", "group": "V3", "good": "en katt", "bad": "en katt"}],
                         lambda ss: [(-1.0, 1) for _ in ss], "pair")
    assert rows[0]["correct"] == 0.5

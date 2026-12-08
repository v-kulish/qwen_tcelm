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

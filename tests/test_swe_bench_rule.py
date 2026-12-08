"""swe prereg amendments 2-3: the pooled-noise benchmark rule, single pool and two pools (label-word tasks apart)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import swe_bench_rule as R  # noqa: E402


def _ref(seed_shift: dict, n=1000, p=0.5):
    return {t: (p + seed_shift.get(t, 0.0), n) for t in R.TASKS}


def test_two_pools_separate_phi_and_k0_uses_other_pool_only():
    # label tasks swing between seeds (excess variance), the other tasks do not
    ref = [_ref({t: (0.06 if i % 2 else -0.06) for t in R.LABEL_TASKS}) for i in range(3)]
    for r in ref[1:]:  # small non-label spread
        r.update({t: (0.5 + 0.004, 1000) for t in R.TASKS if t not in R.LABEL_TASKS})
    arm = {t: (0.5, 1000) for t in R.TASKS}
    single, two = R.rule(ref, arm, 5, "single"), R.rule(ref, arm, 5, "two")
    assert isinstance(single["phi"], float) and set(two["phi"]) == {"all", "label"}
    assert two["phi"]["label"] > single["phi"] > two["phi"]["all"] >= 1.0
    lab = next(iter(R.LABEL_TASKS)); oth = next(t for t in R.TASKS if t not in R.LABEL_TASKS)
    assert two["cells"][lab]["se"] > single["cells"][lab]["se"]  # label cells: less strict
    assert two["cells"][oth]["se"] < single["cells"][oth]["se"]  # other cells: less lenient
    k0 = R.rule(ref, arm, 0, "two")
    assert set(k0["phi"]) == {"all"} and not any(t in k0["cells"] for t in R.LABEL_TASKS)
    assert R.rule(ref, arm, 0, "single")["phi"] == k0["phi"]["all"]  # at k = 0 the two rules coincide


def test_simulation_runs_for_both_rules():
    rng = np.random.default_rng(0)
    ref = {k: [{t: (float(np.clip(0.5 + rng.normal(0, 0.01), 0, 1)), 500) for t in R.TASKS} for _ in range(3)]
           for k in (0, 5)}
    for pools in ("single", "two"):
        s = R.simulate(ref, sims=2000, pools=pools)
        assert s["cells"] == 34 and 0.0 <= s["p_any_flag_all_cells"] <= 1.0 and s["pools"] == pools

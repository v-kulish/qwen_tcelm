"""Round-2 dose controller (D-054; docs/prereg/E2_round2.md amendments of 2026-12-04): unit test on synthetic dose
sequences, as specified: a step change, a ramp, 20% noise. Criteria: lambda settles within 10 monitor steps with less
than 25% overshoot.

Operational definitions (the decisions leave them open):
- the plant is D_hat = lambda * r_t (r_t the gradient ratio per unit lambda), times (1 + 0.2 eps) for the noise case;
- lambda* = D* / r_t; "settled" = |lambda / lambda* - 1| <= 10% at every later step;
- overshoot = the largest excursion of lambda / lambda* past 1, on the side opposite to the initial error.
Cases use lambda_ref = 0.0952 and gradient ratios in the range seen in round 1 (backbone dose at lambda_ref 0.07-0.14).
"""
import numpy as np
import pytest

from tcelm.e2.dose_controller import DoseController

LREF, DSTAR = 0.0952, 0.07


def run(r, lam0=None, noise=0.0, seed=0, smooth_ratio=True):
    rng = np.random.default_rng(seed)
    c = DoseController(LREF, target=DSTAR, smooth_ratio=smooth_ratio)
    if lam0 is not None:
        c.lam = lam0
    used = []
    for t in range(len(r)):
        used.append(c.lam)
        c.update(c.lam * r[t] * (1 + noise * rng.standard_normal()))
    return np.array(used)


def metrics(lam, r, t0):
    q = (lam / (DSTAR / np.asarray(r)))[t0:]
    e0 = q[0] - 1
    over = max(0.0, -(q - 1).min()) if e0 > 0 else max(0.0, (q - 1).max())
    inside = np.abs(q - 1) <= 0.10
    settle = next((i for i in range(len(inside)) if inside[i:].all()), len(inside))
    return over, settle


CASES = {
    "startup_r1.0": (np.full(60, 1.0), None, 0),       # lambda* = 0.74 lambda_ref, start at lambda_ref / 4
    "startup_r1.47": (np.full(60, 1.47), None, 0),     # lambda* = 0.5 lambda_ref (run 3's backbone dose 0.14)
    "step_x2": (np.r_[np.full(20, 1.47), np.full(60, 2.94)], DSTAR / 1.47, 20),
    "step_x0.5": (np.r_[np.full(20, 1.47), np.full(60, 0.735)], DSTAR / 1.47, 20),
}


@pytest.mark.parametrize("smooth_ratio", [False, True], ids=["original-rule", "adopted-ratio-smoothing"])
@pytest.mark.parametrize("case", list(CASES))
def test_step_and_startup(case, smooth_ratio, request):
    r, lam0, t0 = CASES[case]
    over, settle = metrics(run(r, lam0, smooth_ratio=smooth_ratio), r, t0)
    if not smooth_ratio and case in ("startup_r1.0", "startup_r1.47", "step_x2"):
        # the original rule (smoothing D_hat) misses the criteria here (overshoot 27-30% from start-up at lambda* =
        # 0.5-0.74 lambda_ref; settles in 11 steps after a doubling); replaced by ratio smoothing (master plan v2 §2.3)
        request.node.add_marker(pytest.mark.xfail(reason=f"original rule: overshoot {over:.2f}, settle {settle}",
                                                  strict=True))
    assert over < 0.25 and settle <= 10, (over, settle)


@pytest.mark.parametrize("smooth_ratio", [False, True], ids=["original-rule", "adopted-ratio-smoothing"])
def test_ramp_tracks(smooth_ratio):
    r = np.linspace(0.69, 1.47, 100)  # the gradient ratio doubles over 100 monitor steps (like run 3's drift)
    lam = run(r, DSTAR / 0.69, smooth_ratio=smooth_ratio)
    assert np.abs(lam[10:] * r[10:] / DSTAR - 1).max() < 0.10


@pytest.mark.parametrize("smooth_ratio", [False, True], ids=["original-rule", "adopted-ratio-smoothing"])
def test_noise_20pct(smooth_ratio):
    for seed in range(5):
        lam = run(np.full(100, 1.47), noise=0.2, seed=seed, smooth_ratio=smooth_ratio)
        d = lam[10:] * 1.47 / DSTAR
        assert abs(d.mean() - 1) < 0.05 and d.std() < 0.15 and d.min() > 0.7 and d.max() < 1.4


@pytest.mark.parametrize("smooth_ratio", [False, True], ids=["original-rule", "adopted-ratio-smoothing"])
def test_bounds_and_start(smooth_ratio):
    c = DoseController(LREF, target=DSTAR, smooth_ratio=smooth_ratio)
    assert c.lam == LREF / 4 and DoseController(LREF).smooth_ratio  # the adopted rule is the default
    for _ in range(50):
        c.update(1e-6)  # dose far below target: lambda rises to the upper bound and stays
    assert c.lam == LREF
    for _ in range(80):
        c.update(10.0)  # far above: down to the lower bound
    assert c.lam == LREF / 32

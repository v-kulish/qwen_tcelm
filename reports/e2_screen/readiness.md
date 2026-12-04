# E2 screen: launch readiness (2026-12-04 11:10)

Everything the pre-registration requires before run 3 is in place. **The screen is not launched; it waits for the
owner's go** (`configs/queues/e2_screen.queue`).

| Item | State | Where |
|---|---|---|
| Baseline noise floor | final, n = 5 at d2.5B: SD 0.00055 (`val_fwe_clean`), 0.00065 (`val_web_raw`) | `reports/E0_baseline.md`, tag `e0-final` |
| Thresholds (n = 5 rule, T = 2 × SD) | **T = 0.00110** (`val_fwe_clean`), **0.00130** (`val_web_raw`); no-regression 0.00115 (`val_fwe`), 0.00189 (`val_cosmo`). The gate script on the VM reads the same five seeds | `docs/prereg/E2_screen.md`, note of 2026-12-04 04:45 |
| G1 | **PASS, final**: 10 seed pairs at 2.5B, 3 at 5B; 31 of 66 rows; layer 24 cross-seed CKA 0.79 / 0.83 | `reports/E1_geometry.md`, tag `e1-final` |
| Design | adopted redesign (D-046): RMSNorm + running-mean centering, fixed orthonormal P (seed 20261203), horizons {1, 2, 4, 8, 16} with weights {1, 1, 1, 1, 0.5}, sum convention, no VICReg | `docs/prereg/E2_screen.md` |
| λ_ref | **0.0952** (owner): dose λ · r = 0.07 at `s0_2.0B_s`; mean-convention equivalent r = 0.16 | owner note in the amendment |
| MTP control weight | **0.0682**, re-matched on the layer-dose (N2). The confirmation (12 micro-batches) gives 0.0695, +2% < 10%, so it is kept | amendment note of 2026-12-04 03:50 |
| N1 dose logging, N3 paired analysis | in the code and the amendment; dose logged every monitoring interval | amendment, `tests/test_e2.py` |
| Pilot | **PASS** on its 300 steps: 100.2k tokens/s (−3.5% vs baseline), peak 59 GB, monitor 0.15%, no alarms. ≈ 2.2 GPU-h used, after an unintended re-run (D-052) | `reports/e2_screen/pilot.md` |
| Queue mechanics | absolute `train.stop_at_step=1907` + `STOPPED_AT_*` markers, d2.5B branches to DONE, evaluation, prune; gates for runs 4 and 7 | `configs/queues/e2_screen.queue`, `scripts/e2_gate.py` |
| Watchdog | `cloud/nebius/state/watchdog_e2.sh` (final fetch before every stop); it must run in tmux whenever the VM is up | D-052 |

**Schedule once launched:**
- Run order: 3, 1, 5, 2, then gate → 4, then 6, then gate → 7.
- Each run is ≈ 8 GPU-h: trunk to step 1,907, the 477-step decay, evaluation.
- The unconditional path is ≈ 40.5 GPU-h; each conditional run adds ≈ 7.6. Cap 55 GPU-h, of which ≈ 2.2 are used
  by the pilot.
- Wall-clock ≈ 2 days for the unconditional path, plus preemption restarts.

# Note: H3 ready and queued; H5 dropped (2026-12-04, 20:10)

**H3** (E2 round 2, R2-A with the realized-dose controller) is queued on the H100 right after run 4 (H2). It starts
≈ 03:00 Sat.
- **Preparation:**
  - P1, targets: a parallel document-reset scan, tested against naive loops.
  - P2, controller: ratio smoothing, state saved in checkpoints.
  - P3, k_cal = 1.57.
  - P4, prereg amendments: one run, the controller from the end of the 500-step warmup, monitor every 100 steps.
- **P5 smoke** (100 steps at a reduced batch on the Spark): **pass.**
  - Losses finite (11.00 → 6.67); R2-A masks cover 97–99% of positions.
  - The controller made 9 updates with λ in bounds.
  - Early in training the realized dose was far below D* (0.0002–0.022 vs 0.110, global batch, backbone,
    λ included), so λ rose at the maximum rate from λ_ref/4 to the upper bound λ_ref.
- **Expectation:** in the full run, λ climbs early and then falls as the global-batch ratio grows (run 3: 0.066 at
  step 500 → 0.14 at 1,500 at λ_ref).
- **Gates:** run 4's and H3's single-seed verdicts are recorded by the queue (`e2_gate.py verdict`). A candidate's
  replication (H7) is queued by the agent, and the owner is notified at launch.
- **Run 4:** resumed exactly after the queue switch (resume check passed). On the H100 it now has the D-055 per-group
  gradient logging from step 334.

**H5 (A-3):** dropped by the owner, as the S-b rule says (D-059). Its ≈ 7.8 GPU-h are not spent.

**A-track order now:** H4 (A-1; code ready, GPU test and smoke queued on the Spark), then H6 (A-2).

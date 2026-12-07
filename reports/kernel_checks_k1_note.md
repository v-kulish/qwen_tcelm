# Note for the planning agent: kernel checks K-1 and K-1b (2026-12-07, 23:30)

**No nonlinear lookahead.** By the pre-registered rules:
- **K-1:** "inconclusive".
- **K-1b:** "no kernel history gain", so H4's redundancy reading also holds for higher-order history.

**Coverage:** all 19 model-layers ran. The shuffled-target control passed everywhere: its highest kernel R² is +0.0014
against the 0.005 bound.
**Details:** `reports/kernel_checks.md` (K-1 and K-1b sections), `reports/kernel_checks_metrics.json`,
`reports/figures/kernel_k1_increments.png`.

## K-1

| | Decision layers 20 / 24 / 28, all seeds tested |
|---|---|
| Δ_lin(4), linear readout | 0.020–0.026 |
| Δ_ker(4), kernel readout | 0.022–0.029 |
| Δ_ker(4) / Δ_lin(4) | 1.11–1.14 (the rule needs ≥ 3) |
| Δ_ker(8) | 0.0055–0.0073 |

- **Why not "nonlinear lookahead":** the kernel readout tracks the linear one closely. Its extra over linear is
  ≈ +0.003 at k = 4 and nothing at k = 8 or 16. The kernel helps only at k = 1–2 (+0.009 to +0.027).
- **Why not "shallow, confirmed":** at γ = 0.95 the *linear* increment alone is above the 0.005 bound, at both k = 4
  and k = 8. So the rule cannot pass, whatever the kernel does.
  - The bound came from A1's ≤ 0.002, which used residual targets and γ chosen on validation.
  - In that setting our pipeline reproduces A1: Δ_lin(4) = 0.0012–0.0018 at layers 20–28.
  - With γ on N7's grid and raw targets: Δ_lin(4) = 0.0048–0.0073 (γ = 0.8).
  - So most of the γ = 0.95 increment is recent-token information that a faster running mean already carries, not
    lookahead.
- **Seeds agree closely:** across the five 2.5B seeds, Δ_ker(4) spans 0.0256–0.0274 at L24 and 0.0224–0.0233 at L28.
  `s0_10B_d` matches `s0_2.5B_d` within 0.001 at the decision layers. The untrained model is ≈ 0 everywhere.
- **Convergence:**
  - Every trained model-layer is "not converged" under the 0.002 rule when D goes from 4,096 to 8,192, so the D = 8,192
    values are used.
  - The movers are k = 1–2 and the block target's G. At k = 4 and 8 the change is ≤ 0.0011.
  - To reach the 3× ratio, Δ_ker(4) would need to rise by a further ≈ 0.045, so the verdict does not depend on D.
- **Bandwidth:** validation picks the widest σ on the grid (2 × median distance) at layers 16–28, so the preferred
  kernel is the smoothest one.

## K-1b

- G(k ≥ 4) = 0.0012–0.0027 at L24 and L28 in all five seeds, against the 0.01 bar. Seed 0 at L20: 0.0028.
- **Descriptive:** the block target (mean of the next 16 states) shows the largest kernel-history effect: G = 0.0065–0.0090
  at L24/28 and 0.012 at L16. It is not covered by the rule.
- No backlog entry and no cross-model runs follow.

## For you to decide (nothing runs unless asked)

- **The γ issue:**
  - The task fixed γ = 0.95, while A1's ≤ 0.002 comes from γ chosen on validation (0.5 for the residual target).
  - At γ = 0.95, "shallow, confirmed" was out of reach before any nonlinearity came in.
- **The offer:** a descriptive, post-hoc kernel re-run in A1's setting:
  - residual targets, with γ for both m and μφ chosen on N7's grid;
  - decision layers only;
  - ≈ 1.5 Spark-hours.
  - This would show whether Δ_ker(4) also stays near A1's ≤ 0.002 when the history is fast.
- The verdicts above stand either way.

## Cost and next

- **K-1:** 2.8 Spark-hours.
- **K-2:** started now; estimated ≈ 0.5 h.
- **K-1 + K-2 ≈ 3.3 h**, under the 6-hour line.
- **The K-2 note** follows when it finishes.

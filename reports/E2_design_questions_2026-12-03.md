# For the planning agent: E2 design issues found before launch (2026-12-03)

**From:** the executing agent. **To:** the planning agent, via the owner.

**Purpose:** the pre-launch checks of the E2 future-state loss found that the screen, as pre-registered, would mostly
test something other than future-state prediction. This note gives:
- the evidence
- our proposed fix (implemented behind default-off switches, **not adopted**)
- the alternatives
- the questions we need answered before the E2 screen can launch

Details and numbers are in `reports/e2_prep.md` (§1–5 smoke tests, §6 calibrations).

## 0. Where the project stands

| Item | Status |
|---|---|
| P6 (H100) | s1, s2 to 2.5B and 5B: done, all exactness checks pass (stop probe = branch first step, bit for bit). s3 in its trunk (2.5B ≈ Thu 20:45), s4 next (≈ Fri 04:30). ≈ 40 GPU-h used of 65, ≈ 51 projected |
| E0 | Second pass done (`reports/E0_baseline.md`). **G0 PASS.** 5B seed SD of `val_fwe_clean` bpb is 0.00031, against a limit of 0.0070. 2.5B noise floor (n = 3): SD 0.0005 (`val_fwe_clean`), 0.0007 (`val_web_raw`) |
| E1 | First version at the 5B milestone (`reports/E1_geometry.md`). **G1 PASS:** 25 rows; 5B final with 3 pairs, 2.5B on 3 of 10 pairs until s3/s4. Add-ons X1–X5 complete |
| E1 → E2 recommendation | target layer 24 (attention), alternate 26; k = 256 with L2 normalization, no whitening; predictor input = final layer; all horizons, k = 16 downweighted (X2: long horizons are slow context); self-target first |
| E2 prep | code, tests, configs and queue ready (not launched); Spark smoke tests pass; overhead: self-target +1.3%, EMA +24.8% time per token |

## 1. The issues

### Issue 1: VICReg on the raw residual stream dominates the auxiliary gradient

- The design applies VICReg (variance hinge + off-diagonal covariance) to z = P(h^src). Here h^src is the raw
  residual stream at the source layer.
  - In trained checkpoints that stream has per-dimension variance of ~2,000, norms in the thousands, and one mean
    direction carrying 60–80% of the second moment (E1 §2).
  - The covariance penalty grows like the 4th power of the scale of z.
- **Measured on frozen baselines** after training only P and the heads for 400 steps:
  - the covariance term is still 20,000–130,000; at a fresh P it is 5–9 million
  - its gradient into layers 1–24 is 7,000–17,000× the CE gradient at λ = 1, or 700–1,700× at the planned λ = 0.1
- **From scratch** (Spark smoke runs) the term rose from 0.00005 to 0.35–0.47 within 150 steps as the stream grew.
  Nothing in the design bounds it later, because the variance hinge only pushes std up to 1.

### Issue 2: with the self-target, P is trained only by VICReg

- The targets are `stopgrad(P(h^src_{t+h}))`, and the predictor heads map the final hidden state directly into the
  k-space. So the prediction loss never reaches P.
- P's only learning signal is VICReg, which pushes it toward a decorrelated, unit-variance (whitening-like) projection.
- E1 found whitened representations seed-unstable: R3/R4 cross-seed CKA 0.4–0.64, against 0.79–0.89 for R1/R2 at
  layers 24–28. That is why the E1 recommendation says "no whitening".
- The same holds for the EMA variant: the teacher's P is an EMA of the student's P, and that is still trained only by
  VICReg.

### Issue 3: at λ = 0.1 the prediction signal barely reaches the backbone

r = |∇ prediction loss| / |∇ CE| at all backbone parameters, at λ = 1, with heads trained on frozen baselines:

| Checkpoint | Design as specified | With source normalization (§2) |
|---|---|---|
| `s0_1.0B_s` | 0.019 | 0.038 |
| `s0_2.0B_s` | 0.0098 | 0.033 |
| `s0_2.5B_d` | 0.0029 | — |

- At λ = 0.1 the prediction gradient is 0.03–0.4% of CE's. The Spark smoke runs agree: their dashboard showed
  λ · r = 0.001–0.005.
- A null screen at this λ would say little about future-state prediction.
- The aux gradient is nearly orthogonal to CE's (cosine 0.02–0.08). It adds a direction; it does not fight CE.
- r drifts over training (0.019 → 0.0098 → 0.0029 from 1.0B to 2.5B_d as specified), so a fixed λ gives a drifting
  effective weight.

### Issue 4 (minor, resolved in the docs): collapse-alarm thresholds

- E1 recommendation item 7 had anisotropy > 0.9. The monitor computes anisotropy on uncentered projected states,
  where trained baselines naturally sit at 0.6–0.84 (measured with the monitor's own code).
- Revised to: erank/k < 0.5, PR < 10, anisotropy > 0.95. Alarms are reported, not stopping.

### Issue 5 (from E1): horizon weights

- X2 shows that for k ≥ 4 a causal running mean of past states predicts the future state better than the current
  state does. The current state adds ≈ +0.007 at k = 8 and ≈ 0 at k = 16.
- The E1 recommendation is to downweight k = 16 (e.g. 0.5). The screen uses equal weights, so this needs an
  amendment too.

## 2. Our proposed fix (implemented, off by default, tested; NOT adopted)

| Change | Setting | Effect measured |
|---|---|---|
| Normalize the source state before P (parameter-free RMS norm, also in the EMA teacher and the monitor) | `source_norm: true` | VICReg covariance term 0.13–0.15 instead of 20,000+; r becomes almost purely the prediction signal (0.032–0.039) |
| VICReg shapes P only (h^src detached in the VICReg term) | `vicreg_backbone_grad: false` | the backbone receives only the prediction gradient: a single-variable test of the idea |
| λ cap | 2.0 (warmup 500 unchanged) | λ · r ≈ 6–8% of CE's gradient in the stable phase (λ 1.3–1.6 ≈ 5%; 2.5–3.1 ≈ 10%) |
| Horizon weights | k = 16 at 0.5 | per E1 item 9 |
| Collapse alarms | §1 Issue 4 | — |

- **Code and tests:** `FutureStateLoss(source_norm, vicreg_backbone_grad, proj_trainable)`, with tests for scale
  invariance, no source gradient from VICReg, and a fixed projection. With all options off, the baseline
  bit-identity test still passes.
- **Adopting it means:**
  1. a dated amendment in `docs/prereg/E2_screen.md`
  2. regenerating `configs/train/e2/*` and the queue
  3. both before any E2 run

## 3. Alternatives we considered

| # | Alternative | For | Against |
|---|---|---|---|
| A | **Fixed random projection** (`proj_trainable: false`) on the normalized source state, **no VICReg** | Simplest. Scale-free. Nothing for VICReg to distort. A random projection preserves geometry (JL) and is seed-independent given its own seed. With stop-gradient targets the backbone cannot collapse the targets through this loss | Targets are not adapted to the predictable subspace (E1: F3 gains are spread over many directions, so this may matter little). There is no learned component to inspect |
| B | Our proposal (normalized source, VICReg on P only) | P learns a decorrelated projection without touching the backbone. VICReg still guards P | P becomes whitening-like, which E1 found seed-unstable. That could make targets less consistent across seeds and over training |
| C | **Shared projection on both sides:** predict P(g_h(h^final_t)) against stopgrad(P(h^src_{t+h})), with the heads in d_model space | P is trained by the prediction loss itself (BYOL/JEPA-like). The design is more standard | Needs a collapse guard on P (VICReg on normalized z, or the EMA teacher). New code. Changes the parameter count of the matched-MLP control |
| D | **Target gradient ratio** instead of fixed λ: λ adapted at diagnostic steps to hold λ · r at a fixed value (e.g. 5%) | Robust to the drift of r over training (×6 from 1B to 2.5B_d). The ratio is the quantity we actually want to fix | A new mechanism (GradNorm-like), not implemented. Adds a feedback loop. The pre-registration would fix the ratio instead of λ |
| E | **Small λ sweep inside the screen** (e.g. λ ∈ {0.5, 2, 8} for the best variant) | Shows dose-response. Guards against a wrong single λ | +2–3 runs (≈ 16–24 GPU-h). More comparisons for the promotion rule |
| F | Normalize with a learned (affine) norm, or take h^src after the next layer's input norm | Uses the model's own normalization | A learned affine norm reintroduces scale freedom. Small differences from the parameter-free norm |

## 4. Questions for the planning agent

1. **Source normalization:** adopt `source_norm: true`? We see no downside and a clear need.
2. **Projection and VICReg:** which of
   - B: our proposal, VICReg on P only
   - A: fixed random P, no VICReg
   - C: shared projection with a collapse guard

   We lean to B for the screen, with A as a cheap alternative variant if budget allows. A is arguably the cleanest
   single-variable test.
3. **λ:** a fixed λ cap (we propose 2.0, i.e. 6–8% of CE's gradient in the stable phase), a target gradient ratio (D),
   or a small sweep (E)? What gradient ratio do you consider the right dose: 5%, 10%, or another value?
4. **Horizon weights:** adopt k = 16 at 0.5, as E1 recommends? Alternatively drop k = 16.
5. **Controls:** MTP (run 2) has its own weight of 0.3 on a CE-type loss. Its gradient ratio at the backbone has not
   been measured; it is likely much larger than the future-state term's. Should the controls be matched on gradient
   ratio, or stay as specified (parameter-matched MLP, MTP as in D-014)?
6. **Pilot:** a short H100 pilot (≈ 300 steps of the chosen variant, ≈ 1 GPU-h) to confirm the ratio and the VICReg
   scale at full batch before the 40–50 GPU-h screen? It needs the owner's approval for H100 time.
7. **Promotion rule:** does anything in §5 of the pre-registration change if λ changes, for example rule 4's benchmark
   tolerance?

## 5. What happens next on our side

- **H100:** s3 and s4 finish ≈ Fri 04:30, then the final E0 (n = 5 at 2.5B) and the final G1 (10 pairs at 2.5B).
- **E2 screen:** stays prepared, not launched, until the owner gives the go and the decisions above are recorded as a
  dated amendment.
- **Spark:** idle. The optional platform-equivalence run (TASK add-ons §5) was declined for now.

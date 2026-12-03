# Pre-registration: EJ, is the sequence dynamics conservative (gradient-like)?

- **Status:** written 2026-12-03, before the E2 screen.
- **Disclosure:** first X3 numbers for the baseline (`s0_2.5B_d`, before the CI fix) were seen while this was written.
  The whitened ρ of J = A₁ − I was 0.10–0.29 across the X3 layers. The bands below come from
  `docs/TASK_E1_addons_E2_prep.md` §3.3, fixed before any X3 number existed. Nothing in this document was chosen after
  seeing them, except:
  - the supplementary measure ρ(A₁) in §4
  - the interpretation rule that uses it, added because of the caveat in §5
- **Amendments:** add a dated section at the end of this file. Never edit the rules above it. The verdict under the
  original rules is always reported.

## 1. Question

In the whitened state coordinates of a candidate layer, is the model's linear sequence dynamics time-reversible? That
is, does it have a symmetric lag operator? Reversibility is the property an energy function E with a field −∇E would
produce.

**Interpretation anchor:** with whitened inputs, the ridge operator approximates the lag cross-covariance. For a
linear-Gaussian (Ornstein–Uhlenbeck-like) process in whitened coordinates, a symmetric lag operator means
time-reversible, gradient (potential) dynamics. So ρ measures time-irreversibility.

## 2. Decision it informs

Can E7/E8 use **one object as both field and energy**, with field = −∇E, or do they need a **separate field model**?
Possible answers: an energy plus a solenoidal or rotational part, or an explicit field network.

## 3. Objects

1. **Baseline F3 operators (from X3).**
   - Ridge operators z_{t+k} ≈ A_k z_t, k ∈ {1, 2, 4, 8, 16}:
     - whitened R4 coordinates (256 dims, centered, no L2 normalization)
     - same layer in and out
     - λ chosen by validation R² on probe-val
   - Models:
     - primary: `s0_2.5B_d`, `s0_5B_d`, `s0_10B_d`
     - robustness: `s1_2.5B_d`
     - control: `s0_init`
   - Layers: the E2 recommendation's primary and alternate target layers decide. All X3 layers are reported.
2. **The E2 learned field (from the dynamics monitor).**
   - Ridge operator from the projected state s_t = P(h^src_t) to the predicted next state ŝ_{t+1} = head₁(input_t),
     on the fixed monitor batch, in coordinates whitened by the running covariance of s.
   - Taken for each E2 run with an h = 1 head (runs 3–6):
     - primary: at the end of the d2.5B branch
     - also reported: the trajectory over training
   - The multi-horizon heads give A_k for k > 1 on the final checkpoint, by the same ridge from s_t to ŝ_{t+k}. These
     feed the Markov consistency check, computed offline on the same monitor batch.

## 4. Measures (whitened coordinates are primary; raw PCA-256 coordinates are the contrast, robustness rule 7)

- **Rotational share (primary):** ρ = ‖(J − Jᵀ)/2‖_F / ‖J‖_F, with J = A₁ − I.
  - 0 = symmetric (gradient-like), 1 = purely rotational, ≈ 0.707 for a random Gaussian matrix.
- **Persistent-mode fraction:** share of eigenvalues of A₁ with |λ| > 0.9.
- **Rotational-mode fraction:** share of eigenvalues of A₁ with |Im λ| > 0.05.
- **Markov consistency:** ‖A_k − A₁^k‖_F / ‖A_k‖_F for k = 2, 4, 8, 16.
- **Supplementary:** ρ(A₁) = ‖(A₁ − A₁ᵀ)/2‖_F / ‖A₁‖_F, and the dilution factor ‖A₁‖_F / ‖J‖_F.
- **Confidence intervals:** 95% CIs by half-sampling over documents (D-040).
  - The TASK names the bootstrap. Resampling with replacement duplicates documents, which biases ρ. The duplicated
    pairs inflate the symmetric part, and the bootstrap CI excluded its own point estimate.
- **Controls:**
  - (a) shuffled pairs: z_t paired with z_{t+1} of another document. This is the null for the band call.
  - (b) random Gaussian matrices (ρ ≈ 0.707)
  - (c) raw coordinates
  - (d) `s0_init`

## 5. Bands and verdict rules

**Bands** (TASK §3.3):

| Band | ρ |
|---|---|
| gradient-like | ρ ≤ 0.35 |
| mixed | 0.35 < ρ < 0.6 |
| rotational | ρ ≥ 0.6 |

A band call needs the 95% CI of ρ to exclude the shuffled control's ρ. Otherwise the call is "not distinguishable
from the null".

**Caveat, stated in advance:** for weakly predictable dynamics A₁ is small, J ≈ −I, and ρ is pulled toward 0
regardless of how A₁ itself is structured. The shuffled control sits near 0.03 for exactly this reason. So a low ρ
can mean "the predictable part is symmetric" or "there is little predictable part".

**Interpretation rule (supplementary, fixed now):** the primary call is on ρ(J). Alongside it, report ρ(A₁) and the
dilution factor.
- If ρ(J) ≤ 0.35 but ρ(A₁) ≥ 0.6, the reading is "gradient-like in velocity, rotational in the predictable part"
  (mixed). It does not support a single-energy design.

**Verdict per object and layer:**
- **Conservative** if gradient-like by the primary rule and not overturned by the interpretation rule.
- **Non-conservative** if rotational.
- **Mixed** otherwise.

**Decision:**
- Both objects conservative at the chosen E2 layer (baseline F3 operators at 2.5B and 10B, and the E2 learned field of
  the promoted or best E2 variant) → E7/E8 may use a single energy whose negative gradient is the field.
- Either object non-conservative → a separate field model is needed.
- Mixed → both designs go into E8's design, with the measured symmetric/rotational split.
- No E2 variant has an h = 1 head, or the screen is not run → the decision rests on the baseline object alone, and
  the report says so.

## 6. Limits (stated in advance)

- This is a linear analysis. It measures the reversibility of the linear (lag-covariance) part only. Nonlinear curl
  in the field is not tested. E8's cycle-map Jacobian is the later check.
- The learned field maps the final hidden state to ŝ_{t+1}, not s_t. Its ridge operator from s_t is a linear summary
  of that map.
- Whitening uses the probe-set covariance (baseline) or the running monitor covariance (E2). The two whitening bases
  differ, so ρ is compared between objects as a band, not as a precise number.

## 7. Inputs and timing

- X3 for the baseline models (the Spark queue S1/S4 and the X3 redo).
- The E2 screen's monitor logs and final checkpoints.
- The EJ report follows the E2 screen.

## 8. Amendments

(none yet)

## Amendment 2026-12-04 (before the E2 screen): mandatory accompanying measures (TASK_roadmap_2026-12-04 N5)
The pre-registered verdict on ρ(A₁ − I) stays. Every EJ verdict also reports:
- **ρ(A₁);**
- **the eigenvalue split** into real slow eigenvalues (|Im λ| ≤ 0.05) and complex fast ones, with their counts and
  magnitude ranges;
- **the oracle-context decomposition** (N7): X3 on the residual e_t = z_t − μ_doc;
- **the identity-term caveat:** weak predictability makes J ≈ −I, which is symmetric, so that contraction alone
  lowers ρ(J).

For the E2 half of EJ, the same measures are applied to the learned field.

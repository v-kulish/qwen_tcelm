# Pre-registration: A-track, architectural slow-context and early-layer changes (H4, H5, H6)

**Status:** written 2026-12-04 (evening), before any A-track run, implementation or result. Sources:
- `docs/TASK_roadmap_2026-12-04.md` §4.1;
- `TASK_master_plan_2026-12-04_v2.md` §1, §4, §8 (approved: H4–H6, ≈ 24 GPU-h).

**Amendments:** add a dated section at the end; never edit the rules above it.

## 1. Motivation (from E1 and the A1 analyses)

- **Context dominates late states.** Late-layer states spend most of their variance on document context: X2's running
  mean predicts k ≥ 4 futures better than the state does.
- **DeltaNet layers forget fast.** Most heads have half-lives of 3–20 tokens, layers 1–3 one token, and the long
  writes of layers 5, 15 and 17 are cut short by overwriting, not decay (X4).
- **So:**
  - a cheap explicit slow-context channel (A-1) may free residual capacity;
  - memoryless early layers (A-3) may be replaceable by cheaper mixers;
  - protected slow heads (A-2) may keep context that overwriting now destroys.

## 2. Policy (D-057, owner decision 2026-12-04 17:33)

One run per arm: the d2.5B protocol (trunk to step 1,907, 477-step decay), seed 0 init and data order, LR and every
other setting as the baseline.

**Comparator:** the 5-seed baseline mean at d2.5B, per-document bpb on `val_fwe_clean` and `val_web_raw`; T = 0.00110
and 0.00130.

**Verdicts:**
- **candidate:** Δ ≤ −T on at least one primary metric and Δ < +T on the other;
- **negative:** Δ ≥ +T on at least one metric and not a candidate;
- **neutral:** otherwise;
- **efficiency candidate** (H5 only): neutral, and training throughput ≥ +3% at equal parameters (same H100,
  steps 100–1,900 median tokens/s vs the baseline seed 0 run on the same VM type).

**Candidates get:**
- seeds 1 and 2 (init seeds as baseline seeds 1 and 2, same data order) plus the arm's control (H7);
- promotion if the 3-seed mean beats the baseline mean by > T on the triggering metric, all three seeds are below it,
  and the arm beats its control by > T.

**Every arm reports:**
- Δ vs the baseline mean and vs seed 0 (paired documents), and its place in the 5-seed range;
- per-position bpb (bins [0, 32), [32, 128), [128, 512), [512, end));
- the arm-specific measures below;
- benchmarks as no-regression only.

## 3. H4: A-1 context register

**Read:** the layer-14 output (pre-final-norm residual stream), RMS-normalized without parameters, projected by
`W_in: 1024 → 6 × 64 = 384`.

**Memory:** 6 parameter-free causal EMAs, one per 64-dim group, with fixed half-lives {16, 32, 64, 128, 256, 512}
tokens (γ = 2^(−1/h)).
- m_t = γ m_{t−1} + (1 − γ) r_t, with m = r at each document start (the X2 convention).
- Implemented with the parallel document-reset scan of `tcelm.e2.residual_target.linear_scan`, tested against a naive
  loop.

**Write:** `W_out: 384 → 1024`, times a scalar sigmoid gate per token, g_t = σ(w_g · RMSNorm(x_t) + b_g), computed from
the current residual state x_t. The product is added once to the residual stream at the input of layer 15.
- `W_out` is zero-initialized, so the module starts as a no-op. The gate bias b_g starts at 0.
- **Parameters:** 384·1024 + 1024·384 + 1024 + 1 ≈ 0.79M. The baseline has 476.7M; this is reported, not matched.

**Control (A-1c, only if H4 is a candidate):** the identical module with all γ = 0 (no memory; the register holds the
current projected state).

**Measures:**
- bpb and per-position bpb;
- X2 at layers 20–28 (does the gap between the state and the running mean shrink?);
- X5 influence by distance;
- attention mass at distances ≥ 128 by layer;
- gate statistics (mean, by position);
- W_out norms per group (which half-lives are used).

**Pre-registered signature** (secondary, not gating):
- the gain lies mainly at positions ≥ 128 (bins [128, 512) and [512, end) carry most of the Δ);
- the X2 gap shrinks at layers 20–28.

## 4. H5: A-3 gated short-conv mixer in layers 1–3, iso-parameter

**Pre-check S-b** (Spark, before implementation), on `s0_2.5B_d` and `s0_10B_d`, first 4,000 `val_fwe_clean`
documents:
- force the DeltaNet decay to zero in layers 1–3 (the state holds only the current token's write);
- control: the same in layers 5, 15, 17;
- **pass:** layers 1–3 cost < 0.005 bpb and < 1/5 of the control's cost. If S-b fails, H5 is not run.

**Design:**
- In layers 1–3 the Gated DeltaNet mixer is replaced by: a value projection `d → 1024`, a depthwise causal conv with
  kernel 4 (document-masked), a sigmoid gate from the input (`d → 1024`), and an output projection `1024 → d`.
- Those three layers' SwiGLU width is increased so that the model's total parameter count matches the baseline
  within 0.5% (the exact width is recorded).

**Verdicts:** as §2, including the efficiency candidate.
- Throughput is measured on the same H100 VM type as baseline seed 0's trunk, steps 100–1,900, compile on.

**Measures:**
- bpb, per-position bpb, throughput and MFU;
- X4 is not applicable to the replaced layers. X4 of layers 5–28 is reported vs the baseline.

## 5. H6: A-2 protected slow DeltaNet heads

**Design:** in every Gated DeltaNet layer (21 layers), heads 6 and 7 (0-based, of 8):
- **Decay:** constant and input-independent, with half-life exactly 256 tokens: g = −ln 2 / 256 per token. The
  heads' `A_log`, `dt_bias` and the `a` projection rows are unused, so frozen.
- **Write strength:** β = 0.1 · σ(b), so β ≤ 0.1.
- **No extra heads,** and everything else unchanged (keys, values, gates, output norm).

**Check before the verdict:** X4 on the H6 model's decayed checkpoint. The constrained heads' key-side median
half-life must be ≥ 64 tokens at t0 ∈ {16, 64, 128}, i.e. overwriting must not undo the protection. If it is lower,
that is reported as "protection failed", and the bpb verdict is reported alongside but does not count as a test of the
idea.

**Measures:**
- bpb, per-position bpb;
- X4 of all heads;
- X2 at layers 20–28;
- X5 influence by distance.

## 6. Order, budget, stopping

- **Implementation order** (master plan v2 §4): H3 (E2 round 2) first, then H4, then H5 (after S-b), then H6. On the
  H100 an arm runs as soon as it is ready.
- **Budget:** H4 ≈ 8.0, H5 ≈ 7.8, H6 ≈ 7.8 GPU-h (≈ 24). Controls and replications only for candidates (H7, ≤ 31
  GPU-h, pre-approved for the first candidate in any track).
- **Every implementation gets, before launch:**
  - a unit test against a naive reference (A-1 scan, A-3 conv masking, A-2 constants);
  - a parameter count;
  - a 100-step smoke on the Spark: finite losses, throughput recorded.

## Note 2026-12-04 19:40: S-b outcome, H5 not run under §4
- **Data:** first 4,000 `val_fwe_clean` documents, per-document bpb (`analysis_cache/sb/*.json`).

  | Model | Baseline | Layers 1–3 zero decay | Control 5 / 15 / 17 | Cost 1–3 / cost control |
  |---|---|---|---|---|
  | `s0_2.5B_d` | 0.87932 | +0.00099 | +0.01335 | 0.07 (pass) |
  | `s0_10B_d` | 0.81434 | +0.00362 | +0.01363 | **0.27 (fails < 1/5)** |

- **Result:** both models are under 0.005, but `s0_10B_d` fails the 1/5 criterion, so **S-b fails** and H5 is not run,
  as §4 states.
- **Reading:** the early layers' memory use grows with training (layers 1–3 ablation cost ×3.6 from 2.5B to 10B
  tokens). At the 2.5B screening scale it is small.
- Any change to this rule is the planning agent's / owner's call.
- **Owner decision 2026-12-04 (evening): H5 stays dropped**, as the S-b rule says. Its ≈ 7.8 GPU-h are not spent.

## Amendment 2026-12-04 20:15: token-equivalent (TE) readout (owner)
- **Status:** descriptive secondary readout only. It changes no verdict under the single-seed policy (D-057) and gates
  nothing.
- **Definition:** at each evaluation point, TE = (baseline tokens needed to reach the arm's loss) / (tokens the arm
  has trained on). TE > 1 means the arm is ahead; it is also reported as % tokens saved (TE − 1) or lost.
- **Trunk points:**
  - the trunk evals every 250 steps (`val_fwe_small`, `val_web_raw_small`; bpb, which is proportional to the loss);
  - baseline curve = the mean over the seeds available at each step: 5 to step 1,750, 4 at 1,907 (seed 0's 10B run
    has no eval there), 3 to step 3,815 and seed 0 alone to step 7,630 (all at the stable LR);
  - interpolated linearly in log(tokens) between baseline eval points; trunk compared with trunk only.
- **Decayed point:** per-document bpb on `val_fwe_clean` and `val_web_raw`, against the decayed baselines at 2.5B (5
  seeds), 5B (3) and 10B (1), interpolated in log(tokens). If the arm is worse than the decayed 2.5B baseline, the
  value is extrapolated with the 2.5B → 5B slope and marked extrapolated.
- **Noise band:** at every trunk step, each baseline seed's TE against the mean of the other four (leave-one-out).
  The arm's TE is reported with this band.
- **Outputs per arm:**
  - `reports/<arm>/te_readout.json` and `te_<arm>.png` (TE vs tokens, log x, band shaded, decayed point marked);
  - one descriptive line on the curve's shape: head start / durable / late bloomer / cost;
  - a row in `reports/te_summary.md`.
- **Timing:** no A-track arm (H4, H6) has results yet.

## Amendment 2026-12-05 12:59: late-bloomer extension for H4 and H6; TE shape descriptors frozen (owner)
**Source:** the planning agent's answers of 2026-12-05 (§1, Q8), owner decisions.

**Timing:** committed while H4 was at trunk step ≈ 661. Its step-1,000 trunk eval was not yet logged, so H4 uses
both criteria (a) and (b), as does H6. No H4 metric was inspected before this commit.

### Late-bloomer extension

**Trigger:** the arm's D-057 verdict is neutral, and at least one of (a) or (b) holds.

**(a) Trunk trend.**
- Definitions:
  - d(s) = arm bpb − baseline mean on `val_fwe_small` at trunk step s;
  - improvement I = d(1,000) − d(1,907).
- Seeds: for each seed k, c_k = d_k(1,000) − d_k(1,907), with d_k against the 5-seed mean.
  - Seed 0 at step 1,907 is interpolated linearly in log tokens between its evals at steps 1,750 and 2,000 (its 10B
    run has no eval at 1,907). The value is 0.92705.
- **Trigger:** I > 2 · SD(c_k).
- Computed now from baseline data only: c_k = +0.00001, −0.00077, +0.00033, −0.00036, +0.00079; SD 0.00060, so the
  **threshold is I > 0.00121 bpb**.

**(b) Late-position gain.**
- On at least one primary set, the arm's per-position bpb (S-c bins) is below the 5-seed mean by more than 2 × the
  seeds' per-bin SD in [128, 512) or [512, end).
- On the same set, [0, 32) must show no gain of that size.
- Thresholds (2 × per-bin SD, 5 seeds at d2.5B):

  | Set | [0, 32) | [128, 512) | [512, end) |
  |---|---|---|---|
  | `val_fwe_clean` | 0.00083 | 0.00108 | 0.00115 |
  | `val_web_raw` | 0.00156 | 0.00123 | 0.00132 |

**Action:** continue the arm from its step-1,907 trunk checkpoint with the baseline's d5B protocol.
- The checkpoint is a stop-step milestone, which the prune step never deletes (verified for runs 4 and H3).
- Trunk to step 3,815, then decay from 3,815 to step 4,769 (`configs/train/branches/decay_5B.yaml`: 954 decay
  steps, the "final 20%" rule). That is ≈ 3.0B more tokens, ≈ 8 GPU-h.
- **Comparator:** the 3 baseline seeds at d5B, per-document bpb.
  - Means: 0.84066 (`val_fwe_clean`), 0.88187 (`val_web_raw`).
  - T₅ = 2 × SD = **0.00061** and **0.00099**.
  - The D-057 verdict rules apply at 5B with these thresholds.
- The TE readout is reported for the extended run.

**Budget:** counts against the H7 reserve. One extension is pre-approved; the owner is notified at launch.

### TE shape descriptors (Q8)

`shape()` in `scripts/te_readout.py` is frozen as committed in a2124c6, before H4's TE is computed. It stays
descriptive.
- **Inputs:** the arm's trunk points on `val_fwe_small` that have both a TE and a band; at least 3 are needed.
- **Summaries:**
  - early = the mean TE of the first two points; late = the mean of the last two;
  - trend = the change in a linear fit of TE on log tokens across the trunk. "Rising" if > +0.01, "falling" if
    < −0.01, else "flat".
- **Shapes, checked in order:**
  1. "below the band at every point: cost" — every TE is below the band's lower edge;
  2. "head start" — early > the band's upper edge (mean of the first two), and late < early and ≤ the upper edge
     (mean of the last two);
  3. "late bloomer" — late > the upper edge (last two) and early ≤ the upper edge (first two);
  4. "durable" — late ≥ early and late > the upper edge (last two);
  5. "ends below the band: cost" — late < the lower edge (last two);
  6. otherwise "inside the band: no clear effect at trunk resolution".
- The baseline at step 1,907 stays the 4-seed mean.

## Amendment 2026-12-05 20:51: capacity checks C-1 and C-2 (planning agent's answers of 2026-12-05 evening), readout rules committed before running
**Question:** H4's register was used but changed nothing measurable. Did it free attention capacity that training did
not reuse (ii), or is it redundant (i)? And which attention layers mostly average?

**Both checks are inference-only.** Attention layers: 4, 8, 12, 16, 20, 24, 28. The register writes into layer 15's
input, so it could relieve layers 16–28.

**Common definitions:**
- **Scored documents:** the first 500 documents of `val_fwe_clean` and of `val_web_raw`, each truncated at 2,048
  tokens. Per-document bpb uses S-c's bytes and bins. The same documents are used for every model and condition, so
  comparisons are paired.
- **Cost of a condition:** bpb(condition) − bpb(intact model), same model and documents, pooled over a set's bytes,
  with a paired document-bootstrap 95% CI.
- **Mean ablation of a unit** (one head, or all 8 heads of a layer): replace the unit's slice of the attention output
  after the sigmoid output gate, before `o_proj` (`o` in `GatedAttention.forward`), with its mean.
  - The mean is taken over all token positions of a reference set: documents 500–599 of the same validation set,
    truncated at 2,048 tokens, disjoint from the scored ones.
  - It is one vector per head.
- **Budget:** ≤ 2 h of Spark. If the estimate is larger, cut documents, never conditions: head-level conditions first,
  down to no fewer than 150 documents per set. The resulting noise (CI half-width) is stated.

### C-1: head and layer ablation, H4 against the baseline seeds
- **Models:** H4 (decayed, loaded with the register) and the 5 baseline seeds at d2.5B.
- **Layer level:** all 8 heads of each attention layer, for all 7 layers and all 6 models.
- **Head level:** each of the 56 heads for H4 and seeds 0, 1 and 2. This is descriptive: the sorted cost
  distribution per layer, plus H4 against seed 0 head by head (they share init and data order).
- **Readout (layer level):**
  - **"Freed":** at ≥ 2 of layers {16, 20, 24, 28}, H4's cost is below the minimum of the 5 seeds' costs on both
    validation sets. This supports (ii).
  - **"Not freed":** at all of layers 16, 20, 24 and 28, H4's cost lies within the seeds' [min, max] on both sets.
    This supports (i).
  - **"Mixed":** anything else.

### C-2: attention replaced by averaging
- **Models:** baseline seed 0 at d2.5B and at d10B (both scales, as the standing rule asks), plus H4.
- **Substitution, one attention layer at a time:** keep the value projection, the output gate and `o_proj`; replace
  the attention output (before the gate) with a causal average of the values.
  - Each KV head's averaged values are repeated across the 4 query heads of its group (GQA), as attention does.
  - **Variants:**
    - uniform over positions s ≤ t in the document;
    - causal EMAs with half-lives 16, 64 and 256 tokens (m_t = γ m_{t−1} + (1 − γ) v_t, with m = v at the
      document start).
  - Each variant is applied to all heads of the layer.
- **Measures per layer:**
  - the substitution cost of each variant, and the best variant;
  - the layer's mean-ablation cost (from C-1 for `s0_2.5B_d` and H4; run for `s0_10B_d`);
  - the **averaging share** = 1 − (best substitution cost / ablation cost).
- **Readout:**
  - **"Averaging layer":** averaging share ≥ 0.75 for `s0_2.5B_d` and for `s0_10B_d`, on both validation sets.
  - Every layer's share is reported. A share computed from an ablation cost < 0.001 bpb is marked unstable; it still
    counts under the rule.

### Use of the outcome (next-round options, planning agent)
- **C-1 "freed" plus ≥ 1 averaging layer:** propose an iso-parameter swap: the register in, the averaging layer's
  attention out, the saved parameters into the MLPs.
- **"Not freed" and no averaging layer:** close the register line at this scale.
- **Mixed:** report it; the planner decides with H6.

### Add-on after H6
After H6's required post-run jobs, C-1's layer-level ablation runs on H6 with the same rules and documents (H6 in
H4's place).

**Report:** `reports/a_track/capacity_checks.md` and the handout after H6.

### Also recorded from the same answers
**H6 protection check:** the primary reading of D-065 is confirmed.
- If it fails, H6's verdict is not a test of the idea.
- If it passes and H6 is neutral, the result is recorded as "protection held, no benefit".

## Closing note 2026-12-06 02:53 (owner, D-071)
- **A-1 (H4): closed at this scale.** Neutral; the register is used but redundant. Capacity checks: C-1 mixed (work
  shifts from attention layer 20 to 16), C-2 found no averaging layer.
- **A-2 (H6): closed at this scale; not validly tested.** The protection check failed in 16 of 42 heads. Findings:
  overwriting, not decay, limits memory; partial protection cost bpb (+0.0023, TE ≈ 0.958).
- **A-3 (H5):** not run (S-b failed at 10B, D-059).
- **Backlog:** long context (32k); capacity-starved regimes (small models trained on many tokens per parameter).

# Note: S-b and S-f results (2026-12-04, 19:45)

## S-b (H5 pre-check): fails at 10B, so H5 is not run (A-track prereg §4)

DeltaNet decay forced to zero (state reset every token), on the first 4,000 `val_fwe_clean` documents, per-document
bpb (`analysis_cache/sb/`):

| Model | Baseline | Layers 1–3 | Control: layers 5, 15, 17 | Ratio | Rule (< 0.005 and < 1/5 of control) |
|---|---|---|---|---|---|
| `s0_2.5B_d` | 0.87932 | +0.00099 | +0.01335 | 0.07 | pass |
| `s0_10B_d` | 0.81434 | +0.00362 | +0.01363 | **0.27** | **fails** (limit 0.0027) |

- **Reading:** the early layers' memory use grows with training. The layers 1–3 ablation costs ×3.6 more at 10B than
  at 2.5B tokens, while the control's cost is unchanged.
- At the 2.5B screening scale an A-3 run would pass the rule, but the pre-registered check uses both models.
- **Decision for you:** keep "H5 not run", or change the rule (for example 2.5B only, since that is the screening
  scale).
- If H5 is dropped, its ≈ 7.8 GPU-h are free.

## S-f (H9 pre-check): no per-token conflict at h_final

Run 3, step 1,907, with its co-trained heads; one global batch, 1.05M tokens; λ included
(`reports/e2_screen/token_conflict_e2_r3_main_lref_step_001907.json`).

| | Value |
|---|---|
| cos(∂L_aux/∂h, ∂L_CE/∂h) per token: median (10th–90th %) | **+0.036** (−0.019 … +0.108) |
| share of tokens with cos < 0 / < −0.1 | 20.8% / **0.3%** |
| by position: mean cos at [0, 32) … [2048, 4096) | +0.054 … +0.037 (flat) |
| norm ratio \|∇aux\| / \|∇CE\| per token: median (90th %) | 0.012 (0.17) |
| cos of the batch-summed gradients at h | −0.075 |
| (parameter level, the same batch, D-053 Amendment 2) | (−0.24) |

**Reading:**
- Per token, at the aux head's input, the two gradients are nearly orthogonal and slightly aligned.
- The conflict seen at the parameter level (−0.24) only appears after summing over tokens and through the backbone's
  weights. It is not a per-token opposition at h_final.
- **H9 trigger:** its condition "S-f shows the conflict per token" is not met. E2-PC's per-token projection at h_final
  would change ≈ 21% of tokens by a small amount and leave the parameter-level conflict in place.
- A conflict-free variant would need the projection at the parameter level (as in PCGrad on per-group gradients).
  That is a different design, for the planning agent if E2 continues.

## Also since the H1 note

- **E7 phase A report:** committed (`reports/E7_phaseA_data.md`). Phase B is queued after N10.
- **A-track:**
  - prereg committed;
  - H4 (A-1) code ready: CPU tests pass; GPU test, benchmark-path validation and a 100-step smoke are queued on the
    Spark;
  - export / benchmark gap fixed (D-058): exports keep modules outside the HF layout, and benchmarks for such models
    run through our model code (validation against the HF path queued).
- **H3 (R2-A) smoke** runs next on the Spark. Run 4 ends ≈ 03:00 Sat, then H3.

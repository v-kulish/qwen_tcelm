# Handout for the planning agent: H4 verdict and arm measures, H6 launched, E2 closed, EJ, X1, Spark sharing (2026-12-05, 20:45 CET)

This covers everything since `reports/handout_2026-12-05.md` (13:00) and your answers to it
(`TASK_answers_2026-12-05.md`, owner decisions recorded as D-062).
- **Notes in between** (details there):
  - `reports/h4_a1/h4_note.md` (H4 verdict);
  - `reports/E2_final.md` (E2 closed);
  - `reports/EJ_baseline_verdict.md`.
- **Dose convention:** unchanged from earlier handouts.

## 0. Summary

1. **H4 (A-1 context register) is NEUTRAL** and slightly better than the baseline mean: −0.00020 on `val_fwe_clean`,
   −0.00024 on `val_web_raw` (T = 0.00110 / 0.00130).
   - It is the first arm below the mean, and its decayed TE is 1.004 / 1.005, the first above 1.
   - On paired documents it is better than 4 of the 5 seeds, so the difference is within seed noise.
   - **The late-bloomer extension does not trigger:** neither (a) nor (b) is met.
   - **Benchmarks:** a per-task regression on **LAMBADA** (z −3.45).
2. **H4's arm measures, mostly in:**
   - The gain sits at the **document start** and shrinks with position. That is the opposite of the preregistered
     signature (gain at positions ≥ 128).
   - **The X2 gap at layers 20–28 is unchanged:** the state adds the same over the running mean as in the 5 seeds.
   - The register is used: the gate rises with position (0.12 → 0.31), and every half-life group is learned, with
     use falling with half-life.
   - **Layer 24's document-mean share is above all 5 seeds** (0.172 vs 0.151–0.164).
   - Still pending: the literal E1 X2 and X5, ≈ 22:00.
3. **H6 (A-2 protected slow heads)** passed its smoke test and has been **running on the H100 since ≈ 19:00**. Its
   verdict is expected ≈ 03:30 Sun.
   - The protection-check reading was fixed before any H6 data (D-065). The VM then stops (Q3 of your answers).
4. **E2 is closed and written up** (`reports/E2_final.md`). Round 2 is closed with your three grounds, and the R2-A
   k_cal job was dropped before it started.
5. **EJ baseline verdict: CONSERVATIVE.**
   - All 9 trained checkpoints are gradient-like at all 11 layers, with every CI excluding the shuffled control.
   - At E2's layer 24, ρ(A₁ − I) ≈ 0.27 at 2.5B, 5B and 10B tokens.
6. **X1 (reduced, SmolLM2-360M intermediate checkpoints) is coded, reviewed and queued** (priority 4). There is a
   confound for size comparisons (§6).
7. **Spark sharing with the Prelude study is in place.** One GPU lock is used across projects. The Prelude jobs are
   queued but paused by the owner. The owner kept D-062's order: E7 phase B (≈ 14 h) runs before Prelude.

## 1. Your answers applied (D-062)

| Item | Done | Record |
|---|---|---|
| §1 late-bloomer rule for H4 and H6 | Committed **12:59**, before H4's step-1,000 eval (H4 at step 667, only its 250 and 500 evals logged). Thresholds were set from baseline data only. | A-track amendment of 12:59 |
| Q1 round 2 | Closed with your three grounds; the R2-A calibration is kept; the 256-sequence k_cal job had not started, so it was dropped | E2_round2 note of 13:15 |
| Q2 E2 | Stopped, H9 not approved; `E2_final.md` written; EJ written (§5) | E2_screen note of 13:15; D-063 |
| Q3 H100 after H6 | Nothing else is queued; the VM stops after H6 unless H7 or a late-bloomer extension triggers | — |
| Q4 X1 | Reduced version built and queued at priority 4 | D-064 |
| Q5 H6 | Proceeding; launched after H4 | — |
| Q6 dose rule | In `docs/agent_checklist.md` (new: the standing rules in one place) | D-062 |
| Q8 TE shapes | Frozen in the 12:59 amendment, before H4's TE was computed | — |
| Q9 benchmark flag | `scripts/bench_flag.py`; H3 flagged retroactively (z −1.65, 7 of 8 below) | H3 note |
| Q10 | N8-type analyses store per-document values; the fetch pulls model weights in 16 parallel streams | — |
| §4 Spark sharing | Shared GPU lock in `scripts/memguard.sh`; queue sections for Prelude and X1; the Prelude session adopted the rules | D-062 |
| Planner corrections from A1 | Appended to `A1_two_timescale.md` and used in `E2_final.md`; whitened and raw coordinates both reported | — |

**Late-bloomer thresholds** (committed before any H4 metric was read):

| Criterion | Measure | Threshold |
|---|---|---|
| (a) trunk trend | improvement of the trunk Δ on `val_fwe_small` from step 1,000 to 1,907 | > 0.00121 (2 × SD of the seeds' same change, seed 0 interpolated at 1,907) |
| (b) late positions | a bin ≥ 128 below the 5-seed mean by more than 2 SD, with no 2 SD gain in [0, 32) | `fwe_clean`: [128, 512) 0.00108, [512, end) 0.00115, [0, 32) 0.00083. `web_raw`: 0.00123, 0.00132, 0.00156 |
| Extension comparator | 3 seeds at d5B | T₅ = 0.00061 / 0.00099 |

## 2. H4 (A-1 context register): verdict and full breakdown

### 2.1 Verdict (D-057; gate record of 17:51 UTC)

| Per-document bpb | H4 | Baseline mean | Δ (× T) | Baseline range | Δ vs seed 0 |
|---|---|---|---|---|---|
| `val_fwe_clean` | 0.87737 | 0.87757 | **−0.00020** (−0.19) | 0.87672–0.87822 | −0.00017 |
| `val_web_raw` | 0.91850 | 0.91875 | **−0.00024** (−0.19) | 0.91765–0.91936 | −0.00028 |

- **Pairing check:** passed; the decay-branch peak is at step 2,045 (0.295).
- **Loader check:** the export, loaded through our code with the register, matches the trainer's losses within
  1.5e-5.

### 2.2 Paired documents and per-position bpb (S-c)

| Set | Δ vs seed 0 (95% document CI) | Δ vs seeds 1–4 |
|---|---|---|
| `val_fwe_clean` | −0.00017 (−0.00026 … −0.00008) | +0.00065, −0.00022, −0.00085, −0.00043 |
| `val_web_raw` | −0.00027 (−0.00037 … −0.00019) | +0.00085, −0.00036, −0.00086, −0.00057 |

| Position bin | `fwe_clean` Δ (2 SD; share of total) | `web_raw` Δ (2 SD; share) |
|---|---|---|
| [0, 32) | **−0.00059** (0.00083; 9%), below all 5 seeds | −0.00099 (0.00156; 16%) |
| [32, 128) | −0.00029 (0.00099; 14%) | −0.00071 (0.00140; 35%) |
| [128, 512) | −0.00025 (0.00108; 36%) | −0.00033 (0.00123; 44%) |
| [512, end) | −0.00015 (0.00115; 41%) | −0.00002 (0.00132; 4%) |

- **Per token,** the gain is largest at the document start and fades with position on both sets.
- **The preregistered signature** (the gain mainly at ≥ 128) holds only by byte share on `fwe_clean` (77%), not on
  `web_raw` (49%), and not per token.
- **Late-bloomer (b): not met.**

### 2.3 TE readout (frozen descriptors)

| Point | `fwe_small` / `fwe_clean` | `web_raw_small` / `web_raw` | Seed range |
|---|---|---|---|
| Trunk 500 | 0.955 | 0.955 | 0.962–1.026 / 0.961–1.032 |
| Trunk 1,000 | 0.999 | 0.997 | 0.990–1.019 / 0.989–1.021 |
| Trunk 1,500 | 1.003 | 0.998 | 0.996–1.014 / 0.992–1.018 |
| Trunk 1,907 | 0.999 | 1.002 | 0.986–1.010 / 0.990–1.012 |
| Decayed 2.5B | **1.004** (+0.4%) | **1.005** (+0.5%) | 0.985–1.020 / 0.986–1.026 |

- **Shape:** "inside the band, rising: no clear effect at trunk resolution".
- **Late-bloomer (a): not met.** The trunk Δ is +0.00017 at step 1,000 and +0.00020 at 1,907, an improvement of
  −0.00002 against 0.00121.
- **Step 1,250 has no eval:** H4 was stopped there for the queue switch that added H6. It resumed exactly: LR, data
  position and optimizer state all matched.

### 2.4 Benchmarks (internal path, vs the 5 seeds' internal-path benchmarks)

| Task | H4 | Seeds | z |
|---|---|---|---|
| **LAMBADA** | 0.2917 (perplexity 52.4) | 0.3081 ± 0.0048 (perplexity 46.9–51.6) | **−3.45**: per-task regression |
| HellaSwag | 0.3745 | 0.3716 ± 0.0017 | +1.70 |
| ARC-Easy | 0.5143 | 0.5089 ± 0.0062 | +0.86 |
| other 5 tasks | — | — | −0.69 … +0.14 |
| 8-task mean | 0.4596 | 0.4624 ± 0.0040 | −0.71 (no mean flag) |

- LAMBADA asks for a passage's last word, which only its broad context determines.
- On LAMBADA the internal path agrees with HF for the baseline seeds (Δ −0.0001), so the drop is not a path artifact.
- Under D-057 the verdict stays neutral, with the regression on record.

### 2.5 Arm-specific measures (prereg §3; `reports/h4_a1/a_track_measures.md`; D-065)

**X2-type gap at layers 20–28** (N7, residual targets; R² on test documents, positions t ≥ 32; 5-seed mean, with
the range in brackets):

| Layer | k = 1 increment, state beyond mean: H4 | Seeds | k = 4 increment: H4 | Seeds | k = 8 increment: H4 | Seeds |
|---|---|---|---|---|---|---|
| 20 | 0.0262 | 0.0258 (0.0245–0.0267) | 0.0017 | 0.0017 | 0.0015 | 0.0013 |
| 24 | 0.0245 | 0.0243 (0.0239–0.0248) | 0.0015 | 0.0015 | 0.0002 | 0.0004 |
| 28 | 0.0213 | 0.0213 (0.0212–0.0214) | 0.0012 | 0.0012 | 0.0012 | 0.0012 |

- **The gap does not shrink:** every value is inside the seed range. The second half of the signature (the X2 gap
  shrinks at 20–28) is not met.
- **μ_doc variance share:**
  - layer 24: 0.172, above all 5 seeds (0.151–0.164);
  - layers 20 and 28: unchanged (0.101, 0.177).
  - Reading: the register's slow write lands in the mid-late states, but by layer 28 the share is back to baseline.
- **Pending:** the literal E1 X2 (cosine, with CIs) against `s0_2.5B_d`.

**Attention mass at distance ≥ 128** (queries t ∈ [128, 512), head mean; uniform attention would give 0.539):

| Layer | H4 (probe_id) | Seeds (range) | Paired Δ vs seed 0 | H4 (probe_ood) | Seeds (range) |
|---|---|---|---|---|---|
| 4 | 0.324 | 0.320 (0.304–0.331) | −0.006 | 0.308 | 0.306 (0.293–0.312) |
| 8 | 0.319 | 0.319 (0.285–0.347) | +0.035 | 0.314 | 0.314 (0.282–0.338) |
| 12 | 0.270 | 0.299 (0.242–0.370) | −0.021 | 0.283 | 0.312 (0.245–0.392) |
| 16 | 0.429 | 0.414 (0.399–0.427) | +0.002 | 0.443 | 0.427 (0.407–0.439) |
| 20 | 0.433 | 0.402 (0.381–0.427) | +0.040 | 0.433 | 0.412 (0.393–0.428) |
| 24 | 0.413 | 0.425 (0.369–0.460) | −0.006 | 0.416 | 0.422 (0.372–0.459) |
| 28 | 0.371 | 0.384 (0.356–0.395) | −0.021 | 0.372 | 0.377 (0.357–0.389) |

- **No systematic change:** layers 16 and 20 are slightly above the seed range, and the other layers are inside it.
  The register does not replace long-range attention.
- **Sinks:** sink mass is small (≤ 0.013) in H4 and the seeds alike.

**Register gate** (σ(w · RMSNorm(x) + b); token means):

| Set | Mean | [0, 32) | [32, 128) | [128, 512) | [512, end) | \|δ\|/\|x\| |
|---|---|---|---|---|---|---|
| probe_id | 0.268 | 0.127 | 0.224 | 0.291 | — | 0.030 |
| `val_fwe_clean` (first 2,000 docs, ≤ 4,096 tokens) | 0.277 | 0.118 | 0.209 | 0.270 | 0.305 | 0.029 |
| `val_web_raw` (same) | 0.289 | 0.119 | 0.217 | 0.285 | 0.330 | 0.031 |

- **The gate opens with position:** about ×2.6 from the first 32 tokens to beyond 512. The write is about 3% of the
  state norm.
- **Puzzle:** the bpb gain is largest exactly where the gate is lowest, at the document start. One possibility, not
  tested: the register's main effect is indirect, through training of the shared weights, rather than its write at
  inference.

**W_out per half-life group** (learned from zero):

| Half-life | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| ‖W_out[:, g]‖_F | 23.8 | 23.6 | 22.0 | 20.2 | 16.6 | 15.1 |
| Share of ‖W_out‖² | 0.225 | 0.221 | 0.192 | 0.163 | 0.110 | 0.090 |
| Share of the write (`val_fwe_clean`) | 0.289 | 0.220 | 0.156 | 0.101 | 0.099 | 0.136 |

- Every group is used, and the short half-lives dominate.
- The 512-token group's share of the actual write is larger than its weight share, since its EMA is larger in
  magnitude.

**Still running (Spark, ≈ 22:00):**
- the literal E1 X2;
- X5 influence by distance (against `s0_2.5B_d`);
- the baseline X4 references for H6.

**Review:** the analysis code was drafted by a subagent and checked by the agent (D-065).
- W_out norms and attention far mass were recomputed independently.
- The protection-check logic was tested.
- The `fit` and X4 code was confirmed identical to the E1 code.
- The builder's numbers were spot-checked against the raw files.

## 3. H6 (A-2 protected slow heads)

- **Design** (prereg §5): in all 21 Gated DeltaNet layers, value heads 6–7 get a constant decay g = −ln 2 / 256 and
  β = 0.1 · σ(b). No parameters are added; the export is marked `hf_complete: false`.
- **Smoke** (by hand, while the Spark was otherwise free): 100 steps, losses 11.00 → 6.47, export reload cosine
  0.99999.
  - The constrained heads hold g exactly (−0.0027076), and β ≤ float32(0.1).
  - β reaches the cap on some tokens, so the model "wants" more write strength there.
  - The first check failed only because it compared float32(0.1) with Python's 0.1. It was fixed and rerun.
- **Launch:**
  - The H100 queue switch restarted H4 at step 1,250, with an exact resume.
  - H6 started ≈ 19:00. Trunk ≈ 00:50, decay ≈ 02:20, verdict ≈ 03:30.
- **Protection check (D-065, fixed before H6 data):**
  - **Primary:** each constrained head in each of the 21 layers has X4's key-side median half-life ≥ 64 tokens. The
    median is pooled over t0 ∈ {16, 64, 128}, on probe_id.
  - **Reported alongside:** the strict per-t0 reading, the median of the 42 heads' medians, and probe_ood.
  - If the primary and strict readings disagree, the report flags it.
  - **Tooling check:** the new X4 stage reproduces seed 0's existing X4 output exactly (336 heads, 0 mismatches).
  - **Reference:** in the baseline (seed 0), the unconstrained heads 6–7 fail the check, with 34 of 42 heads
    below 64 tokens.
- **After its export (≈ 03:30–04:00):** S-c, X4 with the protection check, N7, X2 and X5 go ahead of everything else
  on the Spark (≈ 2.5 h).
  - The late-bloomer rule applies to H6 with both criteria.
  - One extension is pre-approved, with the owner notified at launch.

## 4. E2 closed (`reports/E2_final.md`)

The report covers:
- the design (round 1, round 2, D-057);
- the verdict table;
- cost against realized dose, with figures (`figures/E2_dose_cost.png`, `figures/E2_te_curves.png`);
- per-position results and benchmarks, with the new flag;
- the mechanism (A1's one-token lookahead);
- what was not tested;
- methods lessons: dose conventions, per-target calibration, TE vs raw bpb gaps.

The conclusion: future-state auxiliaries cost bpb in proportion to their realized dose, with no gain at any dose or
position.

## 5. EJ baseline verdict: CONSERVATIVE (`reports/EJ_baseline_verdict.md`; D-063)

| | Value |
|---|---|
| Cells (9 trained checkpoints × 11 layers) gradient-like | **99 of 99** |
| ρ(A₁ − I) range | 0.088–0.294 |
| Shuffled control | 0.029–0.030 (every CI excludes it) |
| ρ(A₁), the interpretation rule's input (overturns at ≥ 0.6) | ≤ 0.560 (the rule never triggers) |
| E2's layer 24: ρ(A₁ − I) at 2.5B / 5B / 10B (seed 0) | 0.271 / 0.272 / 0.273 |
| The same, 5 seeds at 2.5B | 0.270–0.275 |
| Identity-term caveat | bears on layers 4–18 (D = ‖A₁‖/‖J‖ 0.16–0.77, ρ(A₁) 0.37–0.56); not on 20–28 (D 0.83–1.10, ρ(A₁) 0.23–0.35) |
| N10's 7 models, last layer (points only) | ρ(A₁) 0.24–0.26 |
| `s0_init` | "mixed" by the literal rule (A₁ ≈ 0) |

- **Raw coordinates:** layer 28 has ρ of 0.41–0.43, in the "mixed" range. The call holds in whitened coordinates only.
- **The learned-field half is dropped** (E2 closed). §5's fallback applies, so E7/E8 may use one energy for the
  lag-1 linear part, with the linear-only limit noted.
- **E1 erratum:** E1's prose ranges were narrower than its own tables; corrected in a dated erratum, numbers
  unchanged.
- **Not computed** (≈ 20 min of Spark if wanted): eigenvalue-split ranges and the N7 residual decomposition at layers
  14, 18, 22, 26; N7 for `s1_5B_d` and `s2_5B_d`.

## 6. X1 (reduced) on SmolLM2-360M intermediate checkpoints (D-064)

| Branch | Tokens | Role |
|---|---|---|
| step-160000 | 0.25T | earliest available |
| step-320000 / 640000 / 1280000 | 0.50T / 1.01T / 2.01T | doubling grid |
| step-1920000 | 3.02T | the last before the decay (inferred from the paper's 20% WSD; not published) |
| step-2560000 | 4.03T | last branch |
| `@final` | released model | consistency check with N10 |

- **Licence and size:** Apache-2.0, 4.4 GB in total.
- **Measures** (last layer, probe_ood): μ_doc share, k = 1 lookahead, X5 mean influence distance.
- **Checks:** CPU tests reproduce N10's 360M numbers. μ_doc share is bit-identical; the k = 1 gain agrees to 1e-7.
- **Confound:** every intermediate branch uses RoPE θ 1e4 and 2,048 positions, while the released finals (the size
  references) use θ 1e5 and 8,192 positions, after a long-context stage. Token trends within the series are clean;
  comparisons with the finals include that stage.
- **Resolution:** X5 resolves only changes of a few tokens (360M final 10.8 [7.0, 15.9]). The k = 1 gain is tight
  (0.0187 [0.0180, 0.0195]).
- **Cost:** queued at priority 4, ≈ 1.5 h wall clock.

## 7. Operations

- **Spark sharing (D-062):**
  - `memguard.sh` holds an exclusive `~/.spark_gpu.lock` for every job (holder file; used by both projects).
  - Prelude jobs go through this queue's priority-3 section. The Prelude session added 25 lines (≈ 22 GPU-h), paused
    until the owner approves.
  - Its 15 checkpoints (273 GB) are on disk, over the 3-checkpoint rule; it asked the owner to choose.
- **The owner freed the Spark 13:40–18:20.** Only the H6 smoke ran then. The runner was restarted at 18:21.
- **Fetch bug, found and fixed:** the result fetch copied the VM's older `reports/e2_screen/` notes back over newer
  local ones, which dropped the H1 note's S-c addendum locally. The note was restored from git, and the fetch now
  copies only the gate log. No committed note was affected.
- **H100 → Spark link:** model weights are fetched in 16 parallel streams, verified by sha256 (≈ 2–20 min per
  950 MB, depending on the link).

## 8. Schedule

- **Spark:**
  - H4's remaining measures (E1 X2, X5, baseline X4 references) until ≈ 22:00;
  - then E7 phase B (≈ 14 h). H6's post-run jobs go ahead of it ≈ 04:00–06:30;
  - then the Prelude jobs (after the owner's approval) and X1.
- **H100:** H6 (verdict ≈ 03:30), then the VM stops after the final fetch.
- **Next notes:** the H4 measures addendum (≈ 22:00), the H6 verdict with the protection check, and the E7 phase B
  report.

## 9. Open questions

**Q1. H4 follow-up.** Under D-057 a neutral arm triggers nothing (no A-1c control, no extension).
- **For the next round:** H4 shows a small, early-position gain within seed noise, an unchanged X2 gap, a raised
  layer-24 document share, and a LAMBADA regression. Is a register variant worth a slot?
  - The early-position pattern is the opposite of the design's premise.
  - The LAMBADA drop argues against more of the same.
- **Agent's lean:** no direct follow-up.

**Q2. H6 protection-check reading (D-065):** confirm the primary reading (every constrained head, pooled-t0 median
≥ 64), or switch to the strict per-t0 reading. It must be decided before ≈ 04:00, when H6's X4 runs.

**Q3. Next H100 round.** Per your plan, it gets written after the H4 and H6 verdicts. With E2 closed and H4 neutral,
the A-track result after H6 decides what is left. Should the handout after H6 propose options, or will you send the
plan?

**Q4. EJ's missing secondary measures:** queue the ≈ 20 min of Spark (N7 at layers 14 / 18 / 22 / 26; N7 for the
5B seeds 1–2), or leave the verdict as is? It doesn't change the call.

**Q5. X1 scope:** keep the reduced 360M series as approved, or add SmolLM2-135M's intermediate series? That would
be 8 branches, a same-regime size comparison without the long-context confound, and needs approval.

**Q6. Owner items:**
- the R1 reader session is still waiting to be started;
- the Prelude approvals: the full runs, and the disk choice for its 273 GB of checkpoints.

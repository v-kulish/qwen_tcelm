# H6 (A-2 protected slow DeltaNet heads): note

**Arm:** heads 6 and 7 of every DeltaNet layer with the decay fixed at a 256-token half-life and β ≤ 0.1
(`docs/prereg/A_track.md` §5). Single seed, d2.5B (D-057).
**Status:** A-2 closed at this scale, with no redesign (D-071 D4). This note collects the verdict (handout of
2026-12-06 03:00, §2) and the post-run analyses that finished at 04:54.

## Summary

- **Verdict: NEGATIVE.** Δ per-document bpb +0.00230 on `val_fwe_clean` and +0.00230 on `val_web_raw` (2.1 and 1.8 ×
  T). TE: trunk 0.965 at step 1,907, decayed 0.958 (≈ −4% tokens).
- **Not a test of the idea:** the protection check failed in 16 of 42 constrained heads (D-065 / D-066 rule). The decay
  constraint itself held exactly; the writes were lost by overwriting.
- **New in this note (post-run jobs):**
  - the cost is uniform over document positions;
  - late-bloomer criterion (b) is not met;
  - N7 / X2 are unchanged;
  - X5 (5 seeds): more influence from far back than every seed at layers 3–21, and inside the seed range at 25–28;
  - C-1: more reliance on attention layers 16 and 24.

## Verdict and protection check (from the handout)

| Per-document bpb | H6 | Baseline mean | Δ (× T) | Δ vs seed 0 |
|---|---|---|---|---|
| `val_fwe_clean` | 0.87987 | 0.87757 | **+0.00230** (2.1) | +0.00233 |
| `val_web_raw` | 0.92105 | 0.91875 | **+0.00230** (1.8) | +0.00227 |

- **Protection:** 16 of 42 constrained heads fall below a 64-token median half-life, in layers 1–3, 5, 21–23 and 25–27.
  The strict per-t0 reading and probe_ood agree.
  - The median of the constrained heads' medians is 74.5 tokens, against 9 for the same heads in seed 0 (≈ 8× longer).
  - The decay-only half-life is 257 in every constrained head, so the constraint was exact.
  - Full table in `a_track_measures.md`.
- **Benchmarks** (internal path):
  - PIQA z −2.50 (t −2.28): a per-task flag;
  - WinoGrande z +3.26;
  - 8-task mean z −0.82, with 7 of 8 below the mean; no mean flag.
- **Late-bloomer criterion (a):** not met (0.00106 against 0.00121).

## Paired documents and per-position bpb (S-c)

`scripts/sc_arm_compare.py` (it reproduces H4's comparison to 1e-16) → `h6_sc_per_position.json`.

**Paired documents** (1,000-sample document bootstrap):

| Set | vs s0 (95% CI) | vs s1 | vs s2 | vs s3 | vs s4 |
|---|---|---|---|---|---|
| `val_fwe_clean` | +0.00233 (+0.00224 … +0.00242) | +0.00315 | +0.00228 | +0.00165 | +0.00207 |
| `val_web_raw` | +0.00227 (+0.00218 … +0.00237) | +0.00340 | +0.00218 | +0.00169 | +0.00197 |

H6 is worse than every seed on paired documents.

**Per-position Δ vs the 5-seed mean** (2 × the seeds' per-bin SD; share of the total Δ):

| Position bin | `fwe_clean` Δ (2 SD; share) | `web_raw` Δ (2 SD; share) |
|---|---|---|
| [0, 32) | +0.00247 (0.00083; 3%) | +0.00248 (0.00156; 4%) |
| [32, 128) | +0.00238 (0.00099; 10%) | +0.00224 (0.00140; 12%) |
| [128, 512) | +0.00226 (0.00108; 29%) | +0.00219 (0.00123; 32%) |
| [512, end) | +0.00229 (0.00115; 57%) | +0.00238 (0.00132; 52%) |
| all | +0.00230 | +0.00230 |

- **The cost is flat across positions:** +0.0022 to +0.0025 bpb per bin on both sets, beyond 2 SD in every bin. Longer
  retention in the constrained heads bought nothing at late positions, where long memory should pay. The cost is
  general, not a trade of early loss for late gain.
- **Late-bloomer criterion (b): not met.** No late bin is below the mean, on either set.

## N7 / X2 at layers 20–28: unchanged

- **N7 (residual targets):** mostly inside the 5 seeds' range, with small exceedances on both sides.
  - Layer 24 at k = 1 is slightly above: increment 0.0255 against 0.0239–0.0248, gap 0.0138 against 0.0109–0.0128.
  - Layer 20 at k = 1 is slightly below: gap 0.0130 against 0.0138–0.0156.
  - Layer 28 matches the seeds.
  - The μ_doc variance shares are inside the seeds' range at all three layers.
- **Literal E1 X2** (against `s0_2.5B_d`): increments within 0.002, gaps within 0.004.

## X5 influence by distance, against the 5 seeds

Seed 4's X5 finished at 05:43, so the band now covers seeds 0–4. Seed 0 is unpaired (it has no per-document curves).

| Layer | Mean distance, H6 [seed range] | Far influence (k = 128, 256), H6 [seed range] | Far uptick, H6 [seed range] |
|---|---|---|---|
| 4ᴬ | 0.28 [0.14–0.25] ↑ | 0.0002 [0.0000–0.0002] | 2.64 [0.50–6.49] |
| 8ᴬ | 0.91 [0.49–0.75] ↑ | 0.0010 [0.0002–0.0005] ↑ | 4.61 [1.40–6.04] |
| 12ᴬ | 1.77 [0.91–2.29] | 0.0022 [0.0005–0.0023] | **4.60 [1.47–3.22] ↑** |
| 16ᴬ | 2.24 [1.43–2.56] | 0.0033 [0.0014–0.0041] | **2.29 [1.03–1.97] ↑** |
| 20ᴬ | 3.19 [2.16–3.66] | 0.0090 [0.0037–0.0090] ↑ | **2.42 [0.83–1.62] ↑** |
| 24ᴬ | 4.03 [3.06–5.29] | 0.0212 [0.0093–0.0201] ↑ | 2.52 [0.69–2.53] |
| 28ᴬ | 4.31 [3.88–5.04] | 0.0263 [0.0148–0.0279] | 2.39 [1.03–3.07] |

**Above the 5-seed range, all 28 layers considered:**

| Measure | Layers above the range |
|---|---|
| Mean distance | 3–9 |
| Far influence | 6–11, 19, 20, 24 |
| Far uptick | 1–3, 10–21, 23, 26 |

**Below the range:** none.

- **More influence from far back, mostly in the early and middle layers.** Layers 6–19 are where the constrained heads
  held their protection (median half-life 66–132 tokens), and the effect is clearest there. At the late layers 25–28,
  where protection failed, H6 is inside the seed range.
- **Over layers 15–28,** far influence is 1.40× the seed mean (attention layers) and 1.39× (DeltaNet layers). Each seed
  against the other four spans 0.67–1.47 and 0.69–1.64, so this aggregate stays inside the seed spread.
- **Reading:** the longer retention is visible as a modest shift of influence toward the far past, yet bpb is worse at
  every position (S-c above). The extra long-range reads did not pay at 4k context.
- **For comparison, H4 against the same 5 seeds** (`reports/h4_a1/h4_note.md`, addendum of 06:00):
  - mean distance below the range at layers 8–13;
  - far influence below at layers 3–9, 12–14 and 26–28;
  - inside at layers 15–25.

## C-1 layer ablation (add-on; `reports/a_track/capacity_checks.md`)

Cost of replacing an attention layer's output with its reference mean, bpb:

| Layer | H6 `fwe_clean` | Seeds [min, max] | H6 `web_raw` | Seeds [min, max] | H4 `fwe_clean` |
|---|---|---|---|---|---|
| 4 | 0.0039 ↓ | 0.0041–0.0060 | 0.0030 | 0.0030–0.0047 | 0.0061 |
| 16 | 0.0242 ↑ | 0.0158–0.0233 | 0.0321 ↑ | 0.0198–0.0291 | 0.0256 ↑ |
| 20 | 0.0146 | 0.0128–0.0267 | 0.0141 | 0.0128–0.0286 | 0.0117 ↓ |
| 24 | 0.0155 ↑ | 0.0072–0.0151 | 0.0162 ↑ | 0.0065–0.0146 | 0.0122 |
| 28 | 0.0022 ↑ | 0.0016–0.0021 | 0.0017 | 0.0011–0.0018 | 0.0021 |
| sum of 7 layers | 0.0783 | 0.0697–0.0783 | 0.0821 | 0.0710–0.0796 | 0.0801 |

- H6 relies more on attention at layers 16 and 24 than any seed, and its total attention reliance is at or above the
  seeds' maximum. That fits a DeltaNet backbone made weaker by 2 constrained heads per layer.
- **Caution on reading H4's C-1:** H4's "more reliance on layer 16" appears in H6 too. With 5 seeds, a new model falls
  outside their [min, max] with probability ≈ 1/3 per layer by chance, so single-layer exceedances are weak evidence.
  This supports reading H4's C-1 as a shift within arm-to-arm variation, not freed capacity (D-071 D3 stands).

## What stands (D-071 D4)

1. **Overwriting, not decay, limits DeltaNet memory.** The decay was held exactly at 257 tokens, yet writes were lost
   within 64 tokens in the early and late layers. This agrees with X4 and with N10 on Qwen3.5.
2. **Partial protection is costly and uniform.**
   - +0.0023 bpb at every position, with a falling trunk TE and β at its cap in the smoke.
   - The model wanted those heads for short, strong writes.
   - The longer retention shows only as a small rise in influence from 128–256 tokens back (X5), with no bpb gain at
     late positions.
3. **Backlog:** protected memory could matter at long context (32k), not at 4k with 7 attention layers.

**Files:** `a_track_measures.md` / `.json` and figures (`scripts/a_track_report.py h6`); `h6_sc_per_position.json`;
`te_readout.json`; `reports/a_track/capacity_checks.md` (C-1 add-on). One input is still pending: the paired X5
differences need seed 0's per-document curves (≈ 50 min, optional).

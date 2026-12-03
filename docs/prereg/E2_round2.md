# Pre-registration: E2 round 2, residual (lookahead) targets

**Status:** written 2026-12-04, before any E2 screen run (round 1 has not started). Source:
`docs/TASK_roadmap_2026-12-04.md` §2.2.
**Amendments:** add a dated section at the end; never edit the rules above it.

## 1. Rationale

E1 shows that round-1 targets at k ≥ 4 mostly encode slow document context the model already carries:
- X2: a causal running mean beats the state for k ≥ 4; the state's increment is ≈ +0.007 at k = 8 and ≈ 0 at k = 16.
- X3: the Markov residual grows with k.

Round 2 removes the slow context from the targets, so the auxiliary loss can only be met by genuine lookahead.

## 2. Targets

In the round-1 target space (RMS-normed layer-24 states, centered by the running buffer μ, fixed orthonormal P with
seed 20261203), **before** L2 normalization:
- y_t = P c_t;
- m_t = γ · m_{t−1} + (1 − γ) · y_t, causal, reset at each document start, stop-gradient, γ = 0.95;
- **R2-A, next-block residual (primary):** target normalize(mean_{j=1..16} y_{t+j} − m_t);
- **R2-B, per-offset residual (secondary):** targets normalize(y_{t+k} − m_t), k ∈ {2, 4, 8}, equal weights;
- **predictions:** the round-1 head design (2-layer MLP 1024 → 1024 → 256, SiLU, from the final hidden state), L2
  normalized; loss 1 − cos;
- **masks:** a pair counts only if the whole block (R2-A: t+1 … t+16) or the offset (R2-B) lies in t's document.

## 3. Dose

λ for each R2 variant is calibrated with the round-1 frozen-baseline method at `s0_2.0B_s`, for a realized ratio of
**0.07**. Realized-dose logging (round-1 amendment N1) applies.

## 4. Runs and comparison

- **Runs:** R2-A at its λ_ref; R2-B at its λ_ref. d2.5B protocol, seed 0, H100.
- **Comparison:** the 5-seed baseline and the round-1 controls (MTP-matched, shuffled-target), with the round-1
  promotion rule (amendment of 2026-12-03, §6) and the paired analysis (N3).
- **Own control:** if an R2 variant meets the promotion rule, its own shuffled-target control (targets from another
  sequence, same λ) runs before promotion.

## 5. Trigger and budget

- **Trigger:** runs after the round-1 screen, whatever its outcome. That is what makes it a pre-planned test and not a
  rescue.
- **Budget:** about 16 GPU-h, plus 8 if the own control is needed. The owner approves the hours when the screen ends.

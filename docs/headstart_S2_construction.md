# Head-start screen S2 (HS-13): mimetic attention initialization, construction and constants

**Status:** written 2026-12-06 for the S2 amendment of `docs/prereg/headstart_screens.md` (§2 asks for "the exact
construction and its scale constants"), before any S2 run. CPU work only; the full-size step-0 check
(`scripts/s2_step0_check.py`) and the smoke (`configs/train/headstart/s2_smoke.yaml`) are for the GPU queue.
- **Owner's spec (D-071):** mimetic initialization in the 7 attention layers, W_Q W_Kᵀ ∝ I and W_V W_O ∝ −I as in
  Trockman & Kolter (2023), adapted to GQA 4:1, the gated query, partial RoPE (25%) and QK-norm; loss and gradient
  norms within 2% of the baseline's at step 0, otherwise report back before launching.
- **Code:** `ModelConfig.mimetic_attn` (`MimeticAttnConfig`, off by default), `TCELM._init_mimetic_attn`; config
  `configs/train/headstart/s2_mimetic.yaml`; tests `tests/test_mimetic_init.py`.

## 0. Summary

- **Construction** (per attention layer; row vectors, x ↦ xW; s = 0.64 and s_o = 0.0855 are the baseline's scales;
  O_g, U_g ∈ R^{1024×256} Haar-orthonormal, one per KV group; G entries iid N(0, 1/1024)):
  - keys W_K,g = s O_g; queries (4 per group) W_Q,h = s (b₁ O_g + a₁ G_h) ⇒ **W_Q,h W_K,gᵀ = s² (a₁Z_h + b₁I) P_g**;
  - values W_V,g = v_scale · s U_g; outputs W_O,h = o_scale · s_o (a₂ G′_h − b₂ U_gᵀ)
    ⇒ **W_V,g W_O,h ∝ P′_g (a₂Z′_h − b₂I)**;
  - the gate half of `q_proj`, the q/k norms and everything outside the 7 attention layers keep the baseline init.
- **Constants:** (a₁, b₁) = (0.9014, 0.4330): self-logit gap √256 · b₁ = 6.93, the paper's diagonal-to-noise ratio
  (√48 in its LM setting, 6.7 in its ViT setting). (a₂, b₂) = (0.7071, 0.7071), the paper's ratio. v_scale 0.28 and
  o_scale 0.66 match the baseline's step-0 gated attention output and sublayer output RMS on the check batch.
- **QK-norm** makes only the q–k cosine matter (§4); **RoPE** keeps the identity at offset 0 and adds a mild recency
  term (§5); the identity covers all 256 dims.
- **Step-0 check (CPU estimate): fails.** The loss agrees (≤ 0.01%), but the global gradient norm is +14.6% and +15.6%
  on two 2,048-token windows (fp32): a −I output shrinks the small step-0 residual stream at first order, and every
  gradient scales with 1/RMS (§8). The QK half alone passes (−1.7%, −1.1%). **Not cleared to launch; the owner chooses
  among the options of §9.**

## 1. The paper's construction (Trockman & Kolter, ICML 2023, §4 and §7; read from the arXiv PDF)

- **Targets** (one head, query/key factors W_Q, W_K ∈ R^{d×k}, k = d / #heads; value and projection full d×d):
  - W_Q W_Kᵀ ≈ α₁ Z₁ + β₁ I (Eq. 1) and W_V W_proj ≈ α₂ Z₂ − β₂ I (Eq. 2), Z_i ~ N(0, I/d), α_i, β_i ∈ [0, 1].
- **Factorization by SVD:** for the full-rank value/projection pair, α₂Z₂ − β₂I = UΣVᵀ split between W_V and W_proj;
  for the low-rank query/key pair the reduced SVD, W_Q = U[:, :k] Σ[:k]^½, W_K = V[:, :k] Σ[:k]^½. Z is resampled for
  each head. (The printed Eqs. 3–7 swap the Z labels and write W_V := U₁Σ₁ without the square root; I read them as the
  symmetric split, which is what the targets require.)
- **Constants:** ViTs α₁ = β₁ = 0.7, α₂ = β₂ = 0.4 (all vision experiments). Language models (§7, chosen on char-level
  PTB, reused for word-level PTB and WikiText-103): **α₁ = 0, β₁ = 0.5, α₂ = β₂ = 0.2**. Gains there were small
  (WikiText-103 ppl 28.87 → 28.21). Their ablation (ViT-Ti, CIFAR-10): init only W_Q, W_K 89.17; only W_V, W_proj 87.23;
  both 91.38 (the default-init baseline of that model is ≈ 86–86.7, Table 1).
- **What it does:** with LayerNorm'd inputs X ~ N(0, I), E[(X+P)(αZ+βI)(X+P)ᵀ] = βdI + βPPᵀ (Eq. 8): attention maps
  biased to the diagonal and to the positional kernel PPᵀ; W_V W_proj ≈ −βI makes each attention layer act like
  X(I − β) + αZX (Eqs. 10–13), a LayerScale-like damping of the residual stream.

## 2. Our layer and notation

`GatedAttention` (7 layers: 4, 8, …, 28), d = 1024, H = 8 query heads, KV = 2 key/value heads (r = H/KV = 4, query head
h uses group g(h) = h // 4), D = 256. Row-vector convention, n = the block input after `input_layernorm` (RMS 1 at init,
the norm's gain is 1):
- q_h = n W_Q,h with W_Q,h = (rows [2hD, 2hD + D) of `q_proj.weight`)ᵀ ∈ R^{d×D} (the query half; rows
  [2hD + D, 2(h+1)D) are the gate half, **not touched**);
- k_g = n W_K,g, v_g = n W_V,g (rows [gD, (g+1)D) of `k_proj` / `v_proj`, transposed);
- out = Σ_h õ_h W_O,h with W_O,h = (`o_proj.weight[:, hD:(h+1)D]`)ᵀ ∈ R^{D×d} and õ_h = σ(gate_h) ⊙ Σ_j a_hj v_g(h),j;
- logits: scale · RoPE(q̂_h) · RoPE(k̂_g), q̂ = ZCRMSNorm(q) = √D q/‖q‖ (gain 1 at init), scale = D^−½.

So "W_Q,h W_K,gᵀ" is the d×d bilinear form n_i M n_jᵀ of the logits (before the norms), and "W_V,g W_O,h" is the d×d map
n ↦ n M of one head pair under attention to self. In PyTorch's (out × in) convention the user's W_V,g W_O,hᵀ is the
transpose of the same matrix; I and the law of Z are transpose-invariant, so the statements are the same.

Baseline init (`TCELM._init_module`): every weight N(0, σ²) with σ = `init_std` = 0.02, `o_proj` N(0, σ_o²) with
σ_o = σ/√(2·28) = 0.00267. Hence per-coordinate scales s = σ√d = 0.64 for q, k, v and per-row norm s_o = σ_o√d = 0.0855
for W_O,h.

## 3. The construction

Per attention layer, from the dedicated generator (seed `init_seed + 4_000_003`):

1. O = [O_0 | O_1] ∈ R^{d×KV·D}: Haar-orthonormal columns (QR of a Gaussian, column signs fixed by diag(R) > 0). One
   D-dim key subspace per KV group; the two groups' subspaces are orthogonal. U = [U_0 | U_1]: the same, independent,
   for the values.
2. Normalize the constant pairs: (a₁, b₁) = (α₁, β₁)/‖(α₁, β₁)‖, (a₂, b₂) = (α₂, β₂)/‖(α₂, β₂)‖.
3. **Keys:** W_K,g = s · O_g.
4. **Queries** (each of the 4 heads of group g): W_Q,h = s · (b₁ O_g + a₁ G_h), G_h ∈ R^{d×D} iid N(0, 1/d), fresh per
   head.
5. **Values:** W_V,g = v_scale · s · U_g.
6. **Outputs** (each head h of group g): W_O,h = o_scale · s_o · (a₂ G′_h − b₂ U_gᵀ), G′_h ∈ R^{D×d} iid N(0, 1/d).

Resulting products (exact identities; Z_h, Z′_h ~ N(0, I/d) d×d):
- **W_Q,h W_K,gᵀ = s² (a₁ Z_h + b₁ I) P_g**, P_g = O_g O_gᵀ (Z_h = G_h O_gᵀ + any N(0, 1/d) block on the complement);
- **W_V,g W_O,h = v_scale · o_scale · s s_o · P′_g (a₂ Z′_h − b₂ I)**, P′_g = U_g U_gᵀ.

These are the paper's targets α₁Z + β₁I and α₂Z − β₂I, each projected onto the subspace of the factor that GQA shares.
In both cases the dependent factor is the least-squares optimum: for a shared key W_K,g with orthonormal-times-s columns,
argmin_W ‖W W_K,gᵀ − A_h‖_F = A_h W_K,g (W_K,gᵀ W_K,g)⁻¹ = (1/s) A_h O_g, which is step 4 with A_h = α₁Z_h + β₁I
(Z_h O_g has iid N(0, 1/d) entries); the same argument with the shared value factor gives step 6.

**Why not the paper's SVD factorization.** (i) GQA: four query heads share one key, so a per-head SVD cannot supply
the key factor; (ii) under QK-norm only directions matter, and an isotropic key factor makes the query–key cosine
explicit (§4) instead of weighting key coordinates by Σ^½; (iii) for the paper's own LM constants (α₁ = 0) the SVD of
β₁I is degenerate (any basis). The paper's per-head rank-k truncation keeps the top singular directions of αZ + βI; ours
keeps a random D-dim subspace. Both are rank-D approximations of the same target.

**Gate half:** the gate rows of `q_proj` keep the base init (their RNG draws are unchanged), so the gate starts as in the
baseline: σ(gate) mean 0.4998, s.d. 0.147 (pre-activation s.d. 0.64; measured gate means 0.4995–0.5003 in every layer).

## 4. QK-norm: what "∝ I" means, and the constant b₁

- **Scale-free forward.** q_norm and k_norm divide each head's q and k by its own RMS after the projection (their
  weights start at 0, i.e. a gain of 1), so the logits depend on W_Q,h and W_K,g only through directions:
  logit_ij = √D · cos(q_i, k_j) (before RoPE, which preserves norms), bounded by √D = 16. The magnitudes of W_Q, W_K
  only set the gradient scale (∝ 1/‖q‖), so they keep the baseline's per-coordinate scale s (Frobenius norms equal the
  baseline's in expectation; tested within 10% at tiny scale).
- **"∝ I" under the norm** means: a token's normalized query is aligned with its own normalized key. With the
  construction, for any input (RMS 1), ‖n O_g‖² ≈ ‖n G_h‖² ≈ D, so cos(q_h(n), k_g(n)) ≈ b₁ (tested), the self-logit is
  **√D · b₁** above the off-diagonal logits, and the off-diagonal logits between unrelated tokens stay ≈ N(0, 1), as in
  the baseline (where cos ~ N(0, 1/D)).
- **Why the paper's numbers cannot be copied.** Without QK-norm, the paper's logit scale is set by β₁ and k; with it,
  the logit scale is fixed by D and only the cosine is free. The paper's LM choice α₁ = 0 would give q = k, a self-logit
  of 16 (the maximum) and a one-hot, gradient-free softmax.
- **The invariant that transfers** is the diagonal-to-noise ratio ρ = tr M / ‖M‖_F of the per-head product (for
  Gaussian, normalized inputs: the self-logit's excess over the off-diagonal logits, in units of their s.d.):

  | Setting | d | k | α₁ | β₁ | ρ |
  |---|---|---|---|---|---|
  | paper, ViT-Ti (all vision results) | 192 | 64 | 0.7 | 0.7 | 6.7 |
  | paper, LM: char/word PTB | 384 | 48 | 0 | 0.5 | 6.9 (= √48) |
  | paper, LM: WikiText-103 | 410 | 41 | 0 | 0.5 | 6.4 (= √41) |
  | paper's ViT constants on our shapes (their SVD) | 1024 | 256 | 0.7 | 0.7 | 13.5 |
  | **ours** | 1024 | 256 | 0.9014 | 0.4330 | **6.93** |

  (Computed numerically, mean of 5 draws; `tr M/‖M‖_F` = corr(M, I)·√d.) Both of the paper's settings sit at ρ ≈ 6.4–6.9.
  For our construction ρ = √D · b₁, so **b₁ = √48 / 16 = √3/4 = 0.4330, a₁ = √13/4 = 0.9014** (the PTB value, which is
  also the ViT one within 4%).
- **Measured at full size** (CPU, fp32, seed 0, the check batch of §7; first segment of each sequence, ≤ 1,024
  tokens): the mean attention on the diagonal is 0.70–0.77 per layer (baseline 0.027), the attention entropy 1.6 nats
  (baseline 4.25). On the longest such segment (1,044 tokens, sequence 0) the diagonal is 0.51–0.58 (baseline 0.007),
  the entropy 3.0 nats (5.45). That is the paper's "between untrained and identity" regime, not a one-hot.

## 5. Partial RoPE: identity on all 256 dims

- Dims [0, 64) of each head are rotated (rotate-half pairs, θ = 1e7, inv_freq_f = θ^(−2f/64), f = 0..31); dims
  [64, 256) are not. The rotated part of a logit is q_rotᵀ R((i − j)θ) k_rot.
- **At offset 0** (a token and itself) R = I exactly, so the identity structure in the rotated dims gives the same
  "attend to similar tokens" as in the unrotated dims: the full self-logit √D b₁ = 6.93.
- **At offset Δ** the identity part is weighted by κ(Δ) = [(D − 64) + Σ_f 2 cos(Δ θ_f)] / D for identical content:

  | Δ | 0 | 1 | 4 | 16 | 64 | 256 | 1024 | 4095 |
  |---|---|---|---|---|---|---|---|---|
  | κ(Δ) | 1 | 0.994 | 0.962 | 0.932 | 0.924 | 0.908 | 0.903 | 0.865 |

  With θ = 1e7, 14 of the 32 rotary pairs turn by less than 0.5 rad over 4,096 tokens, so the structure survives in the
  rotated dims; it adds a mild recency preference among similar tokens (≤ 0.93 logits at Δ = 4095). This is the RoPE
  analogue of the paper's β₁PPᵀ term (Eq. 8), which their ablations found important (sinusoidal vs random positions).
- **Decision:** the identity structure covers all 256 dims (no special case). Restricting it to the 192 unrotated dims
  would remove the recency term and lower the self-logit gap by a quarter (to 5.2) unless b₁ were raised; the
  difference is small, and I did not implement it.

## 6. VO: shared values, the output gate, and "−I" in the appropriate sense

- **Per head pair:** W_V,g W_O,h ∝ P′_g (a₂ Z′_h − b₂ I): the paper's target projected on group g's value subspace;
  corr(M, −I) = b₂ √(D/d) = 0.354 (a rank-D matrix cannot exceed √(D/d) = 0.5).
- **The gate:** σ(gate) is independent of V and O at init, so E[W_V,g diag(σ_h) W_O,h] = σ̄ · W_V,g W_O,h with σ̄ = 0.50:
  the structure is kept in expectation and halved, exactly as the gate halves the baseline's output. The per-coordinate
  spread of σ lowers the realized alignment by the factor σ̄/√E[σ²] = 0.96. No compensation is applied (the variance
  match below is against the baseline, which has the same gate).
- **The appropriate sense: the layer's composite under attention to self.** out = n Σ_h W_V,g(h) diag(σ_h) W_O,h
  ≈ σ̄ · c · (−4b₂ P′_V + 2a₂ Z̃), P′_V the projector on the 512-dim value space (rank KV·D = d/2 under GQA). The identity
  parts of the 4 heads of a group add coherently, the noise parts do not. For unit-RMS input,
  cos(out, −n) = 2b₂ / √(8b₂² + 2a₂²) = **0.632** with α₂ = β₂ (the paper's ratio), against the paper's full-rank 0.707;
  GQA caps it at √(512/1024) = 0.707 even with no noise. Measured at full size: 0.604–0.613 per layer (with the gate and
  the 0.5–0.6 diagonal attention).
- **α₂ = β₂** as in both of the paper's settings; the paper's magnitudes (0.4, 0.2) do not transfer, because our VO
  magnitude is fixed by matching the baseline's step-0 statistics (§7).

## 7. Scale constants: matching the baseline's step-0 statistics

- **QK:** the per-coordinate scale of q and k is the baseline's (s = 0.64; §4). (a₁, b₁) = (0.9014, 0.4330) fix the
  structure; their scale is irrelevant (normalized).
- **VO, the problem:** the baseline's attention at init is diffuse (diagonal 0.027, entropy 4.25 nats on the check
  batch), so its output is a context average with a small RMS; the mimetic attention is concentrated (diagonal 0.70–0.77,
  entropy 1.6), and the −I parts of the 4 heads per group add coherently. At the baseline's weight scales
  (v_scale = o_scale = 1) the gated attention output õ (o_proj's input) is 3.59× and the sublayer output 5.48× the
  baseline's (geometric means over the 7 layers; per layer 3.57–3.63 and 5.44–5.54).
- **VO, the constants:** v_scale = 1/3.59 → **0.28** (õ, whose RMS sets o_proj's gradient, as in the baseline) and
  o_scale = 3.59/5.48 → **0.66** (sublayer output RMS as in the baseline; predicted ratios 1.006 and 1.012). Measured on
  the check batch itself: the first 8 sequences of step 0 (8 × 4,096 tokens), seed 0, full size, CPU fp32, forward only
  (DeltaNet by the naive reference recurrence).
- **(α₂, β₂) = (0.7071, 0.7071)**, the paper's ratio. With these constants each attention layer's step-0 output has
  the baseline's RMS (≈ 0.0077) and a cosine of ≈ −0.61 with the layer's own (normalized) input.

## 8. Step-0 statistics, and the finding: the −I half cannot meet the gradient check at the baseline's variance

**Tiny scale (CPU, `tests/test_mimetic_init.py`, d 128, 8 layers, GQA 4:1 with 2 groups, D 32, 4 × 256 real tokens):**

| Arm | loss | Δ loss | global grad norm | Δ |
|---|---|---|---|---|
| baseline | 10.81621 | | 1.02164 | |
| raw construction (v_scale = o_scale = 1) | 10.83667 | +0.19% | 1.07664 | +5.4% |
| screen constants (v 0.28, o 0.66) | 10.82128 | +0.05% | 0.88851 | −13.0% |

Not informative for the full-size check: at D = 32 the self-logit gap is √32 · b₁ = 2.4 (6.9 at D = 256), so the tiny
attention is far less concentrated, the full-size v_scale undershoots õ, and o_proj (2 of the 8 tiny layers are
attention layers) carries 21% of the squared gradient norm (0.7% at full size). `scripts/s2_step0_check.py --tiny`
(8 × 256 tokens, same shapes): loss +0.04%, grad norm −14.1%, init check ok.

**Full size (CPU, fp32, seed 0; forward + backward on one 2,048-token training window, 3 documents; DeltaNet by the
naive recurrence in checkpointed chunks; ≈ 100 s per arm).** Window 0 = the first 2,048 tokens of step-0 sequence 0:

| Arm (overrides of `model.mimetic_attn`) | Δ loss | Δ global grad norm | final residual RMS |
|---|---|---|---|
| baseline | (10.99372) | (31.022) | (0.1823) |
| raw construction, v_scale = o_scale = 1 | −0.07% | **+134%** | −43% |
| **screen constants** (α₂ = β₂, v 0.27, o 0.66) | +0.004% | **+14.6%** | −11.9% |
| QK only: β₂ = 0, α₂ = 1, v 0.27, o 1.0 | +0.004% | −1.7% | 0.0% |
| weak −I: β₂ = 0.025, α₂ = 1, v 0.27, o 1.0 | +0.006% | −1.0% | −0.6% |
| full VO structure at 3% of the variance-matched size: v 0.27, o 0.02 | +0.002% | −0.4% | −0.9% |
| full VO structure at 10% of the matched size: v 0.28, o 0.066 | +0.003% | +0.6% | −1.8% |
| full VO structure at 5% of the matched size: v 0.28, o 0.033 | +0.003% | −0.07% | −1.2% |

Window 5 = the sixth 2,048-token window of the stream (second half of step-0 sequence 2), with the committed v_scale:

| Arm | Δ loss | Δ global grad norm | final residual RMS |
|---|---|---|---|
| baseline | (11.01205) | (31.389) | (0.1820) |
| **screen constants** (α₂ = β₂, v 0.28, o 0.66) | −0.011% | **+15.6%** | −12.2% |
| QK only: β₂ = 0, α₂ = 1, v 0.28, o 1.0 | −0.14% | −1.1% | +0.1% |
| weak −I: β₂ = 0.025, α₂ = 1, v 0.28, o 1.0 | −0.14% | −0.4% | −0.6% |
| full VO structure at 10% of the matched size: v 0.28, o 0.066 | −0.11% | +0.7% | −1.8% |
| full VO structure at 5% of the matched size: v 0.28, o 0.033 | −0.12% | −0.04% | −1.2% |

**The mechanism.** The baseline's attention output is random relative to the residual stream x, so it grows ‖x‖ at
second order (‖x + out‖² = ‖x‖² + ‖out‖²). A −I-aligned output shrinks it at first order: ‖x + out‖² ≈ ‖x‖² −
2c‖x‖‖out‖ with c ≈ 0.6. At step 0 the residual stream is small (RMS 0.071 after layer 4, 0.18 after layer 28: the
embedding std is 0.02), so at the baseline's output size (0.0077) the residual RMS falls behind the baseline's by 5.6%
after layer 4, 7.2% after layer 8, 9.4% after layer 16 and 11.9% after layer 28 (window 0). Every sublayer's gradient
passes through the following RMSNorms, whose Jacobian scales as 1/RMS, so the MLP, DeltaNet and embedding gradients
all rise by 14–17% (per-group ratios 1.14–1.17; these groups carry 99% of the squared global norm, mostly the MLPs).
The loss does not move (+0.004%): the final norm removes the scale. This is T&K's own reading of the −I term
(Eqs. 10–13: X(I − β), LayerScale-like damping of the residual); in our pre-norm model with a small residual stream it
is a large relative change.

**Consequence.** At the baseline's per-layer output variance, W_V W_O ∝ −I cannot meet the 2% gradient-norm check, for
any split between v_scale and o_scale (the shrink depends only on the −I output's size relative to the residual). The
check bounds the −I part's size to about a tenth of the baseline's attention output (α₂ = β₂ at o_scale ≲ 0.07: +0.6%
and +0.7% at 0.066 on the two windows, about +15% at 0.66), or to β₂/α₂ ≈ 0.03 at the baseline's variance. The QK half
meets the check at the baseline's variance with VO left random (−1.7%, −1.1%; the residual stream is unchanged).

## 9. Options for the owner (S2 is not cleared to launch with the committed constants)

The screen config holds the construction as specified (option A). Each option is a change of `model.mimetic_attn` in
`configs/train/headstart/s2_mimetic.yaml`, or the same overrides as positional arguments of `scripts/s2_step0_check.py`
(e.g. `... s2_step0_check.py model.mimetic_attn.alpha2=1.0 model.mimetic_attn.beta2=0.0 model.mimetic_attn.o_scale=1.0`).
The GPU check runs once per option (each run builds both arms; a few minutes each).

| | Option | `mimetic_attn` | step-0 grad (CPU est.) | per-layer output variance | −I in W_V W_O |
|---|---|---|---|---|---|
| A | as specified (committed) | α₂ = β₂, v 0.28, o 0.66 | +14.6%, +15.6% (fails) | baseline's | full (cos 0.61) |
| B | QK only (T&K's "init only W_Q, W_K" row) | β₂ = 0, α₂ = 1, v 0.28, o 1.0 | −1.7%, −1.1% | baseline's | none |
| C | weak −I | β₂ = 0.025, α₂ = 1, v 0.28, o 1.0 | −1.0%, −0.4% | baseline's | nominal (cos ≈ 0.03) |
| D | full structure, small | α₂ = β₂, v 0.28, o 0.033–0.066 | −0.07%, −0.04% (0.033); +0.6%, +0.7% (0.066) | 0.25–1% of baseline's | full, 5–10% magnitude |
| E | A, with the gradient criterion waived for the VO half | as A | +15% | baseline's | full |

(Step-0 gradient columns: CPU fp32 estimates on windows 0 and 5 of §8; B and C on window 0 used v 0.27.)

- **B** is the cleanest variant that honours the check. In the paper's ablation (ViT-Ti, CIFAR-10) QK alone carried
  about half of the full init's gain (89.17 vs 91.38, default ≈ 86–86.7) and VO alone little (87.23).
- **D** keeps the paper's structure at 5–10% of the baseline's output size: the attention layers start nearly silent
  (sublayer output RMS ≈ 0.0004–0.0008 against 0.0077).
- **E:** the step-0 gradient is clipped in both arms (the baseline's step-1 norm on the full batch is 4.93 against
  `grad_clip` 1.0), so +15% changes the clip factor of the first updates, not their size. The residual damping is the
  intended mechanism of the −I term, not a numerical accident. It is the owner's call whether the 2% rule was meant to
  exclude it.
- **My recommendation:** B for the screen, if the 2% rule stands; A/E if the owner wants the paper's full construction
  tested and accepts the damping.

## 10. Implementation and tests

- **Config:** `MimeticAttnConfig(enabled=False, alpha1=0.9014, beta1=0.4330, alpha2=0.7071, beta2=0.7071,
  v_scale=1.0, o_scale=1.0)` as `ModelConfig.mimetic_attn`; the screen sets v_scale 0.28, o_scale 0.66.
- **Init path:** `TCELM.__init__` calls `TCELM._init_mimetic_attn` right after `init_weights(init_seed)`, only when
  enabled and an init seed is given (checkpoint and export loading pass `init_seed=None` and are unaffected). It uses
  its own generator, `init_seed + 4_000_003` (MTP + 1_000_003, E2 MLP + 2_000_003, context register + 3_000_003), so
  every other tensor, including the gate half of `q_proj`, is bit-identical to the baseline's (tested).
- **Architecture, checkpoints, exports:** unchanged (initialization only; the HF export stays `hf_complete: true`).
- **Tests** (`tests/test_mimetic_init.py`, CPU, 6 tests, under a minute): off = bit-identical and the init code never runs;
  on = only the attention q (query half), k, v, o change; deterministic in the seed; QK structure (orthonormal shared
  keys, M = M P_g, corr(M, I) = b₁√(D/d), self-cosine b₁, query scale as the baseline's); VO structure (P′_g M = M,
  corr(M, −I) = −b₂√(D/d), the head-summed composite negatively aligned, scales = v_scale, o_scale × the baseline's);
  tiny step-0 statistics.
- **Step-0 check:** `scripts/s2_step0_check.py` builds both arms (seed 0), runs the first 8 sequences of step 0 through
  the trainer's data path with the trainer's numerics (bf16 autocast, fp32 weights, micro-batches of 4, eager), and
  reports loss, global and per-group gradient norms (query and gate halves separately), per-layer diagonal attention,
  entropy and output RMS, and an init check. Exit 0 iff loss and global gradient norm are within 2% and the init check
  holds.

## 11. Assumptions and choices I was unsure of

- **The paper's printed Eqs. 3–7** have swapped labels and a missing square root (§1); the construction does not use
  their SVD, so this does not matter beyond the reading of the targets.
- **Transfer of β₁ through ρ** (diagonal-to-noise ratio) rather than through the raw constants, the self-logit or the
  attention on the diagonal. The paper's two settings agree on ρ (6.7, 6.9) but not on the raw constants, and the raw
  constants are meaningless under QK-norm. The resulting diagonal attention (0.5–0.8 at step 0) is my judgement of
  "between untrained and identity"; a different transfer would move b₁.
- **Random key subspaces instead of the SVD's top singular subspace** (§3); and the two groups' subspaces are made
  orthogonal (one joint QR), a choice without a counterpart in the paper.
- **Identity on all 256 dims including the 64 RoPE dims** (§5).
- **The VO target per head pair, projected on the group's value space,** with α₂ = β₂ per pair. The 4 heads of a group
  then add their −I parts coherently (cos 0.63 for the summed composite; the paper's full-rank value is 0.71, the GQA
  cap 0.71).
- **The gate** is left at its default (§3, §6); no compensation for σ̄ = 0.5.
- **Determinism:** the orthonormal bases come from a float64 LAPACK QR, cast to float32. The init is bit-reproducible
  for a given seed per architecture, as the baseline's (D-035); a LAPACK difference would have to cross a float32
  rounding boundary to show, which I expect in at most a handful of the 7.3M entries.
- **The step-0 estimates are CPU fp32 on one or two 2,048-token windows**, not the 8 × 4,096 bf16 batch of the GPU check;
  the variance calibration (§7) is on the check batch (forward only). Option B's −1.7% is close enough to the 2% edge
  that the GPU number matters (−1.7% and −1.1% on the two windows).

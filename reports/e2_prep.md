# E2 preparation: Spark smoke tests (S5)

> **SMOKE TEST, NOT FOR COMPARISON.** These are engineering checks of the E2 code on the production model:
> - 150 steps at a quarter of the production batch, on the Spark
> - the source layer 22 is a stand-in, not the E2 choice
>
> Nothing here says whether future-state prediction helps. Per robustness rule 6, no Spark training run is compared
> with H100 baselines.

Task: `docs/TASK_E1_addons_E2_prep.md` §4.5. Decisions: D-041 (components), D-043 (compile fix). Configs:
`configs/train/e2/smoke_{baseline,mh_self,mh_ema}.yaml`.

## 1. Setup

**Model and data:**
- Production model (476.7M parameters), `configs/train/baseline.yaml`
- Init loaded from the x86 `s0_init` export (`train.init_from`, strict key check)
- Real data, the same order as the baseline

**Batch and platform:**
- Global batch 64 × 4,096 tokens (micro-batch 4 × 16 accumulation steps), `torch.compile` on
- Platform: DGX Spark (GB10), under `scripts/memguard.sh` (20 GiB kept free)

**Variants:**

| Run | Aux loss | Target |
|---|---|---|
| baseline | none | — |
| `mh_self` | multi-horizon future-state loss, h ∈ {1, 2, 4, 8, 16} | self-target |
| `mh_ema` | same | EMA teacher, decay 0.999 |

- Future-state loss settings: projection k = 256 with L2 normalization, predictor width 1,024 from the final hidden
  state, VICReg weights 0.04 / 0.04.
- λ cap 0.1 with a 50-step warmup (the screen uses 500).
- Monitor every 50 steps (the screen uses 250); diagnostics every 50 steps.

**Commits:** baseline `f8ab198`; `mh_self` `fe5bfee` plus the then-uncommitted D-043 fix (committed as `50b17c1`);
`mh_ema` `50b17c1`.

## 2. Checks (TASK §4.5)

| Check | Result |
|---|---|
| No NaN / Inf | **pass**: all 3 runs reach 150 steps; final loss 4.928 / 4.946 / 4.974 (baseline / self / EMA) |
| λ schedule applies as intended | **pass**: coefficient 0.002 at step 1, rising linearly to 0.1 at step 50, then constant |
| Masks are active | **pass**: share of positions whose t+h lies in the same document is 0.999 (h = 1) down to 0.978 (h = 16); every pair crossing a document boundary is excluded (unit test `test_masks_no_pair_crosses_a_document`) |
| Monitor runs within budget | **pass**: 9–12 s per call on the Spark (field fit, collapse alarms, 5 heads × 10-step JVP/VJP power iteration on 512 positions). At the screen's interval of 250 steps that is ≈ 0.15% of step time on the Spark, and less on the H100 |
| EMA teacher state in checkpoints | **pass**: `extra.pt` holds the aux heads and the teacher (295 tensors); the teacher is outside the optimizer (unit test) |
| Baseline unchanged with E2 off | **pass**: bit-identity test (T10 extension) |

**Bugs found and fixed on the way:**
1. **Compiled aux runs failed at the first diagnostic step (D-043).**
   - The aux gradient dashboard calls `autograd.grad(retain_graph=True)`, which compiled backward functions with
     donated buffers refuse.
   - The first pre-check ran without compile and missed it; the H100 screen would have failed the same way.
   - Fix: donated buffers off for compiled runs with aux losses. Baseline runs are unchanged.
2. **The monitor's smoothness probe built an autograd graph to the head parameters.**
   - It also called `.float()` in place on the live module.
   - Fix: it now differentiates with respect to the input only, through `functional_call` on detached parameters
     (`f2a29e9`).
   - New test: the exact spectral norm of a linear head is recovered.

## 3. Overhead and memory

**Throughput** comes from an interleaved benchmark:
- 5 runs of 30 steps in the order base, EMA, self, base, EMA
- monitor and diagnostics off
- median tokens/s over steps 6–30

The smoke runs' own tokens/s are confounded by desktop load on the shared GB10 (Firefox at ~90% CPU from ~11:30),
which is why the benchmark interleaves its runs. The two baseline runs differ by 2.2%; overheads use their mean.

| Variant | Added params | Train FLOPs/token (accounting) | vs baseline | Tokens/s (Spark, benchmark) | Time per token vs baseline | Peak alloc / reserved (benchmark) | Peak alloc / reserved (150-step smoke, with diagnostics) |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 3.293 G | — | 7,992 / 8,172 | — | 32.5 / 33.3 GB | 34.3 / 35.5 GB |
| `mh_self` | 6,822,144 | 3.334 G | +1.24% | 7,974 | **+1.3%** | 32.7 / 33.3 GB | 34.5 / 43.2 GB |
| `mh_ema` | 6,822,144 (+ teacher, not trained) | 4.004 G | +21.6% | 6,473 / 6,475 | **+24.8%** | 34.1 / 34.8 GB | 35.9 / 44.6 GB |

- The EMA teacher is an FP32 copy of the embedding and layers 1–22 plus the projection, run forward without
  gradients on every micro-batch. It costs ≈ 1.6 GB of memory and ≈ 25% of wall time. The measured time ratio (1.25)
  is a little above the FLOP ratio (1.22); the small difference was not investigated.
- The higher *reserved* memory in the smoke runs comes from the diagnostic steps: donated buffers are off and
  `retain_graph` is used there. Allocated memory barely changes.
- **Iso-FLOP multiplier for the E2 screen** (`docs/prereg/E2_screen.md` §5, rule 5): M = max(1.33, the measured FLOP
  ratio 1.22) = **1.33**.
- **H100 cost update for the screen:** the EMA run (run 5) costs ≈ 1.25 × (5.75 + 1.5) + 0.5 ≈ 9.6 GPU-h, not 7.75.
  Runs 1–5 come to ≈ 41 GPU-h, ≈ 50 with run 6.

## 4. Monitor and loss behaviour (smoke test, reported for engineering only)

| | Step 50 | Step 100 | Step 150 |
|---|---|---|---|
| projected-state erank (of 256), self / EMA | 173 / 174 | 217 / 222 | 245 / 244 |
| participation ratio, self / EMA | 50 / 52 | 112 / 127 | 190 / 188 |
| anisotropy (mean cross-document cosine), self / EMA | 0.19 / 0.16 | 0.09 / 0.08 | 0.05 / 0.04 |
| learned-field ρ (whitened), self / EMA | 0.68 / 0.68 | 0.67 / 0.62 | 0.65 / 0.47 |
| predictor smoothness, h1 / h16 (self) | 2.3 / 2.4 | 6.2 / 8.9 | 6.8 / 17.5 |
| aux / CE gradient-norm ratio at the shared parameters, self / EMA | 0.0014 / 0.0010 | 0.0053 / 0.0036 | 0.0033 / 0.0046 |

- **No collapse:** erank and PR rise and anisotropy falls, as expected for a learned projection with a VICReg
  variance term. The variance hinge falls from 0.90 to 0.04–0.07.
- **Aux loss** (mean of 1 − cos over horizons):
  - self-target: falls to 0.36 at step 25, then rises to 0.83 as its moving targets change faster than the predictor
    learns
  - EMA: falls steadily, 0.88 → 0.69
  - At 150 steps neither says anything about later training.
- **Learned field:**
  - The top |λ| exceeds 1 early (heads not yet trained). Its ρ of 0.5–0.7 is at the level of untrained operators
    (cf. `s0_init` ρ(A₁) ≈ 0.68 in X3).
  - The h16 head's smoothness grows fastest (17.5 at step 150); worth watching in the screen.

**Point for the E2 recommendation: the aux gradient is small at λ = 0.1.**
- At the shared backbone parameters, the future-state gradient is 0.1–0.5% of the CE gradient over steps 50–150.
- If the ratio stays this small on the H100, λ = 0.1 may barely move the backbone. A null screen would then say more
  about λ than about future-state prediction.
- The screen logs this ratio every 50 steps (diagnostic steps), so it will be visible early.
- The pre-registration fixes λ = 0.1. Changing it, or adding a ratio-based λ, needs an amendment to
  `docs/prereg/E2_screen.md` **before launch**. It is flagged here for the owner and the planning agent, not
  changed.

## 5. Artifacts

**Logs:**
- runs: `runs/e2_smoke/e2_smoke_{baseline,mh_self,mh_ema}/metrics.jsonl`, `env_step000000.json` (accounting,
  provenance)
- queue logs: `runs/_spark_queue/s5_*.log`; failed first attempts: `s5_smoke_mh_*.failed1.log`

**Disk:** each run directory holds the final checkpoint the trainer always writes, 5.4–6.9 GB per run and ≈ 62 GB
for all 10 under `runs/e2_smoke/` (smoke runs, pre-checks, benchmark). They are not needed for anything else.
Deleting them needs the owner's approval (robustness rule 10).

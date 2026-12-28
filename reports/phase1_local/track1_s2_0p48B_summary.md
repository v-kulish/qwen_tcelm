# Phase 1 Experiment 1 — Track 1 `S2` Soft-Staging on `0.48B` (`2.0B → 2.5B` WSD Decay)

- **Branch / Commit:** `phase1-adaptive-compression`
- **Preregistration:** [`docs/prereg/phase1_local_spark.md`](../../docs/prereg/phase1_local_spark.md) §2
- **Starting checkpoint:** `runs/baseline_s0/checkpoints/step_001907/model.pt` (`2.00B` tokens; `optim.pt` stripped under `D-092`)
- **Schedule:** 477 identical data steps (`step 1908..2384`, `0.500B` tokens), fresh AdamW (`peak_lr=4e-3`, `wd=0.1`, `beta1=0.9`, `beta2=0.95`), 25-step linear re-warmup (`1908..1932`) + `1-sqrt` decay (`1933..2384`).
- **M14 Reload Fidelity:** All three new exports passed (`logit_cos_mean >= 0.999996`, `pass: true`):
  - `p1_s2_ctrl_d2p5B`: `reload_p1_s2_ctrl_d2p5B.json`
  - `p1_s2_freeze_d2p5B`: `reload_p1_s2_freeze_d2p5B.json`
  - `p1_s2_freeze_lin_d2p5B`: `reload_p1_s2_freeze_lin_d2p5B.json` (`tcelm_extra.safetensors` `StageAdapter`, `cos_mean = 0.99999654`)

---

## 1. Training Efficiency & Memory (477 Decay Steps on DGX Spark)

| Model | Frozen Layers | Boundary Adapter | Wall Time | Mean tok/s (steady) | Speedup vs Ctrl | Peak Alloc VRAM | VRAM Δ |
|---|---|---|---:|---:|---:|---:|---:|
| `baseline_s0_d2p5B` | None (intact optim) | None | — | — | — | — | — |
| `p1_s2_ctrl_d2p5B` | None (fresh AdamW) | None | `12.69 h` | `11,424` | `0.00%` | `34.27 GB` | `0.00%` |
| `p1_s2_freeze_d2p5B` | `layers.0..5` (`6/28 = 21.4%`) | None | **`11.01 h`** | **`13,277`** | **`+16.22%`** (`+16.10%` all) | **`28.73 GB`** | **`-16.17%`** |
| `p1_s2_freeze_lin_d2p5B` | `layers.0..5` (`6/28 = 21.4%`) | L6 residual `x + W_a RMSNorm(x)` (`+1.05M`) | `11.06 h` | `13,214` | **`+15.67%`** (`+15.52%` all) | `28.84 GB` | **`-15.84%`** |

---

## 2. Full-25M-Token Exact-Bytes `docval`, Copy Strata, KV Lookup & `val_long_4k`

All `docval` scores use exact ByteLevel UTF-8 bytes (`SmolLM2Tokenizer.token_bytes(legacy=False)`) over the complete validation sets (`~25M` tokens per split; `6,208` 4k windows on `val_long`; 64 prompts per synthetic KV length).

| Metric | `baseline_s0_d2p5B` (intact optim) | `p1_s2_ctrl_d2p5B` (fresh AdamW) | `p1_s2_freeze_d2p5B` (hard freeze) | `p1_s2_freeze_lin_d2p5B` (freeze + L6 lin) | `Freeze − Ctrl` | `Freeze+Lin − Ctrl` |
|---|---:|---:|---:|---:|---:|---:|
| `val_fwe` all (bpb ↓) | `0.86899` | `0.86905` | `0.87113` | `0.87105` | `+0.00208` | **`+0.00200`** |
| `val_cosmo` all (bpb ↓) | `0.51357` | `0.51364` | `0.51531` | `0.51525` | `+0.00167` | **`+0.00161`** |
| `val_web_raw` all (bpb ↓) | `0.91933` | `0.91938` | `0.92157` | `0.92149` | `+0.00218` | **`+0.00211`** |
| **3-Split Mean Δ (bpb ↓)** | **`-0.00007`** | `0.00000` | **`+0.00198`** | **`+0.00191`** | **`+0.00198`** | **`+0.00191`** |
| `val_fwe` `copy>128` (bpb ↓) | `0.21708` | `0.21723` | `0.21754` | `0.21763` | `+0.00031` | `+0.00041` |
| `val_fwe` `noncopy` (bpb ↓) | `0.89671` | `0.89677` | `0.89892` | `0.89884` | `+0.00215` | `+0.00207` |
| `val_web_raw` `copy>128` (bpb ↓) | `0.21174` | `0.21182` | `0.21226` | `0.21243` | `+0.00044` | `+0.00062` |
| `val_long_4k` mean loss (nats ↓) | `3.33261` | `3.33304` | `3.34446` | `3.34431` | `+0.01143` | `+0.01127` |
| `kv_lookup ctx~1024` NLL ↓ / EM ↑ | `0.4437` / `64.1%` | `0.4493` / `62.5%` | `0.4361` / **`65.6%`** | **`0.4330`** / `64.1%` | **`-0.0132`** | **`-0.0163`** |
| `kv_lookup ctx~3800` NLL ↓ / tok ↑ | `0.9961` / `46.2%` | `1.0118` / `46.4%` | `0.9840` / **`47.3%`** | **`0.9827`** / **`47.3%`** | **`-0.0278`** | **`-0.0291`** |
| 4k prefill latency (ms ↓) | `167.89` | `167.84` | **`167.71`** | `169.69` | `-0.08%` | `+1.10%` |

---

## 3. Preregistered Verdicts (§2.2) & Key Takeaways

1. **Zero-Confound Optimizer Audit (§2.2.3) — CLEAN PASS:** `p1_s2_ctrl_d2p5B` (fresh AdamW + 25-step re-warmup) trails native intact-optim `baseline_s0_d2p5B` by only **`+0.00007 bpb`** mean across all three 25M-token splits (`+0.00006` `val_fwe`, `+0.00008` `val_cosmo`, `+0.00006` `val_web_raw`, `+0.00043 nats` on `val_long_4k`).
2. **`S2` Soft-Staging Efficiency/Quality Bar (§2.2.1) — PASS:** Both frozen arms exceed the `>= 12%` speedup bar (**`+16.1%` / `+15.5%`** wall-clock throughput and **`-16.2%` / `-15.8%`** peak VRAM) while holding 3-split mean bpb degradation inside **`<= +0.0020 bpb`** (`+0.00198` for hard freeze; **`+0.00191`** and `val_fwe = +0.00200` for freeze+adapter).
3. **`P0.3` Linear Boundary Adapter Bar (§2.2.2) — NOT CONFIRMED AT FULL COOLDOWN:** Despite `stage_adapter.proj.weight` learning a substantial residual transform (`||W_a||_F = 26.04`, singular values `[0.0002, 0.4732, 4.4780]`), it recovers only **`-0.00008 bpb`** on `val_fwe` (`-0.00007` mean across 3 splits) — well below the preregistered `>= 0.0010 bpb` bar — while adding `+1.1%` 4k prefill latency. Thus the `~0.002 bpb` cooldown cost of hard-freezing bottom 21.4% layers reflects nonlinear representation refinement rather than a linear coordinate mismatch.
4. **Copy & Associative Retrieval Finding:** Freezing bottom 6/28 layers leaves verbatim long-range copy circuits (`copy>128`) virtually unaffected (`+0.00031`–`+0.00044 bpb`) and **improves** synthetic KV-lookup NLL at both `1k` (`-0.013` to `-0.016 nats`) and `3.8k` (`-0.028` to `-0.029 nats`) contexts even relative to native intact-optim `baseline_s0_d2p5B`.
5. **Decision for Tier C & NAISS:** Track 1 `S2` (plain hard-freeze of bottom ~21–25% layers — simpler, zero inference overhead, faster) advances to the zero-confound intact-`optim.pt` `110M` confirmation in Tier C and remains an approved NAISS Hopper ablation.

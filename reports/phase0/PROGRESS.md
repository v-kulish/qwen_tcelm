# Phase 0 Autonomous Execution — Complete Final Dashboard

- **Completed:** 2026-12-24 10:15 CET
- **Host:** `spark-e63b` (NVIDIA GB10, 121 GiB unified RAM, `566 GB` free disk, **`0` H100 / cloud GPU-hours spent**)
- **Final Status:** **7 OF 7 PHASE 0 EXPERIMENTS (`P0.1`–`P0.7`) + 7-FIGURE SYNTHESIS REPORT COMPLETE!**
- **Master Deliverables:**
  - Full Synthesis Report (Markdown): [PHASE0_REPORT.md](file:///home/dianegative/qwen_tcelm/reports/phase0/PHASE0_REPORT.md)
  - Full Self-Contained Interactive Report (HTML, 7 embedded figures): [PHASE0_REPORT.html](file:///home/dianegative/qwen_tcelm/reports/phase0/PHASE0_REPORT.html)
  - Publication Figures (`220 DPI PNG`): [reports/phase0/figs/](file:///home/dianegative/qwen_tcelm/reports/phase0/figs/)

## Phase 0 Final Status Board

| Experiment | Target | Status | Gate / Headline Finding | Report |
|---|---|---|---|---|
| **Prep** | Multi-genre dev/test splits (`en_parl`, `sv_parl`, `web25`, `long_pg19`) | **DONE** | Exact UTF-8 bytes + causal copy5 masks verified | [manifest.json](file:///home/dianegative/qwen_tcelm/analysis_cache/phase0/datasets/manifest.json) |
| **P0.6 (LZ-0)** | Causal local-dict headroom & stability audit (4 configs × 4 corpora) | **DONE** | **`GO` (`LZ-Pre`)** — `n4_c2_M512`: `11.1%–19.6%` savings, `59–63%` copy5 overlap, `0.0%` avalanche (`600/600` prefix-consistent) | [p06_lz0_audit.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p06_lz0_audit.md) |
| **P0.1** | Prelude 9B 36-block full/attn/mlp skips + 258 sink-head ablation | **DONE** | Sink `mean=+0.0378` (`2.69×` < rand), `mask_pos0=+0.0559` (`5.45×` > rand = zeroing head); `b24–b35` MLPs dominate `5.5×–34.1×` over vestigial late attn | [p01_block_sink_skip_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p01_block_sink_skip_post-anneal.md) |
| **P0.2** | Prelude 9B 4k sliding-window scan (`W=128/2048`, pure/sinks/open32) | **DONE** | **LOCKED `[15, 23]`** (`b18` peak `+3.80 mbpb`, `b21` induction engine `+20.8 mbpb` copy); `b30–b32` show **27×–36×** naive SWA sink artifact | [p02_sliding_window_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p02_sliding_window_post-anneal.md) |
| **P0.3** | Cross-checkpoint splicing (`stable_2.6T` & `pre` → `post-anneal`) | **DONE** | Procrustes fails everywhere (anisotropic drift); **Ridge Linear collapses `pre→post k=8` 5.7× to `+0.0324`** (`< +0.0375` decay gap) & **`2.6T→post k=18` 70× to `+0.0571`** | [p03_checkpoint_splice_prelude9b.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p03_checkpoint_splice_prelude9b.md) |
| **P0.4** | Held middle (`hold_full` vs `hold_attn_only` vs `shift_avg` + recal) | **DONE** | **LOCKED `TC-H3 = chunk4_attn_plus_pertoken_mlps`** — `K=4` `hold_attn_only=+0.0899` vs `hold_full=+2.0811` (**23.2× smaller** zs, **10.6×** dev-recal) | [p04_held_middle_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p04_held_middle_post-anneal.md) |
| **P0.7** | Internal latent-compressor zoo at `b_lo=15` (8 models × 4 NTT/SNCM axes) | **DONE** | **`KILL` frozen `TC-S1` → Promote Option C-i `TC-C1`** — `C0_Cont` (`+0.368`) beats all discrete `3.8×–6.4×`; `C4_OMP_Signed` wins 4/5 discrete axes (`+1.390`, `0.0%` neg wt, `RSA=0.371`) but fails util (`0.21 < 0.50`); `H14` dissociation confirmed | [p07_latent_zoo_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p07_latent_zoo_post-anneal.md) |
| **P0.5** | Matched recurrent/hybrid/dense probes (8 models `0.48B–9B`) + `H9` | **DONE** | **`H9` FALSIFIED (45/45 `P64` pairs):** Causal EMA `m_t` beats both `S_t` & `S_t q_t` (max `P64=-0.0029`, `R4=+0.0106`), while `S_t` alone beats `z_t`; exact-tok 7B `Olmo-Hybrid` beats `Olmo-3` overall (`0.753` vs `0.768`) & ties `copy_long` (`0.314` vs `0.312`); `Mamba2-2.7B` exposes pure-SSM `copy_long` deficit (`0.336`) | [p05_matched_recurrent.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p05_matched_recurrent.md) |

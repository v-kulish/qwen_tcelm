# P0.7 — Internal Latent-Compressor Zoo on Prelude 9B (NTT + SNCM 4-Axis Benchmark, `fixture_smoke`)

- **Layer `b_lo`:** `13` | **Chunk `K`:** `4` | **Latent `d_c`:** `64` | **Baseline bpb:** `3.84069` | **Runtime:** 5.4s
- **Preregistered Gate Verdict for `TC-S1` (Option C-ii):** **`KILL`** (RFSQ beats VQ fallback: `True`)
- **H14 Dissociation:** Spearman(`rel_mse`, `Δbpb`) = `-0.548`, Spearman(`rel_mse`, `Pop RSA`) = `-0.786`

| Compressor | Bits/Chunk (Comp×) | Axis 1: Rel-MSE | Axis 2: Flip@0.1σ / Ret | Util / NegWt% / MaxCos | Axis 3: Pop RSA / Next-R² | Axis 4: Prelude Δbpb (95% CI) | Copy>128 Δbpb |
|---|---:|---:|---:|---|---:|---:|---:|
| `C0_Cont` | 1024 (1×) | 0.7498 | ret 0.990 | — / — / — | 0.584 / 0.131 | **+0.00120** [-0.00123, +0.00434] | +0.0000 |
| `C1_SIGReg_Curv` | 1024 (1×) | 0.7825 | ret 0.990 | — / — / — | 0.572 / 0.117 | **+0.00170** [-0.00102, +0.00499] | +0.0000 |
| `C2_RFSQ` | 40 (26×) | 0.9474 | flip 0.266 | 0.34 / — / — | 0.458 / -0.078 | **+0.00105** [-0.00251, +0.00557] | +0.0000 |
| `C3_VQ_EMA` | 11 (93×) | 0.9984 | flip 0.036 | 0.01 / — / — | 0.475 / -0.422 | **+0.00107** [-0.00267, +0.00552] | +0.0000 |
| `C3b_RVQ4_EMA` | 44 (23×) | 0.9115 | flip 0.021 | 0.05 / — / — | 0.487 / -0.184 | **+0.00114** [-0.00212, +0.00518] | +0.0000 |
| `C4_OMP_Signed` | 76 (14×) | 0.8781 | flip 0.138 | 0.14 / 0.00% / 0.600 | 0.513 / -0.027 | **+0.00134** [-0.00162, +0.00489] | +0.0000 |
| `C4a_OMP_Unsigned` | 76 (14×) | 0.9009 | flip 0.151 | 0.16 / 44.99% / 0.600 | 0.461 / 0.015 | **+0.00171** [-0.00131, +0.00545] | +0.0000 |
| `C4b_OMP_NoCap` | 76 (14×) | 0.9155 | flip 0.146 | 0.11 / 0.00% / 0.947 | 0.487 / -0.084 | **+0.00155** [-0.00162, +0.00558] | +0.0000 |

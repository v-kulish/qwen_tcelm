# P0.7 — Internal Latent-Compressor Zoo on Prelude 9B (NTT + SNCM 4-Axis Benchmark, `post-anneal`)

- **Layer `b_lo`:** `15` | **Chunk `K`:** `4` | **Latent `d_c`:** `1024` | **Baseline bpb:** `0.62912` | **Runtime:** 523.3s
- **Preregistered Gate Verdict for `TC-S1` (Option C-ii):** **`KILL`** (RFSQ beats VQ fallback: `False`)
- **H14 Dissociation:** Spearman(`rel_mse`, `Δbpb`) = `+0.810`, Spearman(`rel_mse`, `Pop RSA`) = `-0.690`

| Compressor | Bits/Chunk (Comp×) | Axis 1: Rel-MSE | Axis 2: Flip@0.1σ / Ret | Util / NegWt% / MaxCos | Axis 3: Pop RSA / Next-R² | Axis 4: Prelude Δbpb (95% CI) | Copy>128 Δbpb |
|---|---:|---:|---:|---|---:|---:|---:|
| `C0_Cont` | 16384 (1×) | 0.1270 | ret 0.990 | — / — / — | 0.329 / 0.007 | **+0.36842** [+0.33175, +0.40479] | +0.6120 |
| `C1_SIGReg_Curv` | 16384 (1×) | 0.2063 | ret 0.990 | — / — / — | 0.238 / 0.005 | **+0.44496** [+0.40400, +0.48711] | +0.7047 |
| `C2_RFSQ` | 40 (411×) | 0.2881 | flip 0.025 | 0.15 / — / — | 0.224 / -0.004 | **+2.36202** [+2.22357, +2.52311] | +3.7611 |
| `C3_VQ_EMA` | 11 (1490×) | 0.2955 | flip 0.053 | 0.56 / — / — | 0.265 / -0.016 | **+1.91402** [+1.84711, +1.98456] | +2.9837 |
| `C3b_RVQ4_EMA` | 44 (372×) | 0.2125 | flip 0.054 | 0.82 / — / — | 0.265 / -0.003 | **+1.69065** [+1.62638, +1.75890] | +2.7990 |
| `C4_OMP_Signed` | 76 (216×) | 0.1733 | flip 0.024 | 0.21 / 0.00% / 0.600 | 0.371 / -0.016 | **+1.39009** [+1.33265, +1.45007] | +2.3440 |
| `C4a_OMP_Unsigned` | 76 (216×) | 0.1709 | flip 0.026 | 0.21 / 57.84% / 0.600 | 0.396 / -0.014 | **+1.39123** [+1.33382, +1.44895] | +2.3328 |
| `C4b_OMP_NoCap` | 76 (216×) | 0.1815 | flip 0.026 | 0.20 / 0.00% / 0.885 | 0.369 / -0.027 | **+1.40564** [+1.34701, +1.46856] | +2.2333 |

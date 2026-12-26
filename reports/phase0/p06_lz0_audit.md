# P0.6 (LZ-0) — Causal Local-Dictionary Headroom & Stability Audit

- **Timestamp:** 2026-12-24T04:38:41+0100 | **Runtime:** 45.3s (CPU-only)
- **Unit tests:** roundtrip=75, prefix-consistency=600 (0 fails), causality=75 (0 fails)
- **Overall Preregistered Gate Verdict for Track 3B (`LZ-Pre`):** **GO**

## Gate Summary Across Candidate Configs

| Config | `fwe_4k` Sav% | `swe_4k` Sav% | `pg19_32k` Sav% | `py_4k` Sav% | `fwe` Copy5 Ovlp% | `py` Copy5 Ovlp% | Max Avalanche% | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `n4_c2_M256` | 10.21% | 13.87% | 7.38% | 15.75% | 52.1% | 50.0% | 2.0% | **GO** |
| `n4_c2_M512` | 11.07% | 16.96% | 11.61% | 19.58% | 59.3% | 63.4% | 0.0% | **GO** |
| `n4_c3_M256` | 7.86% | 12.96% | 11.37% | 14.10% | 47.6% | 51.1% | 2.0% | **GO** |
| `n3_c2_M256` | 10.06% | 14.22% | 7.92% | 16.21% | 56.9% | 55.3% | 0.0% | **GO** |

## Perturbation Locality (1-Token Prefix Edit)

| Config | Corpus | Flips `[p,p+16)` | Flips `[p+16,p+128)` | Flips `>=p+128` | Mean Far Flip% | p95 Far Flip% | Avalanche (>5%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `n4_c2_M256` | `val_fwe_clean_4k` | 0.10 | 0.08 | 0.34 | 0.04% | 0.37% | 0.0% |
| `n4_c2_M256` | `val_long_pg19_4k` | 0.16 | 0.08 | 0.54 | 0.02% | 0.08% | 0.0% |
| `n4_c2_M256` | `swe_llm_val_4k` | 0.80 | 0.34 | 1.62 | 0.14% | 0.78% | 0.0% |
| `n4_c2_M256` | `python_code_4k` | 0.38 | 0.32 | 1.00 | 0.17% | 0.50% | 2.0% |
| `n4_c2_M512` | `val_fwe_clean_4k` | 0.10 | 0.08 | 0.12 | 0.03% | 0.24% | 0.0% |
| `n4_c2_M512` | `val_long_pg19_4k` | 0.16 | 0.02 | 0.24 | 0.01% | 0.05% | 0.0% |
| `n4_c2_M512` | `swe_llm_val_4k` | 0.76 | 0.32 | 0.96 | 0.08% | 0.30% | 0.0% |
| `n4_c2_M512` | `python_code_4k` | 0.40 | 0.20 | 0.50 | 0.06% | 0.28% | 0.0% |
| `n4_c3_M256` | `val_fwe_clean_4k` | 0.08 | 0.00 | 0.18 | 0.04% | 0.07% | 0.0% |
| `n4_c3_M256` | `val_long_pg19_4k` | 0.12 | 0.04 | 0.20 | 0.01% | 0.04% | 0.0% |
| `n4_c3_M256` | `swe_llm_val_4k` | 0.50 | 0.12 | 0.72 | 0.31% | 0.17% | 2.0% |
| `n4_c3_M256` | `python_code_4k` | 0.30 | 0.14 | 0.84 | 0.13% | 0.44% | 0.0% |
| `n3_c2_M256` | `val_fwe_clean_4k` | 0.10 | 0.04 | 0.20 | 0.04% | 0.30% | 0.0% |
| `n3_c2_M256` | `val_long_pg19_4k` | 0.14 | 0.02 | 0.28 | 0.01% | 0.04% | 0.0% |
| `n3_c2_M256` | `swe_llm_val_4k` | 0.74 | 0.40 | 0.44 | 0.04% | 0.22% | 0.0% |
| `n3_c2_M256` | `python_code_4k` | 0.30 | 0.24 | 0.30 | 0.05% | 0.15% | 0.0% |

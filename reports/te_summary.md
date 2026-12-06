# Token-equivalent (TE) readout: running summary

Descriptive only (dated prereg amendments of 2026-12-04 20:15); verdicts follow the single-seed policy (D-057).
TE > 1 = the arm reaches its loss with fewer tokens than the baseline. Trunk columns: `val_fwe_small`; decayed:
per-document bpb, % = tokens saved (+) or lost (−); * = extrapolated below the 2.5B baseline.

| Arm | Trunk TE @500 | @1,000 | @1,500 | @1,907 | Decayed `val_fwe_clean` | Decayed `val_web_raw` | Trunk shape |
|---|---|---|---|---|---|---|---|
| h1_run3 | 0.961 | 0.967 | 0.967 | 0.956 | 0.944 (-6%)* | 0.941 (-6%)* | below the band at every point, flat (TE 0.961 at step 500 → 0.956 at 1,907): cost |
| h2_run4 | 0.990 | 0.988 | 0.989 | 0.990 | 0.984 (-2%)* | 0.982 (-2%)* | ends below the band, flat (TE 0.990 at step 500 → 0.990 at 1,907): cost |
| h3_r2a | 0.990 | 0.994 | 0.996 | 0.998 | 0.987 (-1%)* | 0.985 (-2%)* | inside the band, falling (TE 1.008 at step 250 → 0.998 at 1,907): no clear effect at trunk resolution |
| h4_a1 | 0.955 | 0.999 | 1.003 | 0.999 | 1.004 (+0%) | 1.005 (+0%) | inside the band, rising (TE 0.955 at step 500 → 0.999 at 1,907): no clear effect at trunk resolution |
| h6_a2 | 0.983 | 0.970 | 0.968 | 0.965 | 0.958 (-4%)* | 0.958 (-4%)* | ends below the band, falling (TE 0.983 at step 500 → 0.965 at 1,907): cost |
| hs_s1 | 0.991 | 0.979 | — | — | — | — | ends below the band, falling (TE 0.991 at step 500 → 0.979 at 1,000): cost |
| hs_s2 | 1.004 | 1.003 | — | — | — | — | inside the band, flat (TE 1.004 at step 500 → 1.003 at 1,000): no clear effect at trunk resolution |

## Head-start screens (decision: TE on `val_fwe_small` at step 1,000 > 1.019)

| Screen | TE @1,000 | Seeds' leave-one-out band @1,000 | Decision |
|---|---|---|---|
| hs_s1 | 0.979 | [0.990, 1.019] | does not qualify |
| hs_s2 | 1.003 | [0.990, 1.019] | does not qualify |

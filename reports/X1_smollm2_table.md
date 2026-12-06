# X1 (reduced): SmolLM2-135M and -360M across training

| Model | stage | training tokens | RoPE θ / positions | μ_doc share | lookahead gain, e, k = 1 | mean influence distance, ood | id |
|---|---|---|---|---|---|---|---|
| SmolLM2-135M step-240000 | intermediate, stable | 252B | 1e4 / 2,048 | 0.189 [0.186, 0.192] | 0.0189 [0.0183, 0.0196] | 5.40 [4.14, 7.28] | 19.06 [4.17, 43.25] |
| SmolLM2-360M step-160000 | intermediate, stable | 252B | 1e4 / 2,048 | 0.199 [0.195, 0.202] | 0.0215 [0.0209, 0.0223] | 17.85 [7.60, 28.85] | 7.59 [5.37, 11.27] |
| SmolLM2-135M step-480000 | intermediate, stable | 503B | 1e4 / 2,048 | 0.190 [0.187, 0.194] | 0.0189 [0.0183, 0.0196] | 4.73 [3.47, 6.48] | 6.24 [4.37, 8.97] |
| SmolLM2-360M step-320000 | intermediate, stable | 503B | 1e4 / 2,048 | 0.194 [0.190, 0.197] | 0.0209 [0.0203, 0.0216] | 16.21 [8.15, 26.00] | 8.48 [5.80, 12.83] |
| SmolLM2-135M step-960000 | intermediate, stable | 1.01T | 1e4 / 2,048 | 0.191 [0.188, 0.194] | 0.0188 [0.0182, 0.0195] | 7.12 [3.75, 11.65] | 5.70 [3.88, 8.35] |
| SmolLM2-360M step-640000 | intermediate, stable | 1.01T | 1e4 / 2,048 | 0.194 [0.191, 0.197] | 0.0207 [0.0201, 0.0214] | 16.07 [9.80, 24.87] | 9.57 [6.36, 15.01] |
| SmolLM2-135M step-1440000 | intermediate, stable | 1.51T | 1e4 / 2,048 | 0.187 [0.184, 0.190] | 0.0186 [0.0179, 0.0192] | 6.67 [4.29, 9.42] | 7.22 [3.96, 12.56] |
| SmolLM2-135M step-1920000 | intermediate, decay (inferred) | 2.01T | 1e4 / 2,048 | 0.202 [0.199, 0.206] | 0.0178 [0.0172, 0.0184] | 5.89 [3.42, 9.44] | 5.78 [3.76, 9.00] |
| SmolLM2-360M step-1280000 | intermediate, stable | 2.01T | 1e4 / 2,048 | 0.194 [0.191, 0.197] | 0.0207 [0.0199, 0.0215] | 13.23 [7.86, 20.37] | 8.41 [5.96, 11.89] |
| SmolLM2-360M step-1920000 | intermediate, stable | 3.02T | 1e4 / 2,048 | 0.186 [0.183, 0.189] | 0.0205 [0.0197, 0.0213] | 13.75 [8.68, 20.14] | 10.55 [7.19, 15.01] |
| SmolLM2-360M step-2560000 | intermediate, decay (inferred) | 4.03T | 1e4 / 2,048 | 0.218 [0.214, 0.222] | 0.0192 [0.0184, 0.0200] | 9.10 [5.73, 14.34] | 9.50 [5.55, 16.67] |
| SmolLM2-135M final (N10; N7 intervals from the reduced re-run) | final, after the long-context stage | 2.00T | 1e5 / 8,192 | 0.211 [0.207, 0.215] | 0.0175 [0.0169, 0.0182] | 5.21 [3.56, 7.46] | 6.42 [4.03, 10.40] |
| SmolLM2-360M final (N10; N7 intervals from the reduced re-run) | final, after the long-context stage | 4.00T | 1e5 / 8,192 | 0.225 [0.221, 0.229] | 0.0187 [0.0180, 0.0195] | 10.76 [6.97, 15.88] | 8.72 [5.55, 13.85] |
| SmolLM2-1.7B final (N10) | final, after the long-context stage | 11.00T | 1.3e5 / 8,192 | 0.242 | 0.0199 | 14.44 [9.22, 21.63] | 10.45 [6.57, 17.31] |
probe_ood unless marked; last layer; 95% document-bootstrap intervals in brackets. Rows in order of training tokens: the intermediate checkpoints of both series (same regime) at equal token counts sit next to each other; the finals follow (after the long-context stage, so not on the same footing). N10's finals have no per-document N7 values; their N7 intervals come from the reduced re-runs (smollm2_135m@final, smollm2_360m@final) where those exist. LR phase: the 20% WSD decay is inferred, not published.

Paired differences (later / larger − earlier / smaller; 95% paired document bootstrap):


**Within each series (same regime: intermediate vs intermediate)**

| Comparison | μ_doc share | lookahead gain | influence distance ood | id | note |
|---|---|---|---|---|---|
| smollm2_360m@step-320000 - smollm2_360m@step-160000 | -0.005 [-0.006, -0.004] | -0.0006 [-0.0008, -0.0005] | -1.64 [-8.86, 5.06] | 0.89 [-0.67, 2.83] |  |
| smollm2_360m@step-640000 - smollm2_360m@step-160000 | -0.005 [-0.005, -0.004] | -0.0008 [-0.0010, -0.0007] | -1.78 [-11.82, 7.73] | 1.98 [-0.51, 5.52] |  |
| smollm2_360m@step-1280000 - smollm2_360m@step-160000 | -0.004 [-0.005, -0.004] | -0.0008 [-0.0011, -0.0006] | -4.62 [-16.15, 6.08] | 0.82 [-1.42, 2.72] |  |
| smollm2_360m@step-1920000 - smollm2_360m@step-160000 | -0.012 [-0.013, -0.011] | -0.0010 [-0.0013, -0.0007] | -4.10 [-13.51, 4.29] | 2.95 [0.11, 6.22] |  |
| smollm2_360m@step-2560000 - smollm2_360m@step-160000 | 0.019 [0.018, 0.021] | -0.0024 [-0.0028, -0.0020] | -8.75 [-18.55, 0.04] | 1.91 [-1.58, 7.52] |  |
| smollm2_135m@step-480000 - smollm2_135m@step-240000 | 0.002 [0.001, 0.002] | 0.0001 [-0.0001, 0.0002] | -0.67 [-1.33, -0.02] | -12.82 [-36.57, 1.79] |  |
| smollm2_135m@step-960000 - smollm2_135m@step-240000 | 0.003 [0.002, 0.003] | -0.0000 [-0.0002, 0.0001] | 1.72 [-0.89, 4.97] | -13.36 [-36.69, 0.87] |  |
| smollm2_135m@step-1440000 - smollm2_135m@step-240000 | -0.002 [-0.003, -0.001] | -0.0003 [-0.0005, -0.0002] | 1.27 [-0.18, 2.75] | -11.84 [-36.47, 5.50] |  |
| smollm2_135m@step-1920000 - smollm2_135m@step-240000 | 0.013 [0.012, 0.014] | -0.0011 [-0.0013, -0.0009] | 0.49 [-2.12, 3.28] | -13.28 [-36.84, 1.83] |  |

**Size at equal training tokens (same regime: intermediate vs intermediate)**

| Comparison | μ_doc share | lookahead gain | influence distance ood | id | note |
|---|---|---|---|---|---|
| smollm2_360m@step-160000 - smollm2_135m@step-240000 (size at 252B) | 0.010 [0.009, 0.011] | 0.0027 [0.0025, 0.0029] | 12.46 [2.77, 23.46] | -11.46 [-34.74, 3.95] |  |
| smollm2_360m@step-320000 - smollm2_135m@step-480000 (size at 503B) | 0.003 [0.002, 0.004] | 0.0020 [0.0018, 0.0022] | 11.48 [4.07, 20.46] | 2.25 [0.55, 4.97] |  |
| smollm2_360m@step-640000 - smollm2_135m@step-960000 (size at 1.01T) | 0.003 [0.001, 0.004] | 0.0019 [0.0017, 0.0021] | 8.96 [3.75, 17.77] | 3.87 [0.76, 8.17] |  |
| smollm2_360m@step-1280000 - smollm2_135m@step-1920000 (size at 2.01T) | -0.008 [-0.009, -0.007] | 0.0029 [0.0027, 0.0032] | 7.34 [3.65, 12.13] | 2.63 [0.58, 4.94] | LR phase differs: 135M decay (inferred), 360M stable |

**Across the long-context stage (final release − the series' last branch; not a pure token effect)**

| Comparison | μ_doc share | lookahead gain | influence distance ood | id | note |
|---|---|---|---|---|---|
| final 360M - smollm2_360m@step-2560000 (long-context stage) | 0.007 [0.006, 0.008] | -0.0004 [-0.0006, -0.0003] | 1.66 [-1.11, 4.02] | -0.79 [-3.60, 0.99] |  |
| final 135M - smollm2_135m@step-1920000 (long-context stage) | 0.009 [0.008, 0.010] | -0.0003 [-0.0003, -0.0002] | -0.68 [-2.13, 0.84] | 0.64 [-0.13, 1.72] |  |

**Finals by size (both after the long-context stage; mixes size, tokens and that stage)**

| Comparison | μ_doc share | lookahead gain | influence distance ood | id | note |
|---|---|---|---|---|---|
| final 360M - final 135M (size) | 0.014 [0.012, 0.015] | 0.0012 [0.0007, 0.0017] | 5.55 [2.20, 10.43] | 2.30 [0.63, 4.69] |  |
| final 1.7B - final 360M (size) | – | – | 3.68 [-0.40, 9.40] | 1.73 [-2.77, 7.64] |  |

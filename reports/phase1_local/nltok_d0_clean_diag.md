# `NL2b-U` (`allow_d0 = True`) Clean Gating CPU Diagnostic Report (Fix N1)

- **Date:** 2026-12-30 (DGX Spark CPU sweep, `scripts/phase1/diag_nltok_d0_clean_cpu.py`, `V = 32,767`, `40 MB` disjoint SV+EN train, `20 MB` n-gram fit, `16 MB` locked `val_sv` + `val_en`, all 512 minimal pairs, UD SV+EN).
- **Code Fix Audited:** In `src/tcelm/nltok/codec.py` (`_train_joint_elastic_stage2`), when `allow_d0 = True` and `min_pmi > 0.0`, enforce **both** total `pmi >= min_pmi` **and** gapped-only `split_pmi = log2((split_c * N) / (ca * cb * W)) >= min_split_pmi` (defaulting to `min_pmi`), preventing adjacent-only pairs/contractions from sneaking in on `c_0` PMI and blocking high-frequency chance stopword pairs (`' the' [_] ' of'`, `' to' [_] ' the'`).

---

## 1. Full Comparison Table (`V = 32,767`, `allow_d0 = True`)

| Arm (`V_init`, `min_pmi`, `min_split_frac`, `max_H`) | `El#` | `B/tok` | `g0` SV / EN | `H1+gap` | `KN+gap` | `gap_bpb` | `d0%` | `≥90% d0` | `Shr%` | `d0` bit share | `has_the_of` | `EN-PC` Good/Bad | `UD` SV-DD / EN-PV | `RT / OOB / Wall` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `b1mw_32k_late` *(baseline)* | `0` | `4.8424` | `4.97 / 4.41` | `2.5802` | `2.0986` | `0.0000` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `False` | `0 / 0` | `0.0% / 0%` | `0 / 0 / 0.0` |
| `nl2bu_old_p0_s05` *(old `110M` config)* | `2,185` | `4.9074` | `5.02 / 4.45` | `2.5718` | `2.1301` | `0.0166` | `46.8%` | `16.8%` | `66.9%` | `42.1%` | **`True`** | `22 / 30` | `9.8% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_pmi2p0_s25` (`16k`, `2.0`, `0.25`) | `1,341` | `4.8849` | `4.99 / 4.42` | `2.5695` | `2.1195` | `0.0093` | `21.5%` | `2.6%` | `48.6%` | `23.9%` | **`True`** | `22 / 30` | `9.8% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_pmi2p0_s35` (`16k`, `2.0`, `0.35`) | `1,173` | `4.8827` | `4.98 / 4.43` | `2.5701` | `2.1194` | `0.0089` | `15.5%` | `1.5%` | `40.4%` | `15.4%` | **`True`** | `22 / 30` | `8.9% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_pmi2p5_s35` (`16k`, `2.5`, `0.35`) | `1,110` | `4.8733` | `4.97 / 4.41` | `2.5692` | `2.1133` | `0.0054` | `17.5%` | `1.7%` | `38.0%` | `20.7%` | `False` | `26 / 1` | `6.5% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_pmi2p5_s35_h1p5` (`max_H=1.5` — *too strict*) | `867` | `4.8538` | `4.96 / 4.40` | `2.5725` | `2.1111` | `0.0013` | `12.7%` | `2.2%` | `22.6%` | `21.7%` | `False` | `4 / 0` | `0.0% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_pmi2p5_s50` (`16k`, `2.5`, `0.50`) | `974` | `4.8708` | `4.97 / 4.41` | `2.5695` | `2.1124` | `0.0044` | `6.9%` | `0.8%` | `27.3%` | `2.7%` | `False` | `26 / 1` | `7.3% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_pmi3p0_s35` (`16k`, `3.0`, `0.35`) | `1,071` | `4.8696` | `4.97 / 4.41` | `2.5692` | `2.1117` | `0.0048` | `16.3%` | `1.6%` | `35.6%` | `19.7%` | `False` | `26 / 1` | `7.3% / 11%` | `0 / 0 / 0.0` |
| `nl2bu_v20k_pmi2p25_s45` (`20k`, `2.25`, `0.45`) | `819` | `4.8901` | `4.99 / 4.44` | `2.5684` | `2.1105` | `0.0050` | `7.5%` | `0.8%` | `32.2%` | `4.4%` | `False`* | `28 / 1` | `8.9% / 11%` | `0 / 0 / 0.0` |
| **`nl2bu_v20k_pmi2p5_s45`** (`20k`, `2.5`, `0.45`) | `806` | **`4.8891`** | **`4.98 / 4.44`** | **`2.5685`** | **`2.1090`** | **`0.0043`** | `7.7%` | **`0.8%`** | `31.4%` | `4.4%` | **`False`** | **`28 / 1`** | `7.3% / 11%` | **`0 / 0 / 0.0`** |
| **`nl2bu_v20k_pmi2p5_s50`** (`20k`, `2.5`, `0.50`) | `788` | **`4.8886`** | **`4.99 / 4.44`** | **`2.5685`** | **`2.1089`** | **`0.0042`** | **`6.5%`** | **`0.7%`** | `29.5%` | **`2.2%`** | **`False`** | **`28 / 1`** | `7.3% / 11%` | **`0 / 0 / 0.0`** |

*\*Note: `pmi = 2.25` killed `' the' [_] ' of'`, but still admitted `' the' [_] ' of the'` (`6,645 bits` #2 cost rule). Raising to **`min_pmi = 2.5`** eliminated BOTH `' the' [_] ' of'` AND `' the' [_] ' of the'` cleanly!*

---

## 2. Diagnostic Verdict — All Old & New Problems Resolved

1. **Old Problem #1 (`' the' [_] ' of'` / stopword pollution & `EN-PC` hijacks):** Fully eliminated at **`min_pmi = 2.5`** (`EN-PC bad_hijack: 30 → 1`, where the 1 remaining hit is genuine `' both| and'`; `gap_bpb: 0.0166 → 0.0042`, **`4.0×` reduction**; `KN+gap: 2.1301 → 2.1089`, **`-0.0212 bpb` improvement**).
2. **Old Problem #2 (Adjacent-merge cannibalization & `g0` regression):** Eliminated at **`min_split_frac = 0.45–0.50`** + **`V_init = 60%`** (`19,660` at `32k`): `d0%` dropped **`46.8% → 6.5%–7.7%`**, `≥90% d=0` rules dropped **`16.8% → 0.7%–0.8%`**, `d0` bit share dropped **`42.1% → 2.2%–4.4%`**, contractions dropped to **0** (all 3 flagged `'` rules are genuine single-quote pairs `' '|'`!), and continuous `g0` clauses now **beat `B1-MW`** on both SV (`4.99 vs 4.97`) and EN (`4.44 vs 4.41`)!
3. **New Problem Caught & Avoided (`max_gap_entropy = 1.5`):** Capping `max_gap_entropy <= 1.5` pruned genuine variable-width parentheses/quotes/correlatives (`(`...`)` has natural entropy `~1.98 bits` at `W = 4`), dropping `EN-PC` good hits from `28 → 4` and `UD SV-DD` to `0%`. Keeping **`max_gap_entropy = None`** preserves all balanced delimiters (`56/56`), correlatives (`both...and`, `neither...nor`, `between...and`, `mellan...och`), and Swedish/English morphology (`har...at`, `har...it`, `kan...as`, `was...by`, `UD SV-DD 7.3%`, `UD EN-PV 11.1%`).
4. **Hard Correctness:** `0` round-trip failures across `p ∈ {0.0, 0.05, 0.50}`, `0` OOB gaps, `0.0%` clause-wall leaks, `100%` of top-cost rules are genuine syntactic/structural frames (`' (|)'`, `' "|"'`, `' (|),'`, `' “|”'`, `' mellan| och'`, `' between| and'`).
5. **Recommended Clean `NL2b-U` (`allow_d0 = True`) Recipe:**
   `v_base_override = 0.60 * V` (`19,660` at `32k`; `29,491` at `49k`), `allow_d0 = True`, **`min_pmi = 2.5`**, **`min_split_frac = 0.45–0.50`** (`0.50` cleanest at `2.2%` `d0` bit share; `0.45` keeps slightly higher `Shr% = 31.4%`), `max_gap_entropy = None`, `ban_punct_pairs = True`, `scope_mode = "punct_clause"`.

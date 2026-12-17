# Reports index (TCELM, December 2026)

**Start here:** `TCELM_results_2026-12.md`, the consolidated results of the intervention program. It is final, and §7
covers the closing and the backlog. Every non-trivial decision is in `../DECISIONS.md` (D-001 onward). The standing
rules for agents are in `../docs/agent_checklist.md`.

## Decision records and plans

| Record | Where |
|---|---|
| Decision log (owner and planning-agent answers, deviations, incidents) | `../DECISIONS.md` |
| Preregistrations, each amended only by dated amendments | `../docs/prereg/`: `E2_screen.md`, `E2_round2.md`, `A_track.md`, `headstart_screens.md`, `E4.md`, `E7.md`, `EJ_conservative_dynamics.md`, `R1.md` |
| Task briefs and roadmaps | `../docs/TASK_*.md`, `../docs/E2_design_decisions_2026-12-03.md` |
| Planning handouts, in time order | `handout_2026-12-04_pm.md`, `handout_2026-12-04_eve.md`, `handout_2026-12-05.md`, `handout_2026-12-05_eve.md`, `handout_2026-12-06.md`, `handout_2026-12-06_pm.md`, `handout_2026-12-06_eve.md` (closing) |
| Early status and digest | `status_2026-12-02.md`, `digest_2026-12-04.md` (+ `digest_figs/`) |

## Baseline (E0) and systems

| Topic | Report | Data |
|---|---|---|
| Recipe, noise floor, G0 | `E0_baseline.md`, `E0_tables.md` | `E0_stats.json`, `baseline_s<k>/`, `eval/s<k>/`, `p6/` |
| LR sweep | `lr_sweep.md` | `lr_sweep/` |
| Throughput and kernels | `systems.md` | `bench_p1_*.json` |
| Smoke tests, acceptance tests | `smoke.md` | `smoke/`, `test_results.jsonl` |
| Contamination | in `E0_baseline.md` §2 | `ngram_overlap*.json`, `tokenizer_checks.json` |

## Descriptive analyses of the baseline

| Topic | Report | Data |
|---|---|---|
| Representation geometry, G1, add-ons X1–X5 | `E1_geometry.md`, `E1_tables.md` | `E1_metrics.json`, `E1_probe_sets.json`, `E1_figs/` |
| Two timescales, opening, influence, cross-model (N7–N10) | `A1_two_timescale.md` | `A1_metrics.json`, `A1_x5_summary.json` |
| Baseline dynamics (EJ) | `EJ_baseline_verdict.md` | |
| SmolLM2 across training (X1) | `X1_note.md`, `X1_smollm2_table.md` | `X1_smollm2_metrics.json`, `figures/` |
| Contextual displacement (E4, G4 fails) | `E4_displacement.md` | `E4_metrics.json` |
| E5 pre-checks (S-e) | `E5_precheck_Se.md` | `E5_precheck_Se.json` |
| HS-12 pre-check | `hs12/hs12_precheck.md` | `hs12/` |
| Energy reranking (E7, G6 fails) | `E7_phaseA_data.md`, `E7_phaseA_examples.md`, `E7_phaseB.md` | `E7_metrics.json`, `E7_phaseA_metrics.json` |
| R1 blind study (parked) | prereg `../docs/prereg/R1.md` | `r1/`, `R1_*.json`, `R1_truth_manifest.sha256` (the truth itself is sealed, not in git) |

## Interventions

| Line | Reports | Run records |
|---|---|---|
| E2 design and preparation | `E2_design_questions_2026-12-03.md`, `e2_prep.md` | `e2_lambda_calibration/`, `e2_alarm_calibration.json` |
| E2 screen (H1–H3) | `E2_final.md` | `e2/`, `e2_screen/`, `h1_run3/`, `h2_run4/`, `h3_r2a/`, `eval/e2/` |
| A-track (H4, H6; H5 not run) | `h4_a1/h4_note.md`, `h6_a2/h6_note.md`, `a_track/capacity_note.md`, `a_track/capacity_checks.md` | `a_track/`, `eval/a_track/` |
| Head-start screens (S1, S2) | `headstart/notes.md`, `headstart/fingerprints.md` | `headstart/`, `hs_s1/`, `hs_s2/` |
| Token-equivalent readout, all arms | `te_summary.md` | per-arm `te_readout.json` |

## Operations

| Topic | Where |
|---|---|
| Cloud runs, fetches, export checks before deletions | `ops/`, `cloud/` |
| Agent checklist and standing rules | `../docs/agent_checklist.md` |

The swe_llm models trained in this repository after the TCELM program are recorded on the `swe` branch:
`reports/swe/`, `reports/handout_2026-12-07_swe.md`, `docs/methods_for_swe_llm.md`, `docs/prereg/swe_stage1.md`.

Interim results across all lines (TCELM, swe_llm, the Prelude runs): `../INTERIM_RESULTS.md`.

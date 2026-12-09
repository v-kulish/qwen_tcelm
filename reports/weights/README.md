# Weight-spectrum audit: tool and environment

- **Wrapper:** `src/tcelm/analysis/weight_spectra.py` (tag `weight-spectra-v1`), additive; nothing else imports it.
- **Environment:** `~/envs/tcelm_ww` on the Spark, a separate venv (not the shared training venv): `weightwatcher==0.7.7`
  with its dependencies (numpy 2.5.5, scipy 1.18.1, powerlaw 2.0.0, pandas 3.1.2, scikit-learn 1.10.0, safetensors
  0.8.0); no torch. Run with `PYTHONPATH=~/qwen_tcelm/src ~/envs/tcelm_ww/bin/python -m tcelm.analysis.weight_spectra`.
- **One fit path:** eigenvalues of WᵀW (W oriented N ≥ M, float64 from float32 weights, not normalized), the permuted
  twin (numpy `default_rng(0)`, one generator in matrix order), then WeightWatcher's own `apply_mp_fit(random=True)`
  (traps) and `apply_powerlaw` (α) with the parameters `analyze()` builds from its defaults (`randomize=True`, no
  plots): power law, `fix_fingers=None`, xmin by its KS search, its default `pl_package`, `rescale=True`.
- **Inputs:** an export directory / `.safetensors` file, or precomputed eigenvalues (`--esd x.npz`, keys `<name>` and
  `<name>__rand`, with `x_meta.json` giving `N`, `M`, `shape` per key: the Prelude study's layout).
- **Check:** on swe A s0's decayed export, the wrapper and WeightWatcher's own `analyze()` (its safetensors reader
  needs torch, borrowed read-only from the shared venv for that check only) agree on α to 1.7e-13 for all 175
  matrices both analyze, and on the trap counts (0 everywhere). `analyze()` also fits the 42 DeltaNet gate
  projections (M = 8), which the wrapper skips.

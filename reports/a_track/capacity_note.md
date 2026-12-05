# Note: capacity checks C-1 and C-2, results (2026-12-05, 23:15)

The full tables are in `reports/a_track/capacity_checks.md`, built by `scripts/capacity_report.py`. The rules are the
A-track amendment of 2026-12-05 20:51, committed before any run.

**Agent checks:**
- Both readouts were recomputed independently from the raw per-model outputs, with the same result.
- One layer cost was recomputed from the per-document arrays and matches to the last digit.
- The numerical identity condition costs exactly 0 in every run.

**Data:** 500 documents per set, 2,048 tokens each (head level: 200 per set). The median CI half-width of a
layer-level cost is 0.0006 bpb.

## C-1 (does H4's register free attention capacity?): **MIXED**

Layer-level mean-ablation cost (bpb) at the four layers the register could relieve:

| Layer | H4 `fwe_clean` | Seeds [min, max] | H4 `web_raw` | Seeds [min, max] | Reading |
|---|---|---|---|---|---|
| 16 | **0.0256** | [0.0158, 0.0233] | **0.0314** | [0.0198, 0.0291] | above every seed: H4 relies **more** on layer 16 |
| 20 | **0.0117** | [0.0128, 0.0267] | **0.0123** | [0.0128, 0.0286] | below every seed: H4 relies **less** on layer 20 |
| 24 | 0.0122 | [0.0072, 0.0151] | 0.0116 | [0.0065, 0.0146] | within |
| 28 | 0.0021 | [0.0016, 0.0021] | 0.0015 | [0.0011, 0.0018] | within |

- **Rule:** "freed" needs ≥ 2 of these layers below every seed on both sets; H4 has 1 (layer 20). "Not freed" needs
  all 4 within the range; H4 has 2. So the readout is **mixed**, and the planner decides with H6.
- **Head level** (H4 against seed 0, shared init; paired):
  - at layer 16, every head is costlier in H4 (0 of 8 lower on `fwe_clean`, 1 of 8 on `web_raw`);
  - at layer 20, 7 of 8 heads are cheaper on `fwe_clean` (5 of 8 on `web_raw`);
  - the other layers show no consistent direction.
- **Reading (descriptive):** the pattern looks like a **shift** of attention work from layer 20 to layer 16, not freed
  capacity. Layer 16 is the first attention layer after the register's write at layer 15's input.
  - That fits layer 16 reading the register's output.
  - It also fits H4's slightly raised layer-16/20 far-attention mass and its raised layer-24 document share.
  - Five seeds give the range, and layer-level costs vary between seeds by up to ×2 (layer 20: 0.0128–0.0267).

## C-2 (which attention layers mostly average?): **no averaging layer**

Averaging share = 1 − (best causal-average substitution cost / mean-ablation cost):

| Layer | s0 2.5B `fwe` / `web` | s0 10B `fwe` / `web` | H4 `fwe` / `web` | Best variant |
|---|---|---|---|---|
| 4 | 0.69 / 0.56 | 0.53 / 0.26 | 0.74 / 0.68 | uniform or EMA 16 |
| 8 | 0.48 / 0.38 | 0.46 / 0.39 | 0.49 / 0.39 | EMA 16 |
| 12 | **−0.44 / −0.67** | **−0.44 / −0.71** | **−0.59 / −0.95** | EMA 16 |
| 16 | −0.02 / −0.04 | −0.08 / −0.11 | −0.03 / −0.06 | uniform |
| 20 | 0.13 / 0.08 | 0.12 / 0.05 | 0.11 / 0.09 | uniform or EMA 16 |
| 24 | 0.37 / 0.29 | 0.44 / 0.36 | 0.42 / 0.36 | uniform |
| 28 | 0.48 / 0.61 | 0.72 / 0.80 | 0.39 / 0.54 | any (ablation is cheap: 0.0015–0.004 bpb) |

- **Rule:** no layer reaches 0.75 for both `s0_2.5B_d` and `s0_10B_d` on both sets, so there is no averaging layer.
  - The closest are layer 28 (cheap to remove anyway) and layer 4 at 2.5B.
- **Anti-averaging layers:** at layers **12** and **16**, averaging costs more than removing the layer: −0.4 to −0.95
  at layer 12, ≈ 0 to −0.1 at 16. Whatever those layers compute is not an average, and an average injects something
  harmful.
- **Best variants are short:** the uniform average or a 16-token EMA, never the 256-token EMA. Where attention is
  replaceable at all, it behaves like a short-range average, not a long-context one.
- The two scales agree (2.5B and 10B): the shares move by ≤ 0.3, mostly at layers 4 and 28.

## For the next-round options (amendment, "use of the outcome")

- **Mixed:** reported, and the planner decides with H6's results.
- **No averaging layer:** the "register in, averaging attention out" swap has no layer to target at this scale.
- **Add-on after H6:** C-1's layer-level ablation on H6, with the same rules and documents.

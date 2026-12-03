# P6 budget checkpoint (TASK add-ons §1.2), posted 2026-12-03 ~04:50 CET

Trigger: seed 1's 5B evaluation finished at 04:36:52 CET. Seed 2's trunk resumed at 04:36:54 and its resume check
passed.

## GPU-hours (1 × H100, `tcelm-a`)

- **Used: 27.1 h** of the 65 GPU-h cap. The VM has run continuously since the P6 boot at 2026-12-02 01:29 CET; the
  queue-reorder SIGTERM at 19:17 was not a VM stop.
- **Remaining under the cap: 37.9 h.**

Projection, from the measured durations of seed 1's blocks:

| Job | Estimate (h) |
|---|---|
| s2: trunk 1,907 → 3,815 | 5.9 |
| s2: 5B branch | 3.0 |
| s2: eval | 0.45 |

- s2's 5B eval finishes ≈ **13:55 CET Thu**, at ≈ 36.5 VM-h.
- The decision window for s3/s4 runs until then. If the owner stops the queue, the VM stops after s2's 5B eval
  (≈ 36.5 GPU-h in total).

## s3 + s4 (2.5B only)

| | Trunk | Branch | Eval | Total |
|---|---|---|---|---|
| s3 | 343 → 1,907: 4.85 h | 1.5 h | 0.45 h | 6.8 h |
| s4 | 0 → 1,907: 5.8 h | 1.5 h | 0.45 h | 7.75 h |
| **s3 + s4** | | | | **≈ 14.5 GPU-h** (≤ $44 at the $3/GPU-h cap) |

- Wall-clock: s3 done ≈ 20:45 CET Thu, s4 done ≈ 04:30 CET Fri.
- P6 total with s3/s4 ≈ 51 GPU-h, leaving ≈ 14 h under the cap.

## 3-seed noise floor at 2.5B (seeds 0, 1, 2; per-document bits per byte, H100)

| Set | Mean | SD (ddof 1) [95% CI] | Range (width) |
|---|---|---|---|
| `val_fwe_clean` | 0.87728 | 0.00049 [0.00026, 0.0031] | 0.87672–0.87759 (0.00088) |
| `val_web_raw` | 0.91843 | 0.00068 [0.00035, 0.0043] | 0.91765–0.91887 (0.00121) |

- **At 5B, with 2 seeds so far:**
  - `val_fwe_clean`: 0.8407 / 0.8403
  - `val_web_raw`: 0.8820 / 0.8813
- **G0(c) preview:** the 5B SD needs to stay below ≈ 0.0070 bpb (25% of seed 0's 5B → 10B gain). With 2 seeds it is
  0.0003.

## What s3/s4 buy

| | n = 3 | n = 5 |
|---|---|---|
| E2 promotion threshold, `val_fwe_clean` | max(2 SD, range) = 0.0010 bpb | 2 SD (≈ 0.0010 at today's SD) |
| E2 promotion threshold, `val_web_raw` | 0.0014 bpb | ≈ 0.0014 |
| Upper end of the SD's 95% CI | 6.3× the SD | 2.9× the SD |
| G1(b) at 2.5B | 3 seed pairs | 10 seed pairs |

- The thresholds barely change. The gain is a much tighter estimate of the SD and the full 10-pair G1(b) at 2.5B.

The actual spot price is not recorded: the CLI does not expose billing. The dollar figures are upper bounds at the
$3/GPU-h cap.

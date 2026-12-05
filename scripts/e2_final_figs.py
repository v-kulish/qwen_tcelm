"""Figures for reports/E2_final.md: TE curves of the three E2 arms (with the seed band) and cost vs realized dose.
  .venv/bin/python scripts/e2_final_figs.py  -> reports/figures/E2_te_curves.png, reports/figures/E2_dose_cost.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as FS  # noqa: E402

ARMS = [("h1_run3", "H1: run 3, future state, λ_ref"), ("h2_run4", "H2: run 4, future state, λ_ref/4"),
        ("h3_r2a", "H3: R2-A, controller (capped)")]
# trunk mean realized dose (backbone, global batch of 256 sequences, lambda included; monitor steps 500-1,750/1,900)
# and decay mean dose, with the verdict deltas (per-document bpb vs the 5-seed mean); from the arm notes
DOSE = {"h1_run3": (0.109, 0.175, 0.00305, 0.00326), "h2_run4": (0.024, 0.0505, 0.00089, 0.00094),
        "h3_r2a": (0.029, 0.103, 0.00070, 0.00081)}
T = (0.00110, 0.00130)


def te_curves():
    FS.apply()
    fig, axes = FS.plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, ts, ds in zip(axes, ["val_fwe_small", "val_web_raw_small"], ["val_fwe_clean", "val_web_raw"]):
        band_drawn = False
        for i, (arm, label) in enumerate(ARMS):
            r = json.loads(Path(f"reports/{arm}/te_readout.json").read_text())
            pts = [p for p in r["trunk"][ts] if p["te"] is not None and p["step"] >= 500]
            if not band_drawn:
                bp = [p for p in pts if p["band"]]
                ax.fill_between([p["tokens"] for p in bp], [p["band"][0] for p in bp], [p["band"][1] for p in bp],
                                color=FS.NEUTRAL, alpha=0.3, lw=0, label="baseline seeds, leave-one-out range")
                d0 = r["decayed"][ds]
                ax.plot([d0["tokens"]] * 2, d0["band_loo_5_seeds"], c=FS.NEUTRAL, lw=6, alpha=0.5,
                        solid_capstyle="butt")
                band_drawn = True
            ax.plot([p["tokens"] for p in pts], [p["te"] for p in pts], "-o", ms=4, lw=2, c=FS.SERIES[i], label=label)
            d = r["decayed"][ds]
            ax.plot([d["tokens"] * (1 + 0.02 * (i - 1))], [d["te"]], marker="D", ms=7, c=FS.SERIES[i], mfc="none",
                    mew=2, ls="none")
        ax.axhline(1.0, c=FS.AXIS, lw=0.9)
        ax.set_xscale("log"), ax.set_xlabel("tokens trained")
        ax.set_title(f"trunk {ts} · decayed {ds} (diamonds, extrapolated)", fontsize=9)
    axes[0].set_ylabel("token equivalent (TE)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("E2 arms: token equivalent vs the baseline mean (> 1 = ahead)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("reports/figures/E2_te_curves.png", dpi=130)
    FS.plt.close(fig)


def dose_cost():
    FS.apply()
    fig, axes = FS.plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for j, (ax, s) in enumerate(zip(axes, ["val_fwe_clean", "val_web_raw"])):
        ax.axhspan(-T[j], T[j], color=FS.NEUTRAL, alpha=0.25, lw=0, label="± T (2 × seed SD)")
        for i, (arm, label) in enumerate(ARMS):
            tr, dc, d1, d2 = DOSE[arm]
            ax.plot([tr], [(d1, d2)[j]], "o", ms=9, c=FS.SERIES[i], label=f"{label} (decay dose {dc:.3f})")
        ax.axhline(0, c=FS.AXIS, lw=0.9)
        ax.set_xlabel("trunk realized dose (backbone, global batch, λ incl.)"), ax.set_title(s, fontsize=9)
        ax.set_xlim(0, 0.13)
    axes[0].set_ylabel("Δ per-document bpb vs 5-seed mean")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("E2: cost follows the realized dose (no arm below 0)", fontsize=10)
    fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig("reports/figures/E2_dose_cost.png", dpi=130)
    FS.plt.close(fig)


if __name__ == "__main__":
    te_curves()
    dose_cost()
    print("wrote reports/figures/E2_te_curves.png, reports/figures/E2_dose_cost.png")

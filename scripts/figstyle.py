"""Shared matplotlib style for report figures (static PNG, light surface). Colors from the reference data-viz palette:
categorical slots in their fixed validated order (adjacent pairs pass the CVD and normal-vision gates), a one-hue
blue ramp for ordered quantities (layer depth), muted ink for axes and text, hairline grid."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
NEUTRAL = "#898781"  # reference / control series (not a categorical slot)


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.labelsize": 9, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
        "legend.labelcolor": INK2, "lines.linewidth": 1.6, "lines.markersize": 5, "text.color": INK,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "font.size": 9})


def ramp(n: int) -> list:
    """n ordered steps of the blue ramp (light -> dark), never lighter than the ordinal floor (step 250)."""
    if n == 1:
        return [BLUE_RAMP[4]]
    return [BLUE_RAMP[round(i * (len(BLUE_RAMP) - 1) / (n - 1))] for i in range(n)]


def direct_label(ax, x, y, text, color=INK2, dx=4):
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center", fontsize=7.5, color=color)

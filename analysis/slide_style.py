"""Matplotlib styles for the Team 21 midterm chart placeholders."""

import ast
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager, pyplot as plt

_OUTPUT = Path(__file__).resolve().parent / "figures"
_COMMON = _OUTPUT.parent.parent / "sarimax_etc" / "src" / "common.py"


def _shared_palette():
    # Read the literal palette without running common's model imports or rcParams.
    wanted = {"BLUE", "ORANGE", "GREEN"}
    for statement in ast.parse(_COMMON.read_text(encoding="utf-8")).body:
        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Tuple):
            names = [item.id for item in statement.targets[0].elts]
            if set(names) == wanted:
                colors = dict(zip(names, ast.literal_eval(statement.value)))
                return colors["BLUE"], colors["ORANGE"], colors["GREEN"]
    raise ValueError("Shared chart palette is missing from common.py")


BLUE, ORANGE, GREEN = _shared_palette()
NAVY, BODY, MUTED, GRID = "#1F3A5F", "#1F2937", "#4B5563", "#EEF0F3"
ACTUAL, BASELINE, MARRIAGE, OTHER = NAVY, "#A6A6A6", BLUE, ORANGE
NORMAL, REBOUND = BASELINE, NAVY
PRESENTED_ACTUAL = "#000000"
PRESENTED_SARIMA, PRESENTED_SARIMAX = "#2CA02C", "#D62728"
PRESENTED_REGRESSION, PRESENTED_OTHER = "#1F77B4", "#FF7F0E"
PERIOD_SHADE = "#EBEBEB"
WIDE, COMPARISON, HALF = (13, 5.46), (8.05, 4.9), (5.75, 3.3)
DPI = 150
_FONTS = set(font_manager.get_font_names())
FONT = "Pretendard" if "Pretendard" in _FONTS else "Malgun Gothic"


def figure(title="", subtitle="", *, size=None, presented=False, horizontal=False):
    """Return a white figure and axes. Use presented for the PDF line style."""
    size = size or (WIDE if presented else COMPARISON)
    ink = PRESENTED_ACTUAL if presented else BODY
    heading = PRESENTED_ACTUAL if presented else NAVY
    with mpl.rc_context({
        "font.family": [FONT, "DejaVu Sans"], "font.size": 11,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "text.color": ink, "axes.labelcolor": ink,
        "xtick.color": ink if presented else MUTED,
        "ytick.color": ink if presented else MUTED,
        "axes.edgecolor": ink if presented else MUTED,
        "axes.unicode_minus": False, "lines.linewidth": 2,
    }):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set_title(title, loc="center" if presented else "left",
                     color=heading, fontsize=15 if presented else 13,
                     fontweight="normal" if presented else "bold",
                     pad=24 if subtitle else 6)
        if subtitle:
            ax.text(0.5 if presented else 0, 1, subtitle, transform=ax.transAxes,
                    va="bottom", ha="center" if presented else "left",
                    color=ink if presented else MUTED, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(False)
        if presented:
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.tick_params(length=3)
        else:
            ax.spines[["top", "right", "bottom" if horizontal else "left"]].set_visible(False)
            ax.tick_params(length=0)
            ax.grid(axis="x" if horizontal else "y", color=GRID, linewidth=0.8)
    return fig, ax


def legend(ax, *, presented=False, ncol=2):
    if presented:
        return ax.legend(loc="upper left", frameon=False, fontsize=11,
                         prop={"family": FONT, "size": 11})
    return ax.figure.legend(*ax.get_legend_handles_labels(),
                            loc="outside lower center", ncol=ncol, frameon=False,
                            prop={"family": FONT, "size": 11}, labelcolor=MUTED)


def value_labels(ax, bars, *, decimals=2, unit="", signed=False):
    """Put a label outside each bar end. Values are already in % or %p units."""
    sign = "+" if signed else ""
    bars_labels = [f"{value:{sign}.{decimals}f}{unit}" for value in bars.datavalues]
    return ax.bar_label(bars, labels=bars_labels, padding=3, color=BODY,
                        fontfamily=FONT, fontsize=11)


def highlight(item_count, index):
    """Use the marriage-model accent for a selected bar and gray for context."""
    return [MARRIAGE if i == index else BASELINE for i in range(item_count)]


def interval(ax, positions, low, high, *, center=None, horizontal=True, color=MARRIAGE):
    """Draw capped intervals with an optional separate point estimate."""
    midpoint = [(lower + upper) / 2 for lower, upper in zip(low, high, strict=True)]
    half_width = [middle - lower for middle, lower in zip(midpoint, low)]
    x, y = (midpoint, positions) if horizontal else (positions, midpoint)
    ax.errorbar(x, y, **{"xerr" if horizontal else "yerr": half_width},
                fmt="none", ecolor=color, elinewidth=1.3, capsize=3)
    if center is not None:
        x, y = (center, positions) if horizontal else (positions, center)
        ax.plot(x, y, linestyle="none", marker="o", markersize=4, color=color)


def band(ax, x, low, high, *, color=MARRIAGE, label=None):
    return ax.fill_between(x, low, high, color=color, alpha=0.16,
                           linewidth=0, zorder=1, label=label)


def save(fig, name):
    """Write a white PNG at 150 dpi while preserving the placeholder aspect."""
    filename = Path(name).with_suffix(".png").name
    _OUTPUT.mkdir(exist_ok=True)
    path = _OUTPUT / filename
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches=fig.bbox_inches)
    return path

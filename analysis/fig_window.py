"""Slide charts for the window checks E37, E38, E41, E43, E46 and E47.

Reads only saved CSVs in analysis/; fits nothing. Run from the repo root:
    python -I analysis/fig_window.py
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import slide_style as ss  # noqa: E402

DATA = Path(__file__).resolve().parent
REBOUND = "rebound 2023-12"
PERIODS = ["official normal", "2015-12 start", "2017-08 start",
           "2019-04 start", "2020-12 start", REBOUND]
PERIOD_LABELS = {
    "official normal": "normal period", "2015-12 start": "block from 2015-12",
    "2017-08 start": "block from 2017-08", "2019-04 start": "block from 2019-04",
    "2020-12 start": "block from 2020-12", REBOUND: "rebound period",
}
SETTINGS = {"a": "2005 start, original orders", "b": "1991 start, original orders",
            "c": "1991 start, reselected orders"}
PP_AXIS = "gain in MAPE (pp)"


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def window_label(window):
    """'9~32' -> '9–32 months'; 'none' -> 'no marriages'."""
    return "no marriages" if window == "none" else window.replace("~", "–") + " months"


def pp(value):
    return f"{value:+.2f} pp"


def check(value, expected, what):
    assert f"{value:.2f}" == f"{expected:.2f}", f"{what}: {value:.4f} != {expected}"


# ---------- helpers for line charts (presented look) ----------

def paths_12_ahead(paths, name):
    rows = paths[(paths["name"] == name) & (paths["period"] == REBOUND) & (paths["h"] == 12)]
    rows = rows.assign(target=pd.to_datetime(rows["target"])).sort_values("target")
    assert len(rows) == 20 and rows["target"].iloc[0] == pd.Timestamp("2024-12-01")
    return rows.set_index("target")["forecast"] / 1000


def actuals(paths):
    rows = paths.assign(target=pd.to_datetime(paths["target"]))
    series = rows.groupby("target")["actual"].first()
    return series[series.index >= "2021-01-01"] / 1000


def line_panel(ax, actual, sarima, sarimax, *, legend=True):
    ax.axvspan(pd.Timestamp("2023-12-15"), pd.Timestamp("2026-07-15"),
               color=ss.PERIOD_SHADE, linewidth=0, zorder=0)
    ax.plot(actual.index, actual, color=ss.PRESENTED_ACTUAL, linewidth=3, label="actual")
    kw = {"linewidth": 2, "marker": "o", "markersize": 5}
    ax.plot(sarima.index, sarima, color=ss.PRESENTED_SARIMA,
            label="SARIMA d=1, no marriages (12 months ahead)", **kw)
    ax.plot(sarimax.index, sarimax, color=ss.PRESENTED_SARIMAX,
            label="SARIMAX d=1, marriages 9–32 months (12 months ahead)", **kw)
    ax.set_ylabel("monthly births (thousands)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if legend:
        ss.legend(ax, presented=True)


# ---------- helpers for comparison charts (editable-deck look) ----------

def second_panel(fig, ax, **share):
    """Split an ss.figure axes into two side-by-side panels styled like the first."""
    grid = fig.add_gridspec(1, 2)
    ax.set_subplotspec(grid[0])
    right = fig.add_subplot(grid[1], **share)
    right.spines[["top", "right", "bottom"]].set_visible(False)
    right.spines["left"].set_color(ss.MUTED)
    right.tick_params(length=0, colors=ss.MUTED)
    right.grid(axis="x", color=ss.GRID, linewidth=0.8)
    right.set_axisbelow(True)
    return right


def heading(fig, title):
    fig.suptitle(title, x=0.01, ha="left", color=ss.NAVY, fontsize=13, fontweight="bold")


def panel_title(ax, text):
    ax.set_title(text, loc="left", color=ss.MUTED, fontsize=11)


def white_box(texts):
    """Keep value labels readable where a reference line passes behind them."""
    for text in texts:
        text.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1})


def zero_line(ax):
    ax.axvline(0, color=ss.BODY, linewidth=0.9, zorder=1)


def point_labels(ax, highs, positions, centers, color=ss.BODY):
    for high, y, value in zip(highs, positions, centers):
        ax.text(high, y, "  " + pp(value), va="center", ha="left",
                color=color, fontsize=10)


# ---------- E38 ----------

def e38_paths():
    paths = read("e38_e41_paths")
    fig, ax = ss.figure("Rebound period: adding marriages 9–32 months cuts MAPE "
                        "from 9.52% to 6.00%", presented=True)
    line_panel(ax, actuals(paths), paths_12_ahead(paths, "d=1 | none"),
               paths_12_ahead(paths, "d=1 | 9~32"))
    return ss.save(fig, "e38_paths")


def e38_windows():
    mape = read("e38_e41_mape").set_index("name")[REBOUND]
    names = ["d=1 | none"] + [f"d=1 | {w}" for w in
                              ["12~35", "9~32", "14~37", "14~25", "14~49", "14~61", "9~20", "12~23"]]
    rows = mape[names].sort_values()
    check(rows["d=1 | none"], 9.52, "E38 none rebound MAPE")
    check(rows["d=1 | 9~32"], 6.00, "E38 9~32 rebound MAPE")
    labels = [window_label(n.split(" | ")[1]) for n in rows.index]
    fig, ax = ss.figure("Marriages 9–32 months: best of 8 windows in the rebound",
                        "Rebound-period MAPE (%), d=1, 20 origins. "
                        "SPA test over all 8 windows: p < .001", horizontal=True)
    bars = ax.barh(labels, rows.values, height=0.65,
                   color=ss.highlight(len(rows), list(rows.index).index("d=1 | 9~32")))
    white_box(ss.value_labels(ax, bars))
    ax.axvline(rows["d=1 | none"], color=ss.MUTED, linestyle="--", linewidth=1, zorder=0.5)
    ax.text(rows["d=1 | none"], -0.75, f"no marriages {rows['d=1 | none']:.2f} ",
            color=ss.MUTED, fontsize=10, ha="right", va="center")
    ax.set_ylim(len(rows) - 0.5, -1.1)
    ax.set_xlim(0, 11.5)
    ax.set_xlabel("rebound-period MAPE (%)", color=ss.MUTED)
    return ss.save(fig, "e38_windows")


def e38_periods():
    spa = read("e38_spa")
    rows = spa[spa["order"] == "d=1"].set_index("period").loc[PERIODS]
    check(rows.loc[REBOUND, "gain_9_32"], 3.80, "E38 rebound gain")
    check(rows.loc[REBOUND, "ci_lo"], 2.49, "E38 rebound ci_lo")
    check(rows.loc[REBOUND, "ci_hi"], 5.30, "E38 rebound ci_hi")
    fig, ax = ss.figure("Marriages 9–32 months help in the rebound, not in every period",
                        "Gain over no marriages (pp per target month), d=1, "
                        "95% bootstrap interval", horizontal=True)
    zero_line(ax)
    for i, period in enumerate(PERIODS):
        row = rows.loc[period]
        color = ss.MARRIAGE if period == REBOUND else ss.MUTED
        ss.interval(ax, [i], [row["ci_lo"]], [row["ci_hi"]], center=[row["gain_9_32"]],
                    color=color)
        point_labels(ax, [row["ci_hi"]], [i], [row["gain_9_32"]],
                     color=ss.MARRIAGE if period == REBOUND else ss.BODY)
    ax.set_yticks(range(len(PERIODS)), [PERIOD_LABELS[p] for p in PERIODS])
    ax.invert_yaxis()
    ax.set_xlim(-3, 7)
    ax.set_xlabel(PP_AXIS + "; positive = marriages better", color=ss.MUTED)
    return ss.save(fig, "e38_periods")


# ---------- E41 ----------

def e41_split():
    row = read("e41_split").set_index("period").loc[REBOUND]
    order = ["9~32", "9~11", "12~32", "9~11 + 12~32"]
    labels = ["9–32 together", "9–11 only", "12–32 only", "9–11 and 12–32\nas separate terms"]
    for key, value in zip(order, [3.52, 0.77, -0.35, 2.38]):
        check(row[key], value, f"E41 {key}")
    fig, ax = ss.figure("The gain needs the whole 9–32 window, not 9–11 months alone",
                        "Rebound-period gain over no marriages (pp, mean over 20 origins), d=1",
                        horizontal=True)
    values = [row[k] for k in order]
    bars = ax.barh(labels, values, height=0.6, color=ss.highlight(4, 0))
    shares = ["", f" ({row['share 9~11']:.0%})", "", f" ({row['share 9~11 + 12~32']:.0%})"]
    ax.bar_label(bars, labels=[pp(v) + s for v, s in zip(values, shares)], padding=3,
                 color=ss.BODY, fontsize=11)
    zero_line(ax)
    ax.invert_yaxis()
    ax.set_xlim(-1, 4.6)
    ax.set_xlabel(PP_AXIS + "; % = share of the 9–32 gain", color=ss.MUTED)
    return ss.save(fig, "e41_split")


# ---------- E37 ----------

def e37_aic():
    aic = read("e37_aic").drop_duplicates(["order", "sample_end"]).set_index(["order", "sample_end"])
    delta = aic["delta_9_32"]
    for key, value in {("d=1", "2015-12"): 1.16, ("d=1", "2023-10"): -2.21,
                       ("d=0", "2015-12"): -0.69, ("d=0", "2023-10"): -12.02}.items():
        check(delta[key], value, f"E37 delta {key}")
    fig, ax = ss.figure("Pre-rebound AIC: 9–32 clearly better only in the longer sample",
                        "ΔAIC = AIC(9–32) − min(AIC no marriages, AIC 12–35). "
                        "Rule: ≤ −2 in both samples = support", horizontal=True)
    samples = [("2015-12", "sample 2005-01 to 2015-12", ss.OTHER),
               ("2023-10", "sample 2005-01 to 2023-10", ss.MARRIAGE)]
    for j, (end, label, color) in enumerate(samples):
        values = [delta[(order, end)] for order in ["d=1", "d=0"]]
        bars = ax.barh([i + (j - 0.5) * 0.36 for i in range(2)], values, height=0.34,
                       color=color, label=label)
        white_box(ss.value_labels(ax, bars, signed=True))
    for x, text, side in [(-2, "support: −2 ", "right"), (2, " no support: +2", "left")]:
        ax.axvline(x, color=ss.MUTED, linestyle="--", linewidth=1, zorder=0.5)
        ax.text(x, -0.55, text, color=ss.MUTED, fontsize=10, ha=side, va="center")
    zero_line(ax)
    ax.set_yticks([0, 1], ["d=1", "d=0"])
    ax.set_ylim(1.6, -0.75)
    ax.set_xlim(-14.5, 5.5)
    ax.set_xlabel("ΔAIC (negative = 9–32 fits better)", color=ss.MUTED)
    ss.legend(ax)
    return ss.save(fig, "e37_aic")


# ---------- E46 ----------

def e46_paths():
    p2005, p1991 = read("e38_e41_paths"), read("e46_paths")
    mape = read("e46_mape").set_index(["version", "name"])[REBOUND]
    fig, left = ss.figure("Training from 1991: same direction, smaller rebound gain",
                          presented=True)
    grid = fig.add_gridspec(1, 2)
    left.set_subplotspec(grid[0])
    right = fig.add_subplot(grid[1], sharey=left)
    right.tick_params(length=3)
    # Move the centred title from the left panel to the whole figure.
    fig.suptitle(left.get_title(), fontsize=15, color=ss.PRESENTED_ACTUAL)
    left.set_title("")
    for ax, paths, version in [(left, p2005, "2005-01"), (right, p1991, "1991-01")]:
        line_panel(ax, actuals(paths), paths_12_ahead(paths, "d=1 | none"),
                   paths_12_ahead(paths, "d=1 | 9~32"), legend=False)
        none, marr = mape[(version, "d=1 | none")], mape[(version, "d=1 | 9~32")]
        ax.set_title(f"training from {version}: rebound MAPE {none:.2f}% → {marr:.2f}%",
                     fontsize=12, color=ss.PRESENTED_ACTUAL)
    check(mape[("1991-01", "d=1 | none")], 8.21, "E46 1991 none")
    check(mape[("1991-01", "d=1 | 9~32")], 6.58, "E46 1991 9~32")
    right.set_ylabel("")
    # Both panels are full of data, so the legend goes below them.
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, fontsize=11)
    return ss.save(fig, "e46_paths")


def e46_gain():
    gains = read("e46_gains")
    rows = gains[(gains["order"] == "d=1") & (gains["window"] == "9~32")
                 & (gains["period"] == REBOUND)].set_index("version").loc[["2005-01", "1991-01"]]
    check(rows.loc["1991-01", "gain_by_target"], 1.79, "E46 1991 gain")
    check(rows.loc["1991-01", "ci_lo"], 1.32, "E46 1991 ci_lo")
    check(rows.loc["2005-01", "gain_by_target"], 3.80, "E46 2005 gain")
    fig, ax = ss.figure("Training from 1991: rebound gain halves, stays above 0",
                        "Gain of marriages 9–32 (pp per target month), d=1, 95% interval",
                        size=(ss.COMPARISON[0], 3.4), horizontal=True)
    zero_line(ax)
    for i, (version, row) in enumerate(rows.iterrows()):
        ss.interval(ax, [i], [row["ci_lo"]], [row["ci_hi"]], center=[row["gain_by_target"]])
        point_labels(ax, [row["ci_hi"]], [i], [row["gain_by_target"]])
    ax.set_yticks([0, 1], ["training from 2005-01", "training from 1991-01"])
    ax.set_ylim(1.6, -0.6)
    ax.set_xlim(-0.5, 7)
    ax.set_xlabel(PP_AXIS + " in the rebound period", color=ss.MUTED)
    return ss.save(fig, "e46_gain")


# ---------- E47 ----------

def e47_gain():
    e46 = read("e46_gains")
    e46 = e46[(e46["window"] == "9~32") & (e46["period"] == REBOUND)]
    e47 = read("e47_gains")
    e47 = e47[(e47["window"] == "9~32") & (e47["period"] == REBOUND)].set_index("order")
    rows = {}
    for d in ["d=1", "d=0"]:
        for setting, version in [("a", "2005-01"), ("b", "1991-01")]:
            row = e46[(e46["order"] == d) & (e46["version"] == version)].iloc[0]
            rows[(setting, d)] = (row["gain_by_target"], row["ci_lo"], row["ci_hi"])
        row = e47.loc[d]
        rows[("c", d)] = (row["gain_by_target"], row["ci_lo"], row["ci_hi"])
    check(rows[("c", "d=1")][0], 1.45, "E47 d=1 gain")
    check(rows[("c", "d=0")][0], 2.22, "E47 d=0 gain")
    check(rows[("b", "d=1")][0], 1.79, "E46 d=1 gain")
    check(rows[("a", "d=0")][0], 0.19, "E38 d=0 gain")
    fig, ax = ss.figure("d=1: the rebound gain of 9–32 stays above zero in every setting",
                        "Rebound-period gain over no marriages (pp per target month), "
                        "95% interval", horizontal=True)
    zero_line(ax)
    for j, (d, color) in enumerate([("d=1", ss.MARRIAGE), ("d=0", ss.OTHER)]):
        for i, setting in enumerate(SETTINGS):
            gain, low, high = rows[(setting, d)]
            y = i + (j - 0.5) * 0.36
            ss.interval(ax, [y], [low], [high], center=[gain], color=color)
            point_labels(ax, [high], [y], [gain], color=color)
        ax.plot([], [], marker="o", color=color, label=d)
    ax.set_yticks(range(3), list(SETTINGS.values()))
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(-1.5, 7)
    ax.set_xlabel(PP_AXIS + "; positive = marriages better", color=ss.MUTED)
    ss.legend(ax)
    return ss.save(fig, "e47_gain")


def e47_mape():
    e46 = read("e46_mape").set_index(["version", "name"])
    e47 = read("e47_mape").set_index(["kind", "name"])
    sources = {"a": e46.loc["2005-01"], "b": e46.loc["1991-01"], "c": e47.loc["reselected"]}
    check(sources["c"].loc["d=1 | none", REBOUND], 7.93, "E47 none rebound")
    check(sources["c"].loc["d=1 | 9~32", REBOUND], 6.58, "E47 9~32 rebound")
    fig, ax = ss.figure(horizontal=True)
    right = second_panel(fig, ax, sharex=ax, sharey=ax)
    heading(fig, "Marriages 9–32 cost a little in the normal period, gain in the rebound")
    for panel, period, title in [(ax, "official normal", "normal period MAPE (%), d=1"),
                                 (right, REBOUND, "rebound period MAPE (%), d=1")]:
        for j, (name, color, label) in enumerate([("d=1 | none", ss.BASELINE, "no marriages"),
                                                  ("d=1 | 9~32", ss.MARRIAGE, "marriages 9–32 months")]):
            values = [sources[s].loc[name, period] for s in SETTINGS]
            bars = panel.barh([i + (j - 0.5) * 0.36 for i in range(3)], values, height=0.34,
                              color=color, label=label)
            ss.value_labels(panel, bars)
        panel_title(panel, title)
    ax.set_yticks(range(3), [s.replace(", ", ",\n") for s in SETTINGS.values()])
    right.tick_params(labelleft=False)
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(0, 11.5)
    ss.legend(ax)
    return ss.save(fig, "e47_mape")


# ---------- E43 ----------

def e43_differencing():
    diff = read("e43_differencing").set_index(["setting", "input", "period"])
    check(diff.loc[("a", "9~32", REBOUND), "mean_diff"], 2.78, "E43 a 9~32 rebound")
    check(diff.loc[("a", "9~32", "official normal"), "ci_lo"], -0.07, "E43 a 9~32 normal lo")
    check(diff.loc[("a", "none", "official normal"), "mean_diff"], 3.51, "E43 a none normal")
    fig, ax = ss.figure(horizontal=True)
    right = second_panel(fig, ax, sharex=ax, sharey=ax)
    heading(fig, "d=1 vs d=0: neither is clearly better in both periods")
    for panel, period in [(ax, "official normal"), (right, REBOUND)]:
        zero_line(panel)
        for j, (inp, color, label) in enumerate([("none", ss.MUTED, "no marriages"),
                                                 ("9~32", ss.MARRIAGE, "marriages 9–32 months")]):
            for i, setting in enumerate(SETTINGS):
                row = diff.loc[(setting, inp, period)]
                y = i + (j - 0.5) * 0.36
                ss.interval(panel, [y], [row["ci_lo"]], [row["ci_hi"]],
                            center=[row["mean_diff"]], color=color)
                point_labels(panel, [row["ci_hi"]], [y], [row["mean_diff"]], color=color)
            if panel is ax:
                panel.plot([], [], marker="o", color=color, label=label)
        panel_title(panel, f"{PERIOD_LABELS[period]}: d=0 − d=1 error (pp)")
        panel.text(1, -0.07, "positive = d=1 better →", transform=panel.transAxes,
                   ha="right", va="top", color=ss.MUTED, fontsize=10)
    ax.set_yticks(range(3), [s.replace(", ", ",\n") for s in SETTINGS.values()])
    right.tick_params(labelleft=False)
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(-2.5, 7.4)
    ss.legend(ax)
    return ss.save(fig, "e43_differencing")


if __name__ == "__main__":
    # ss.figure sets the deck font only while creating axes; keep it for later text too.
    with mpl.rc_context({"font.family": [ss.FONT, "DejaVu Sans"], "font.size": 11,
                         "axes.unicode_minus": False}):
        for make in [e38_paths, e38_windows, e38_periods, e41_split, e37_aic,
                     e46_paths, e46_gain, e47_gain, e47_mape, e43_differencing]:
            print(make())

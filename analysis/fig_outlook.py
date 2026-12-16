"""Presentation charts for E42 (2031 outlook), E48 (voucher) and E49 (marriage composition).

Reads saved CSVs only; no model fitting. Run from the repo root:
    python -I analysis/fig_outlook.py
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import slide_style as ss  # noqa: E402

DATA = Path(__file__).resolve().parent
read = lambda name: pd.read_csv(DATA / f"{name}.csv")  # noqa: E731
dash = lambda s: s.replace("~", "–")  # noqa: E731


def approx(a, b, tol=0.005):
    assert abs(a - b) < tol, (a, b)


# ---------------------------------------------------------------- E42
def e42():
    width = read("e35_e36_width")
    w = width[(width.order == "d=1") & (width.window == "9~32")].sort_values("year")
    band = read("e42_bands").query("order == 'd=1' and window == '9~32' and path == 'hold'").iloc[0]
    lo, hi = band.m2_p10 / 1e3, band.m2_p90 / 1e3
    hold31 = w.loc[w.year == 2031, "hold"].iloc[0] / 1e3
    assert round(hold31) == 303 and round(lo) == 224 and round(hi) == 398
    gap = (w.high - w.low).iloc[-1] / 1e3
    assert round(gap) == 74 and round((hi - lo) / gap, 1) == 2.3

    # (a) three paths and the simulated band at 2031 only
    fig, ax = ss.figure("The 2031 band is wider than the gap between paths",
                        "d = 1, window 9–32; simulated 80% interval for the hold path")
    for col, color, name in [("high", ss.OTHER, "marriage rate high"),
                             ("hold", ss.MARRIAGE, "marriage rate hold"),
                             ("low", ss.BASELINE, "marriage rate low")]:
        ax.plot(w.year, w[col] / 1e3, color=color, marker="o", markersize=4, label=name)
        ax.annotate(f"{w[col].iloc[-1] / 1e3:.0f}", (2031, w[col].iloc[-1] / 1e3),
                    xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=11, color=color if col != "low" else ss.MUTED, fontweight="bold")
    ss.interval(ax, [2031.7], [lo], [hi], horizontal=False, center=[hold31], color=ss.NAVY)
    for v in (lo, hi):
        ax.annotate(f"{v:.0f}", (2031.7, v), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=11, color=ss.NAVY, fontweight="bold")
    ax.annotate("80% band", (2031.7, hi), xytext=(-4, 8), textcoords="offset points",
                ha="center", fontsize=10, color=ss.NAVY)
    ax.set_xlim(2026.7, 2032.3)
    ax.set_xticks(range(2027, 2032))
    ax.set_ylabel("annual births (thousands)")
    ss.legend(ax, ncol=3)
    ss.save(fig, "e42_paths_band")

    # (b) gap between paths vs the wider band, four cells
    s = read("e42_summary")
    s["label"] = s.order.str.replace("d=", "d = ") + ", " + s.window.map(dash)
    s = s.iloc[::-1]
    fig, ax = ss.figure("The band is wider than the path gap in all four cells",
                        "annual births in 2031, hold path (thousands)", horizontal=True)
    y = range(len(s))
    h = 0.38
    b1 = ax.barh([i + h / 2 for i in y], s.path_gap / 1e3, h, color=ss.BASELINE, label="gap between paths")
    b2 = ax.barh([i - h / 2 for i in y], s.wider_width / 1e3, h, color=ss.MARRIAGE, label="wider band width")
    ss.value_labels(ax, b1, decimals=0)
    ss.value_labels(ax, b2, decimals=0)
    ax.set_yticks(list(y), s.label)
    ax.set_xlim(0, 200)
    ax.set_xlabel("thousand births")
    ss.legend(ax)
    ss.save(fig, "e42_gap_vs_band")


# ---------------------------------------------------------------- E48
def e48():
    sm = read("e48_summary").set_index("L")
    r = sm.loc[6]
    approx(r.mape_voucher, 4.54)
    approx(r.mape_sarimax, 4.69)
    approx(r.sarimax_minus_voucher, 0.15)
    approx(r.mape_naive, 6.73)
    approx(r.mape_sarima, 5.64)

    # (a) horizontal bars, horizons 1-4
    names = ["Seasonal naive", "SARIMA", "SARIMAX 9–32", "Voucher ratio (lag 6)"]
    vals = [r.mape_naive, r.mape_sarima, r.mape_sarimax, r.mape_voucher]
    fig, ax = ss.figure("Voucher ratio matches SARIMAX in the rebound",
                        "MAPE (%), 1–4 months ahead, rebound period", horizontal=True)
    bars = ax.barh(names[::-1], vals[::-1],
                   color=[ss.OTHER, ss.MARRIAGE, ss.BASELINE, ss.BASELINE])
    ss.value_labels(ax, bars)
    ax.set_xlim(0, 8)
    ax.set_xlabel("MAPE (%)")
    ss.save(fig, "e48_mape_bars")

    # (b) MAPE by horizon
    hz = read("e48_by_horizon").query("L == 6 and h <= 4")
    fig, ax = ss.figure("Voucher ratio stays flat as the horizon grows", presented=True,
                        size=ss.COMPARISON)
    for col, color, lab in [("mape_sarima", ss.PRESENTED_SARIMA, "SARIMA"),
                            ("mape_sarimax", ss.PRESENTED_SARIMAX, "SARIMAX 9–32"),
                            ("mape_voucher", ss.PRESENTED_OTHER, "voucher ratio (lag 6)")]:
        ax.plot(hz.h, hz[col], color=color, marker="o", markersize=5, linewidth=1.6, label=lab)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("months ahead")
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(3, 8)
    ss.legend(ax, presented=True)
    ss.save(fig, "e48_mape_by_horizon")

    # (c) SARIMAX - voucher difference by lag
    sm = sm.sort_index(ascending=False)
    fig, ax = ss.figure("Voucher ties at lag 6, loses at lag 5; lag 7 is unclear",
                        "MAPE difference SARIMAX − voucher (pp), 95% interval; positive = voucher better",
                        horizontal=True)
    for pos, (lag, row) in enumerate(sm.iterrows()):
        c = ss.MARRIAGE if lag == 6 else ss.BASELINE
        ss.interval(ax, [pos], [row.sarimax_ci_lo], [row.sarimax_ci_hi],
                    center=[row.sarimax_minus_voucher], color=c)
        ax.annotate(f"{row.sarimax_minus_voucher:+.2f} pp", (row.sarimax_ci_hi, pos),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=11,
                    color=ss.BODY)
    ax.axvline(0, color=ss.MUTED, linewidth=1)
    ax.set_yticks(range(len(sm)), [f"voucher lag {lag}" for lag in sm.index])
    ax.set_xlim(-5, 3.5)
    ax.set_xlabel("pp  (← SARIMAX better | voucher better →)")
    ss.save(fig, "e48_difference_by_lag")

    # (d) monthly voucher applications
    v = read("e48_voucher_monthly")
    v["month"] = pd.to_datetime(v.month)
    fig, ax = ss.figure("Pregnancy voucher applications, national total", presented=True)
    ax.plot(v.month, v.applications / 1e3, color=ss.PRESENTED_ACTUAL, linewidth=2.2,
            label="applications")
    peak = v.iloc[0]
    ax.annotate("amount raised in Jan 2022", (peak.month, peak.applications / 1e3),
                xytext=(40, -6), textcoords="offset points", va="center", fontsize=12,
                arrowprops={"arrowstyle": "-", "color": ss.MUTED})
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("applications per month (thousands)")
    ax.set_ylim(0, 135)
    ss.save(fig, "e48_voucher_monthly")


# ---------------------------------------------------------------- E49
def e49():
    m = read("e49_mape").query("order == 'd=1'").set_index("input")
    approx(m.loc["total", "rebound 2023-12"], 6.00, 0.005)
    approx(m.loc["first 30~34", "rebound 2023-12"], 6.81, 0.005)
    order = ["total", "first", "first 25~29", "first 30~34", "first 35~39", "remarriage", "none"]
    labels = {"total": "Total marriages", "first": "Wife first marriages",
              "first 25~29": "First marriages, age 25–29", "first 30~34": "First marriages, age 30–34",
              "first 35~39": "First marriages, age 35–39", "remarriage": "Remarriages",
              "none": "No marriages"}
    m = m.loc[order].iloc[::-1]
    y = list(range(len(m)))
    h = 0.38
    fig, ax = ss.figure("Total marriages carry the rebound signal best",
                        "MAPE (%), d = 1, by input", size=(8.05, 5.6), horizontal=True)
    n = ax.barh([i + h / 2 for i in y], m["official normal"], h, color=ss.BASELINE, label="normal period")
    rb = ax.barh([i - h / 2 for i in y], m["rebound 2023-12"], h,
                 color=[ss.MARRIAGE if k == "total" else ss.NAVY for k in m.index],
                 label="rebound period")
    ss.value_labels(ax, n)
    ss.value_labels(ax, rb)
    ax.set_yticks(y, [labels[k] for k in m.index])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(ss.BODY)
    ax.set_xlim(0, 11)
    ax.set_xlabel("MAPE (%)")
    ss.legend(ax)
    ss.save(fig, "e49_mape_by_input")

    # (b) total - composition input loss difference, rebound
    g = read("e49_gains").query("order == 'd=1' and period == 'rebound 2023-12' and vs == 'total'")
    g = g.set_index("input").loc[["first", "first 25~29", "first 30~34", "first 35~39", "remarriage"]]
    g = g.iloc[::-1]
    fig, ax = ss.figure("No composition input beats total marriages in the rebound",
                        "loss difference, total − composition input (pp), 95% interval", horizontal=True)
    for pos, (k, row) in enumerate(g.iterrows()):
        ss.interval(ax, [pos], [row.ci_lo], [row.ci_hi], center=[row.gain], color=ss.MARRIAGE)
        ax.annotate(f"{row.gain:+.2f}", (row.ci_lo, pos), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=11)
    ax.axvline(0, color=ss.MUTED, linewidth=1)
    ax.set_yticks(range(len(g)), [labels[k] for k in g.index])
    ax.set_xlim(-4.6, 0.4)
    ax.set_xlabel("pp  (negative = total marriages better)")
    ss.save(fig, "e49_gain_rebound")

    # (c) annual shares
    sh = read("e49_shares").query("year >= 2005")
    fig, ax = ss.figure("Marriage composition shifted toward later ages",
                        "share of all marriages, wife first marriage by age group, and remarriages")
    for col, color, lab in [("first 25~29", ss.BLUE, "first, 25–29"),
                            ("first 30~34", ss.ORANGE, "first, 30–34"),
                            ("first 35~39", ss.GREEN, "first, 35–39"),
                            ("remarriage", ss.BASELINE, "remarriages")]:
        ax.plot(sh.year, sh[col] * 100, color=color, linewidth=2.2)
        ax.annotate(f"{lab}  {sh[col].iloc[-1] * 100:.0f}%", (sh.year.iloc[-1], sh[col].iloc[-1] * 100),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=10.5,
                    color=color if col != "remarriage" else ss.MUTED, fontweight="bold")
    ax.set_xlim(2005, 2030.5)
    ax.set_xticks(range(2005, 2026, 5))
    ax.set_ylabel("share of marriages (%)")
    ss.save(fig, "e49_shares")


e42()
e48()
e49()

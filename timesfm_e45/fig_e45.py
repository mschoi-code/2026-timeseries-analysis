"""E45 slide figures in the midterm-deck style. Run from the repo root:
CUDA_VISIBLE_DEVICES="" python -I timesfm_e45/fig_e45.py
Figures (a) and (b) read results/e45_summary.csv; (c) needs 12-month-ahead forecasts, which the harness
does not save, so they are recomputed on CPU once with run_e45's cells and cached in results/.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I drops the script folder from sys.path

import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import slide_style as ss  # noqa: E402

RES = HERE / "results"
SUMMARY = pd.read_csv(RES / "e45_summary.csv").pivot(index="name", columns="period", values="mape")

# (label, summary name), top to bottom; each "no covariate -> + marriages" pair sits together
ROWS = [
    ("SARIMA", "SARIMA"),
    ("SARIMAX marriages 9–32", "newlywed 9~32"),
    ("TimesFM 3.0, 2005 context", "TimesFM 3.0 noX 2005"),
    ("TimesFM 3.0 + marriages, 2005", "TimesFM 3.0 X 2005"),
    ("TimesFM 3.0, 1981 context", "TimesFM 3.0 noX 1981"),
    ("TimesFM 3.0 + marriages, 1981", "TimesFM 3.0 X 1981"),
    ("TimesFM 2.5, 2005 context", "TimesFM 2.5 noX 2005"),
    ("TimesFM 2.5, 1981 context", "TimesFM 2.5 noX 1981"),
]
m = lambda name, period: float(SUMMARY.loc[name, period])  # noqa: E731
for name, period, want in [("TimesFM 3.0 noX 2005", "rebound", 9.86), ("TimesFM 3.0 X 2005", "rebound", 8.25),
                           ("TimesFM 3.0 X 1981", "rebound", 7.94), ("newlywed 9~32", "rebound", 6.00)]:
    assert round(m(name, period), 2) == want, (name, period, m(name, period))


def fig_a():
    fig, ax = ss.figure("Zero-shot TimesFM vs SARIMA(X): MAPE by period",
                        "12-month-ahead forecasts, mean over origins (%)", size=(9.2, 7.2), horizontal=True)
    y = np.arange(len(ROWS))[::-1]
    h = 0.38
    for off, period, color, label in [(h / 2, "normal", ss.NORMAL, "normal period"),
                                      (-h / 2, "rebound", ss.REBOUND, "rebound period")]:
        bars = ax.barh(y + off, [m(n, period) for _, n in ROWS], h, color=color, label=label)
        ss.value_labels(ax, bars)
    ax.set_yticks(y, [label for label, _ in ROWS])
    ax.set_xlim(0, 12)
    ax.set_xlabel("MAPE (%)")
    ss.legend(ax)
    return ss.save(fig, "e45_mape_bars")


def fig_b():
    pairs = [("TimesFM 3.0\n2005 context", "TimesFM 3.0 noX 2005", "TimesFM 3.0 X 2005"),
             ("TimesFM 3.0\n1981 context", "TimesFM 3.0 noX 1981", "TimesFM 3.0 X 1981"),
             ("SARIMA → SARIMAX\n(for comparison)", "SARIMA", "newlywed 9~32")]
    without = [m(a, "rebound") for _, a, _ in pairs]
    with_ = [m(b, "rebound") for _, _, b in pairs]
    deltas = [w - wo for wo, w in zip(without, with_)]
    assert [round(d, 2) for d in deltas] == [-1.62, -0.31, -3.52], deltas
    fig, ax = ss.figure("Marriage covariate lowers rebound-period error",
                        "Rebound MAPE (%), without vs with marriages", size=(8.6, 5.2))
    x, w = np.arange(len(pairs)), 0.36
    b0 = ax.bar(x - w / 2, without, w, color=ss.BASELINE, label="without marriages")
    b1 = ax.bar(x + w / 2, with_, w, color=ss.MARRIAGE, label="with marriages")
    ss.value_labels(ax, b0)
    ss.value_labels(ax, b1)
    for xi, top, d in zip(x, np.maximum(without, with_), deltas):
        ax.text(xi, top + 0.9, f"{d:+.2f} pp".replace("-", "−"), ha="center", va="bottom",
                fontsize=13, fontweight="bold", color=ss.NAVY, fontfamily=[ss.FONT, "DejaVu Sans"])
    ax.set_xticks(x, [p[0] for p in pairs])
    ax.set_ylim(0, 12.5)
    ax.set_ylabel("rebound MAPE (%)")
    ss.legend(ax)
    return ss.save(fig, "e45_marriage_effect")


def h12_forecasts():
    """Rebound-period forecasts for h = 12 (target = origin + 12 months), TimesFM 3.0, 2005 context."""
    path = RES / "e45_h12_forecasts.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import run_e45 as r  # imports timesfm; the harness folder is added to sys.path there
    cells, errors = r.load_models("cpu")
    assert not errors, errors
    cells = {c.name: c for c in cells if c.name.startswith("TimesFM 3.0") and c.start.year == 2005}
    data = r.load()
    out = {}
    for name, c in cells.items():
        out[name] = {}
        for o in r.harness.REBOUND:
            seen = data[: o - r.mo(months=2)]
            t = o + r.mo(months=12)
            out[name][t] = float(c.predict(None, seen, pd.DatetimeIndex([t]))[t])
    df = pd.DataFrame(out)
    # the same forecasts must reproduce the saved harness error at h = 12
    byh = pd.read_csv(RES / "e45_by_h.csv", parse_dates=["o"])
    for name in df:
        ref = byh[(byh.name == name) & (byh.period == "rebound") & (byh.h == 12)].set_index("o").ape
        ref.index = ref.index + r.mo(months=12)
        mine = (df[name] / data.births[df.index] - 1).abs() * 100
        assert np.allclose(mine.sort_index().to_numpy(), ref.sort_index().to_numpy(), atol=0.01), name
    df.to_csv(path)
    return df


def fig_c():
    fc = h12_forecasts()
    sys.path.append(str(HERE.parent / "evaluation"))
    from harness import load
    actual = load().births["2021-01":] / 1000
    fig, ax = ss.figure("Rebound period: TimesFM 3.0 forecasts, 12 months ahead (2005 context)", presented=True)
    ax.axvspan(pd.Timestamp("2023-12-01"), actual.index[-1] + pd.Timedelta(days=15), color=ss.PERIOD_SHADE, lw=0)
    ax.plot(actual.index, actual, color=ss.PRESENTED_ACTUAL, lw=3, label="actual")
    for name, color, label in [("TimesFM 3.0 noX 2005", ss.PRESENTED_OTHER, "TimesFM 3.0, no covariate"),
                               ("TimesFM 3.0 X 2005", ss.PRESENTED_REGRESSION, "TimesFM 3.0 + marriages")]:
        ax.plot(fc.index, fc[name] / 1000, color=color, lw=2, marker="o", ms=5, label=label)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("monthly births (thousands)")
    ss.legend(ax, presented=True)
    return ss.save(fig, "e45_timesfm_forecast")


if __name__ == "__main__":
    for f in (fig_a, fig_b, fig_c):
        print(f())

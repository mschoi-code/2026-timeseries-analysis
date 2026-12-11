"""Common evaluation for every team model: same origins, publication lag, and metrics (README "공통 평가 조건").

A model is any object with
    name: str
    fit(data) -> state                      # data: monthly births/marr published by the origin
    predict(state, data, targets) -> Series # birth levels (not logs) indexed by `targets`
Normal period: fit is called again at each December origin (expanding window).
Rebound period: fit is called once at 2023-12; later origins call predict with the same state and newer data.
The harness cuts `data` at origin - lag, so a model cannot see unpublished months.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "월간_인구동향_출생_혼인.csv"
TRAIN_START = pd.Timestamp("2005-01-01")  # births before this are not used for training
NORMAL = pd.date_range("2015-12-01", "2022-12-01", freq="12MS")  # 8 December origins, targets 2016~2023
REBOUND = pd.date_range("2023-12-01", "2025-07-01", freq="MS")  # 20 origins, frozen at the first
H = 12
mo = pd.DateOffset


def load():
    """Monthly births and marriages from 1981-01 (2026 values are preliminary)."""
    d = pd.read_csv(DATA, skiprows=2, header=None, names=["t", "births", "marr"], dtype={"t": str})
    d.index = pd.to_datetime(d.t.str.slice(0, 7), format="%Y.%m")
    d = d.drop(columns="t").astype(float).asfreq("MS")
    assert d.notna().all().all() and (d > 0).all().all(), "missing or non-positive values"
    return d


def extend_marr(marr, end):
    """Published marriages, then the same month a year earlier up to `end`: the no-foresight fill for future months."""
    out = marr.copy()
    for t in pd.date_range(marr.index[-1] + mo(months=1), end, freq="MS"):
        out[t] = out[t - mo(months=12)]
    return out


def newlywed(marr, lo, hi):
    """log of marriages lo~hi months earlier, as an annual average; NaN where the window is not covered."""
    idx = pd.date_range(marr.index[0], marr.index[-1] + mo(months=lo), freq="MS")
    full = marr.reindex(idx)
    return np.log(sum(full.shift(k) for k in range(lo, hi + 1)) * 12 / (hi - lo + 1))


class SeasonalNaive:
    """Same month a year earlier if published, otherwise two years earlier."""
    name = "seasonal naive"

    def fit(self, data):
        return None

    def predict(self, state, data, targets):
        b = data.births
        return pd.Series([b[t - mo(months=12)] if t - mo(months=12) in b.index else b[t - mo(months=24)] for t in targets], index=targets)


def _score(f, actual, o):
    a = actual[f.index]
    e = f - a
    return dict(o=o, mape=float((e.abs() / a).mean() * 100), rmse=float(np.sqrt((e**2).mean())),
                bias=float((e / a).mean() * 100), ape12=float(abs(e.iloc[-1] / a.iloc[-1]) * 100))


def _forecast(model, state, data, o, lag):
    seen = data[: o - mo(months=lag)]
    targets = pd.date_range(o + mo(months=1), periods=H, freq="MS")
    f = model.predict(state, seen, targets)
    assert isinstance(f, pd.Series) and f.index.equals(targets) and f.notna().all(), f"{model.name}: bad forecast at {o:%Y-%m}"
    return f, seen


def evaluate(models, lag=2, data=None, paths=False):
    """Return (per-origin rows, per-horizon rows, summary) for normal and rebound periods.
    paths=True appends a 4th table: one row per forecast (name, period, origin, target, h, forecast, actual)."""
    data = load() if data is None else data
    actual = data.births
    rows, hrows, prows = [], [], []
    for model in models:
        for period, origins in (("normal", NORMAL), ("rebound", REBOUND)):
            state = None
            for o in origins:
                if period == "normal" or state is None:
                    state = model.fit(data[: o - mo(months=lag)])
                f, _ = _forecast(model, state, data, o, lag)
                rows.append(dict(name=model.name, period=period, **_score(f, actual, o)))
                hrows += [dict(name=model.name, period=period, o=o, h=h, ape=float(abs(v / actual[t] - 1) * 100))
                          for h, (t, v) in enumerate(f.items(), 1)]
                prows += [dict(name=model.name, period=period, origin=o, target=t, h=h, forecast=float(v), actual=float(actual[t]))
                          for h, (t, v) in enumerate(f.items(), 1)]
    by_origin, by_h = pd.DataFrame(rows), pd.DataFrame(hrows)
    summary = by_origin.groupby(["name", "period"], sort=False)[["mape", "rmse", "bias", "ape12"]].mean().reset_index()
    out = by_origin, by_h, summary.assign(lag=lag)
    return out + (pd.DataFrame(prows),) if paths else out


def table(summary):
    """One row per model: normal and rebound MAPE side by side."""
    w = summary.pivot_table(index="name", columns="period", values=["mape", "bias"], sort=False)
    return w.reindex(columns=[("mape", "normal"), ("mape", "rebound"), ("bias", "rebound")])

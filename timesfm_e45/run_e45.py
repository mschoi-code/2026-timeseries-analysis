"""E45: zero-shot TimesFM vs SARIMA(X) on the common evaluation (README "공통 평가 조건").

Cells: TimesFM 3.0 x covariate {none, marriages summed over 9~32 months earlier} x context start {2005-01, 1981-01},
and TimesFM 2.5 univariate x the two context starts. Library defaults, no fine-tuning, point forecasts only.
Declared before running (E45). Baselines run in the same call.

Run from the repo root: python timesfm_e45/run_e45.py [--smoke] [--device cpu]
Writes timesfm_e45/results/e45_{by_origin,by_h,summary}.csv and prints the table from the saved summary.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timesfm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "evaluation"))
import harness  # noqa: E402
from harness import SeasonalNaive, evaluate, extend_marr, load, mo, newlywed  # noqa: E402
from check import EXPECTED, Sarimax  # noqa: E402

OUT = ROOT / "timesfm_e45" / "results"
STEPS = 14  # the last observation is origin - 2, so the 12 targets are steps 3..14
NW = (9, 32)
STARTS = (pd.Timestamp("2005-01-01"), pd.Timestamp("1981-01-01"))


def marr_window(data, end):
    """Marriages summed over 9~32 months earlier, up to `end`; unpublished months are the same month a year earlier."""
    return extend_marr(data.marr, end).rolling(NW[1] - NW[0] + 1).sum().shift(NW[0])


class TimesFM:
    """Zero-shot TimesFM on birth levels from `start`; `x` adds the marriage window as a past+future covariate."""

    def __init__(self, ver, forecast, start, x=False):
        self.forecast, self.start, self.x = forecast, start, x
        self.name = f"TimesFM {ver} {'X' if x else 'noX'} {start.year}"

    def fit(self, data):
        return None  # zero-shot: nothing to fit

    def inputs(self, data):
        y = data.births[self.start:].to_numpy()
        if not self.x:
            return y, None
        # bfill: from 1981-01 the window is not covered for the first 32 months; hold its first value
        cov = marr_window(data, data.index[-1] + mo(months=STEPS))[self.start:].bfill().to_numpy()
        assert len(cov) == len(y) + STEPS and not np.isnan(cov).any()
        return y, cov

    def predict(self, state, data, targets):
        f = self.forecast(*self.inputs(data))
        steps = pd.date_range(data.index[-1] + mo(months=1), periods=STEPS, freq="MS")
        return pd.Series(np.asarray(f, float), index=steps)[targets]


def load_models(device):
    """Return (cells, errors): a cell is skipped, not replaced, when its checkpoint does not load."""
    cells, errors = [], {}
    try:
        m3 = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=device)
        f3 = lambda y, cov: m3.predict(y, STEPS, past_future_covariates=cov).forecast  # noqa: E731
        cells += [TimesFM("3.0", f3, s, x) for x in (False, True) for s in STARTS]
    except Exception as e:
        errors["TimesFM 3.0"] = repr(e)
    try:
        m25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        m25.model.device = torch.device(device)  # the module picks cuda when visible; follow --device instead
        m25.model.to(device)
        m25.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=STEPS))  # other flags: library defaults
        f25 = lambda y, cov: m25.forecast(STEPS, [y])[0][0]  # noqa: E731
        cells += [TimesFM("2.5", f25, s) for s in STARTS]
    except Exception as e:
        errors["TimesFM 2.5"] = repr(e)
    return cells, errors


def self_check(cells):
    full = load()
    o = harness.REBOUND[0]
    seen = full[: o - mo(months=2)]
    ext = extend_marr(seen.marr, o + mo(months=12))
    w = marr_window(seen, o + mo(months=12)).dropna()
    assert np.allclose(np.log(w * 12 / 24), newlywed(ext, *NW)[w.index]), "window differs from harness newlywed"
    alt = full.copy()
    alt.loc[alt.index > seen.index[-1], "marr"] *= 10
    for c in cells:
        if c.x:
            assert np.array_equal(c.inputs(seen)[1], c.inputs(alt[: o - mo(months=2)])[1]), "covariate sees the future"
    targets = pd.date_range(o + mo(months=1), periods=12, freq="MS")
    for c in cells:
        assert c.predict(None, seen, targets).equals(c.predict(None, seen, targets)), f"{c.name} not deterministic"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cells, errors = load_models(args.device)
    for k, e in errors.items():
        print(f"NOT RUN {k}: {e}", flush=True)
    self_check(cells)
    if args.smoke:  # one normal and one rebound origin, TimesFM cells only
        harness.NORMAL, harness.REBOUND = harness.NORMAL[:1], harness.REBOUND[-1:]
        models = cells
    else:
        models = [Sarimax("SARIMA"), Sarimax("newlywed 9~32", NW), SeasonalNaive()] + cells
    t0 = time.time()
    by_origin, by_h, summary = evaluate(models, lag=2)
    n = len(by_origin[by_origin.name.str.startswith("TimesFM")])
    print(f"{time.time() - t0:.0f}s total, {n} TimesFM forecasts", flush=True)
    if args.smoke:
        print(summary.round(3).to_string(index=False))
        sys.exit()
    for r in summary.itertuples():  # baselines must reproduce E10, or the comparison is off
        if (2, r.name, r.period) in EXPECTED:
            assert np.allclose((r.mape, r.rmse, r.bias), EXPECTED[(2, r.name, r.period)], atol=1e-3), r
    OUT.mkdir(exist_ok=True)
    for k, df in zip(("by_origin", "by_h", "summary"), (by_origin, by_h, summary)):
        df.to_csv(OUT / f"e45_{k}.csv", index=False)
    s = pd.read_csv(OUT / "e45_summary.csv")
    w = s.pivot_table(index="name", columns="period", values=["mape", "rmse", "bias"], sort=False)
    print(w.reindex(columns=[(m, p) for m in ("mape", "rmse", "bias") for p in ("normal", "rebound")]).round(2).to_string())
    for start in STARTS:  # reading rule: rebound MAPE falls with X, normal MAPE rises by at most 0.6 points
        names = [f"TimesFM 3.0 {k} {start.year}" for k in ("noX", "X")]
        if not set(names) <= set(w.index):
            continue
        no, x = (w.loc[k, "mape"] for k in names)
        print(f"{start.year}: rebound gain {no.rebound - x.rebound:+.2f}, normal change {x.normal - no.normal:+.2f}, "
              f"pass={no.rebound > x.rebound and x.normal - no.normal <= 0.6}")

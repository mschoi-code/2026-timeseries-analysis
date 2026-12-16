"""Choose the SARIMA order for each part on 2005-2015 only (team rule). Run from the repo root:
    python birth_order/order_select.py
Writes birth_order/results/order_aic.csv and birth_order/results/acf_pacf.png.
"""
import itertools
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "birth_order"), str(ROOT / "evaluation")]
from harness import extend_marr, newlywed  # noqa: E402
from split_sarimax import NW, SECOND_START, load_all, window_log_mean  # noqa: E402

warnings.filterwarnings("ignore")
END = pd.Timestamp("2015-12-01")
LO, HI = 36, 59  # second+ <- first births 36~59 months earlier (final window)
OUT = ROOT / "birth_order" / "results"


def series(d):
    s1 = pd.date_range("2005-01-01", END, freq="MS")
    s2 = pd.date_range(SECOND_START + pd.DateOffset(months=HI), END, freq="MS")
    x1 = newlywed(extend_marr(d.marr[:END], END), *NW).reindex(s1)
    x2 = window_log_mean(d["first"], LO, HI, END).reindex(s2)
    return {"first": (np.log(d["first"][s1]), x1), "second": (np.log(d["second"][s2]), x2)}


def stationarity(y):
    rows = []
    for name, z in (("level", y), ("diff 1", y.diff()), ("diff 12", y.diff(12)), ("diff 1 + 12", y.diff().diff(12))):
        z = z.dropna()
        rows.append(dict(series=name, adf_p=adfuller(z, autolag="AIC")[1], kpss_p=kpss(z, nlags="auto")[1]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d = load_all()
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    allrows = []
    for i, (part, (y, x)) in enumerate(series(d).items()):
        print(f"\n== {part}: {y.index[0]:%Y-%m} ~ {y.index[-1]:%Y-%m}, n = {len(y)}")
        print(stationarity(y).round(3).to_string(index=False))
        w = y.diff().diff(12).dropna()
        plot_acf(w, lags=min(36, len(w) // 2 - 1), ax=ax[i, 0], title=f"{part}: ACF of diff 1 + 12")
        plot_pacf(w, lags=min(36, len(w) // 2 - 1), ax=ax[i, 1], title=f"{part}: PACF of diff 1 + 12", method="ywm")
        for p, q, P, Q in itertools.product((0, 1, 2), (0, 1, 2), (0, 1), (0, 1)):
            try:
                r = SARIMAX(y, exog=x, order=(p, 1, q), seasonal_order=(P, 1, Q, 12)).fit(disp=False)
                lb = acorr_ljungbox(r.resid[13:], lags=[24]).lb_pvalue.iloc[0]
                allrows.append(dict(part=part, order=f"({p},1,{q})({P},1,{Q})12", aic=r.aic, bic=r.bic, ljung_box_p=lb))
            except Exception:
                pass
    fig.tight_layout()
    fig.savefig(OUT / "acf_pacf.png", dpi=120)
    res = pd.DataFrame(allrows).sort_values(["part", "aic"])
    res.to_csv(OUT / "order_aic.csv", index=False)
    for part, g in res.groupby("part"):
        g = g.assign(d_aic=g.aic - g.aic.min())
        print(f"\n== {part}: top 5 by AIC (+ current placeholder)")
        print(pd.concat([g.head(5), g[g.order == "(0,1,1)(0,1,1)12"]]).drop_duplicates().round(3).to_string(index=False))

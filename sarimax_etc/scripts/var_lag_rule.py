"""E23: fix the E14 VAR lag by normal-period forecast accuracy (December 2015~2022 origins), then redo the conditional
forecast share at that lag. Report only; rules in notes/decisions.md.

Run from sarimax_etc/: python -I scripts/var_lag_rule.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))  # appended last: scripts run with python -I
sys.path.append(str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.api import VAR  # noqa: E402
import econ_var as V  # noqa: E402
from common import REP  # noqa: E402

LAGS = range(1, 14)
NORMAL = pd.to_datetime([f"{yr}-12-01" for yr in range(2015, 2023)])
L = V.levels()
assert L.notna().all().all()
Z = L.diff(12).dropna()[V.ORDER]
mo = lambda n: pd.DateOffset(months=n)


def normal_mape(p):
    """Unconditional 12-month forecasts of births and marriages; level = actual 12 months earlier + forecast difference."""
    out = {"births": [], "marriages": []}
    for o in NORMAL:
        tr = Z[V.TRAIN[0]:o]
        r = VAR(tr).fit(p)
        fc = pd.DataFrame(r.forecast(tr.values[-p:], 12), columns=V.ORDER, index=pd.date_range(o + mo(1), periods=12, freq="MS"))
        for v in out:
            f = np.exp(L[v].shift(12).loc[fc.index] + fc[v])
            a = np.exp(L[v].loc[fc.index])
            out[v].append(float((abs(f / a - 1)).mean() * 100))
    return {f"normal_mape_{v}": np.mean(x) for v, x in out.items()}


def shares(p):
    """E14's conditional forecast at lag p (same iteration as econ_var.main)."""
    tr = Z[V.TRAIN[0]:V.TRAIN[1]]
    r = VAR(tr).fit(p)
    A, c = r.coefs, r.intercept

    def run(actual_econ):
        hist = Z[:V.TRAIN[1]].copy()
        for t in V.FUTURE:
            x = c + sum(A[i] @ hist.iloc[-1 - i].values for i in range(p))
            if actual_econ:
                x[:3] = Z.loc[t, V.ECON].values
            hist.loc[t] = x
        lv = L[["marriages", "births"]][:V.TRAIN[1]].copy()
        for t in V.FUTURE:
            lv.loc[t] = lv.loc[t - mo(12)].values + hist.loc[t, ["marriages", "births"]].values
        e = np.exp(lv.loc[V.FUTURE])
        return e.groupby(e.index.year).sum()

    u, e = run(False), run(True)
    a = np.exp(L.loc[V.FUTURE, ["marriages", "births"]]).groupby(V.FUTURE.year).sum()
    return pd.DataFrame([dict(var=v, year=yr, explained_share=(e.loc[yr, v] - u.loc[yr, v]) / (a.loc[yr, v] - u.loc[yr, v]))
                         for v in ("marriages", "births") for yr in (2024, 2025, 2026)])


def main():
    for p, ref in ((13, "26_explained_share.csv"), (1, "26b_explained_share.csv")):
        old = pd.read_csv(REP / ref).set_index(["var", "year"]).explained_share
        new = shares(p).set_index(["var", "year"]).explained_share
        assert (new - old.loc[new.index]).abs().max() < 1e-6, f"E14 share not reproduced at p={p}"

    rows = []
    for p in LAGS:
        s = shares(p).assign(k=lambda d: d["var"].str[:4] + "_" + d.year.astype(str)).set_index("k").explained_share
        rows.append(dict(p=p, **normal_mape(p), **s.to_dict()))
    T = pd.DataFrame(rows)
    chosen = int(T.sort_values(["normal_mape_births", "p"]).p.iloc[0])
    T["chosen"] = T.p == chosen
    T.to_csv(REP / "35_var_lag_rule.csv", index=False)

    pd.set_option("display.width", 220)
    print("reproduced E14 shares at p=13 and p=1")
    print(f"\nnormal MAPE % (8 December origins 2015~2022, unconditional 12-month forecast) and share of the 2024~2026 gap"
          f" closed by the actual economic path; chosen p = {chosen}\n", T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

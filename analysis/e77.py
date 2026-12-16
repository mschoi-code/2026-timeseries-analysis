"""E77: residual diagnostics of the final main-model fit (data through 2026-08) and stability of the marriage coefficient.

Design in sarimax_etc/notes/decisions.md (E77).
Run from the repo root: python -I analysis/e77.py
Writes analysis/e77_diagnostics.csv, analysis/e77_segments.csv, analysis/e77_coefs.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e70  # noqa: E402  (R through 2026-08)

R, last = e70.R, e70.last
X = pd.DataFrame({"marr": R.window(0, 47, R.m.marr), "weekdays": R.log_wd}).reindex(R.y.index)
assert X.notna().all().all()
VARIANTS = {"0~47 (main)": ["marr"], "0~47 + weekdays": ["marr", "weekdays"]}
SEGMENTS = [("2005-2015", "2005", "2015"), ("2016-2022", "2016", "2022"), ("2023-2026-08", "2023", "2026-08")]


def fit(end, cols):
    r = R.fit(R.y[:end], X[cols], R.D1)
    return r, pd.Series(r.resid, index=R.y[:end].index).iloc[r.loglikelihood_burn:]


def lb(u, lags):
    return acorr_ljungbox(u, lags=lags, model_df=2)["lb_pvalue"].tolist()  # model_df = MA + seasonal MA


if __name__ == "__main__":
    diag, segs = [], []
    for name, cols in VARIANTS.items():
        r, u = fit(last, cols)
        p12, p24 = lb(u, [12, 24])
        jb, jb_p, skew, kurt = jarque_bera(u)
        diag.append(dict(variant=name, end=str(last.date()), converged=bool(r.mle_retvals["converged"]), n=len(u),
                         b_marr=r.params["marr"], se_marr=r.bse["marr"], b_weekdays=r.params.get("weekdays"),
                         lb12=p12, lb24=p24, arch12=het_arch(u, nlags=12)[1], jb=jb_p, skew=skew, kurt=kurt))
        for seg, a, b in SEGMENTS:
            s = u[a:b]
            segs.append(dict(variant=name, segment=seg, n=len(s), mean_pct=s.mean() * 100, sd_pct=s.std() * 100,
                             lb12=lb(s, [12])[0]))
        r15, u15 = fit(pd.Timestamp("2015-12-01"), cols)
        diag.append(dict(variant=name, end="2015-12-01", converged=bool(r15.mle_retvals["converged"]), n=len(u15),
                         b_marr=r15.params["marr"], se_marr=r15.bse["marr"], b_weekdays=r15.params.get("weekdays"),
                         lb12=lb(u15, [12])[0], lb24=lb(u15, [24])[0], arch12=het_arch(u15, nlags=12)[1]))
    D, S = pd.DataFrame(diag), pd.DataFrame(segs)

    ref = pd.read_csv(OUT / "e70_coefs.csv").query("order == 'd=1' and window == '0~47'").iloc[0]
    m = D[(D.variant == "0~47 (main)") & (D.end == str(last.date()))].iloc[0]
    assert abs(m.b_marr / ref.b_marr - 1) < 1e-6 and abs(m.se_marr / ref.se_marr - 1) < 1e-6, "E70 coefficient not reproduced"
    m15 = D[(D.variant == "0~47 (main)") & (D.end == "2015-12-01")].iloc[0]
    assert abs(m15.lb12 - 0.076) < 1e-3 and abs(m15.lb24 - 0.045) < 1e-3, ("E76 Ljung-Box not reproduced", m15.lb12, m15.lb24)

    coefs = []
    for end in [pd.Timestamp(f"{yr}-12-01") for yr in range(2012, 2026)] + [last]:
        r, _ = fit(end, ["marr"])
        coefs.append(dict(end=str(end.date()), converged=bool(r.mle_retvals["converged"]), b_marr=r.params["marr"],
                          se_marr=r.bse["marr"], lo95=r.params["marr"] - 1.96 * r.bse["marr"],
                          hi95=r.params["marr"] + 1.96 * r.bse["marr"]))
    C = pd.DataFrame(coefs)
    C["covers_final"] = (C.lo95 <= m.b_marr) & (m.b_marr <= C.hi95)

    for name, df in (("diagnostics", D), ("segments", S), ("coefs", C)):
        df.to_csv(OUT / f"e77_{name}.csv", index=False)
    pd.set_option("display.width", 220)
    print("reproduced E70 coefficient (1.405, se 0.367) and E76 Ljung-Box at 2015-12 (.076, .045)")
    print(f"all converged: {bool(D.converged.all() and C.converged.all())}\n")
    print("1) diagnostics\n", D.round(3).to_string(index=False))
    print("\n   residual segments (log x 100)\n", S.round(3).to_string(index=False))
    print("\n2) marriage coefficient by training end\n", C.round(3).to_string(index=False))

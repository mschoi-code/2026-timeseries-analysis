"""Decompose E33 adjustments and evaluate E32 scenario widths by target year."""
from argparse import ArgumentParser

from e32_final import OUT, REP, R, scenario_rates
import numpy as np
import pandas as pd


def decomposition():
    paths = pd.read_csv(OUT / "e33_e34_paths.csv", parse_dates=["origin", "target"])
    model = dict(name="marriage", spec=R.D1, kind="win", lo=9, hi=32, calendar=False)
    rows = []
    for start, block in paths.groupby("start"):
        fit, _ = R.path(None, model, block.origin.min())
        params = fit.params.copy()
        params["marr"] = 0
        for origin, part in block.groupby("origin"):
            ex, known = R.frames(model, origin)
            y = R.y[:known]
            mod = fit.model.clone(y, exog=ex.loc[y.index])
            future = ex.loc[known + R.mo(1):]
            def forecast(parameters):
                return np.exp(mod.filter(parameters).forecast(len(future), exog=future)).loc[part.target].values
            np.testing.assert_allclose(forecast(fit.params), part.seasonal, atol=.01, rtol=0)
            null = forecast(params)
            rows.append(pd.DataFrame(dict(start=start, signal=part.seasonal-null, dynamics=null-part.base)))
    return pd.concat(rows).groupby("start").mean()


def outlook():
    _, rates = scenario_rates()
    structure = pd.read_csv(REP / "10_fixed_rate_path.csv", index_col=0).iloc[:,0]
    frames = []
    for lo in (9,12):
        paths, _ = R.scenarios(lo, lo+23, women=False, calendar=False, rates=rates)
        part = paths.query("population=='frozen' and year>=2027").copy()
        part["births"] *= part.year.map(structure)/structure[2026]
        frames.append(part)
    table = pd.concat(frames).pivot(index=["order","window","year"],columns="rate",values="births")
    return table.assign(width=table.high-table.low)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("annual", help="E25 reports/37_annual.csv")
    args = parser.parse_args()
    split = decomposition()
    scenario = outlook()
    annual = pd.read_csv(args.annual)
    historic = annual[annual.origin.between(2015,2020)].copy()
    historic["ape"] = historic.error.abs()
    assert historic.groupby(["name","fill","ahead"]).size().eq(6).all()
    errors = historic.pivot_table(index=["name","ahead"],columns="fill",values="ape")
    for name, table in [("decomposition",split),("width",scenario),("backtest",errors)]:
        table.to_csv(OUT/f"e35_e36_{name}.csv")
    print(split.round(),scenario.loc[("d=1","9~32")].round(),errors.loc["d=1 | newlywed 9~32"].round(2),sep="\n")

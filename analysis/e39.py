"""E39 replication of the marriage gain at turning points before 2024.

Design is in sarimax_etc/notes/decisions.md (E39). Run: python -I analysis/e39.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))
import realtime as rt

VERSIONS = ["2005-01", "1991-01"]
ORDERS = {"d=1": rt.D1, "d=0": rt.D0}
INPUTS = {"none": None, "9~32": (9, 32), "12~35": (12, 35)}
REF = pd.Timestamp("2024-07-01")  # the 2024 rebound: reference row, not counted in the verdict
MIN_KNOWN = 84
LEAD, N_ORIGINS = 7, 20
EXPECTED = {
    "up": ["1988-07", "1989-02", "1990-02", "1991-03", "1994-03", "1995-08", "2000-01", "2006-02", "2010-03", "2012-05", "2014-04", "2024-07"],
    "down": ["1982-05", "1986-06", "1993-05", "1996-05", "1997-08", "2001-01", "2004-09", "2008-03", "2013-01", "2015-12", "2022-10"],
}


def turning_points(births):
    """First month of every run of >= 6 months with year-on-year change of one sign (E27 rule and its mirror)."""
    sign = np.sign(births.diff(12).dropna())
    run = (sign != sign.shift()).cumsum()
    out = []
    for _, s in sign.groupby(run):
        if len(s) >= 6 and s.iloc[0] != 0:
            out.append((s.index[0], "up" if s.iloc[0] > 0 else "down"))
    return out


def episodes(version):
    """Turning points that pass the inclusion rule for one training start; prints the ones dropped."""
    keep = []
    for start, direction in turning_points(rt.m.births):
        o0 = start - rt.mo(LEAD)
        known = len(pd.date_range(version, o0 - rt.mo(rt.PUB_LAG), freq="MS"))
        last_target = o0 + rt.mo(N_ORIGINS - 1 + 12)
        if start.year > 2023 and start != REF:
            continue
        if known < MIN_KNOWN:
            print(f"  {version}: drop {start:%Y-%m} {direction}, {known} known months at first origin")
        elif last_target > rt.m.births.index[-1]:
            print(f"  {version}: drop {start:%Y-%m} {direction}, actuals end before {last_target:%Y-%m}")
        else:
            keep.append((start, direction, known))
    return keep


def run(task):
    """20 monthly origins from start - 7 months; coefficients estimated at the first origin, then frozen."""
    version, order, inp, start, direction = task
    rt.y = np.log(rt.m.births[version:rt.REBOUND_END]).rename("y")  # worker processes own their module globals
    rt.level = np.exp(rt.y)
    win = INPUTS[inp]
    model = dict(name=f"{order} | {inp}", spec=ORDERS[order], calendar=False)
    if win:
        model |= dict(kind="win", lo=win[0], hi=win[1])
    rows, res0 = [], None
    for o in pd.date_range(start - rt.mo(LEAD), periods=N_ORIGINS, freq="MS"):
        r, f = rt.path(None, model, o, res0=res0)
        if res0 is None:
            res0 = r
        rows.append(pd.DataFrame(dict(version=version, order=order, input=inp, episode=start, direction=direction, origin=o,
                                      target=f.index, h=range(1, 13), forecast=f.values, actual=rt.level[f.index].values)))
    return pd.concat(rows, ignore_index=True).assign(converged=res0.mle_retvals["converged"], b_marr=res0.params.get("marr", np.nan))


def verdict(share):
    return "support" if share >= 0.7 else "limited to this rebound" if share <= 0.3 else "undecided"


def summarize(P, known):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    keys = ["version", "order", "episode", "direction"]
    M = P.groupby([*keys, "origin", "input"]).ape.mean().groupby([*keys, "input"]).mean().unstack("input")
    E = M[list(INPUTS)].rename(columns=lambda c: f"mape_{c}")
    for w in ("9~32", "12~35"):
        E[f"gain_{w}"] = M["none"] - M[w]
    flags = P.groupby([*keys, "input"]).agg(converged=("converged", "all"), b_marr=("b_marr", "first")).unstack("input")
    E["all_converged"] = flags["converged"].all(axis=1)
    E["b_marr_9~32"] = flags[("b_marr", "9~32")]
    E = E.reset_index()
    E["known_months"] = [known[(v, e)] for v, e in zip(E.version, E.episode)]
    E.round(3).to_csv(OUT / "e39_episodes.csv", index=False)

    ref = E[(E.version == "2005-01") & (E.order == "d=1") & (E.episode == REF)].iloc[0]
    for got, want in [(ref["mape_none"], 9.52), (ref["mape_9~32"], 6.00)]:
        assert abs(got - want) < 0.015, f"E10 headline not reproduced: {got:.3f} vs {want}"

    rows = []
    for (v, o), g in E.groupby(["version", "order"], sort=False):
        for w in ("9~32", "12~35"):
            past = g[g.episode != REF]
            for grp, s in [("all", past), ("up", past[past.direction == "up"]), ("down", past[past.direction == "down"]), ("ref 2024-07", g[g.episode == REF])]:
                x = s[f"gain_{w}"]
                row = dict(version=v, order=o, input=w, group=grp, n=len(x), n_gain_pos=int((x > 0).sum()),
                           mean_gain=x.mean(), median_gain=x.median())
                if v == "1991-01" and grp != "ref 2024-07":
                    row["verdict"] = verdict(row["n_gain_pos"] / row["n"])
                rows.append(row)
    S = pd.DataFrame(rows)
    S.round(3).to_csv(OUT / "e39_summary.csv", index=False)

    both = E.pivot_table(index=["order", "episode", "direction"], columns="version", values=["gain_9~32", "gain_12~35"]).dropna()
    for w in ("9~32", "12~35"):
        both[("same_sign", w)] = np.sign(both[(f"gain_{w}", "2005-01")]) == np.sign(both[(f"gain_{w}", "1991-01")])
    return E, S, both


if __name__ == "__main__":
    tp = turning_points(rt.m.births)
    for d in ("up", "down"):
        got = [f"{t:%Y-%m}" for t, x in tp if x == d]
        assert got == EXPECTED[d], (d, got)

    known, tasks = {}, []
    for v in VERSIONS:
        for start, direction, k in episodes(v):
            known[(v, start)] = k
            tasks += [(v, o, i, start, direction) for o in ORDERS for i in INPUTS]
    print(f"{len(tasks)} frozen fits")

    data = OUT / "e39_paths.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(16) as ex:
            pd.concat(ex.map(run, tasks), ignore_index=True).to_csv(data, index=False)
    P = pd.read_csv(data, parse_dates=["episode", "origin", "target"])
    assert len(P) == len(tasks) * N_ORIGINS * 12 and P.actual.notna().all()
    E, S, both = summarize(P, known)
    pd.set_option("display.width", 200)
    print("Not converged:\n", P[~P.converged].groupby(["version", "order", "input", "episode"]).size().to_string() if (~P.converged).any() else " none")
    print("MAPE and gain by episode (%, points)\n", E.assign(episode=E.episode.dt.strftime("%Y-%m")).round(2).to_string(index=False))
    print("Summary, past episodes without 2024-07\n", S.round(2).to_string(index=False))
    print("Gain sign in both versions\n", both.round(2).to_string())

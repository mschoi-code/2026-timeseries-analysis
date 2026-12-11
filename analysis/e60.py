"""E60: marriage windows (A1, A2) and distributed-lag weights (B1, B2) set only from births by marriage duration.

Design in sarimax_etc/notes/decisions.md. Run from the repo root: python -I analysis/e60.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))  # python -I leaves script folders off sys.path
import realtime as rt  # noqa: E402

ORDERS = {"d=1": rt.D1, "d=0": rt.D0}
PERIODS = ["official normal", *rt.BLOCKS]
NORMAL, REB = "official normal", "rebound 2023-12"
RULES = ("A1", "A2", "B1", "B2")
mo = rt.mo

raw = pd.read_csv(OUT.parent / "sarimax_etc/data/raw/kosis_api_20261110/births_by_marriage_duration.csv", dtype=str)
raw = raw[(raw["C1_NM"] == "전국") & (raw["C2_NM"] == "계")]
BINS = ["1년미만", *(f"{k}년" for k in range(1, 10))]  # duration bin k = 0..9; 10+ years, 미상 and 계 dropped
COUNTS = raw.pivot_table(index=raw["PRD_DE"].astype(int), columns="C3_NM", values="DT", aggfunc="first").astype(float)[BINS]
assert COUNTS.notna().all().all() and COUNTS.index.min() <= 2005 and COUNTS.index.max() >= 2015


def share(years):
    c = COUNTS.loc[list(years)]
    return (c.div(c.sum(axis=1), axis=0)).mean().to_numpy()  # average of yearly shares within 0-9 years


MAIN = share(range(2005, 2016))


def published(known_to):
    return [yr for yr in COUNTS.index if pd.Timestamp(f"{yr + 1}-09-01") <= known_to]  # year Y's table out in Sept Y+1


def secondary(known_to):
    ys = published(known_to)[-5:]
    assert len(ys) == 5 and all(pd.Timestamp(f"{yr + 1}-09-01") <= known_to for yr in ys), known_to
    return share(ys), ys


def window_rule(s, cover):
    """Shortest contiguous run of year bins with share >= cover; ties: larger share, then earlier start."""
    runs = [(b - a, -s[a:b + 1].sum(), a, b) for a in range(10) for b in range(a, 10) if s[a:b + 1].sum() >= cover]
    _, _, a, b = min(runs)
    return 12 * a, 12 * b + 11


def weights(s, nbins):
    w = np.repeat(s[:nbins] / 12, 12)
    w = w / w.sum()
    assert abs(w.sum() - 1) < 1e-12 and len(w) == 12 * nbins
    return w


def define(rule, s):
    if rule in ("A1", "A2"):
        return dict(kind="win", win=window_rule(s, .5 if rule == "A1" else .7))
    return dict(kind="dl", w=weights(s, 5 if rule == "B1" else 10))


def dl(w, src):
    idx = pd.date_range(src.index[0], src.index[-1], freq="MS")
    full = src.reindex(idx)
    return np.log(sum(wk * full.shift(k) for k, wk in enumerate(w)))


def frames(model, o, dist_o):
    known_to, end = o - mo(rt.PUB_LAG), o + mo(12)
    idx = pd.date_range(rt.y.index[0], end, freq="MS")
    if model["input"] == "none":
        return None, known_to
    if model["input"] == "9~32":
        d = dict(kind="win", win=(9, 32))
    else:
        s = MAIN if model["dist"] == "main" else secondary(dist_o - mo(rt.PUB_LAG))[0]
        d = define(model["input"], s)
    ext = rt.extend_marr(known_to, end)
    x = rt.window(*d["win"], ext) if d["kind"] == "win" else dl(d["w"], ext)
    ex = x.reindex(idx).rename("marr").to_frame()
    assert ex.notna().all().all(), (model["name"], o)
    return ex, known_to


def path(model, o, res0=None, dist_o=None):
    ex, known_to = frames(model, o, o if dist_o is None else dist_o)
    tr = rt.y[:known_to]
    r = rt.fit(tr, ex, model["spec"]) if res0 is None else res0.apply(tr, exog=None if ex is None else ex.loc[tr.index])
    fut = pd.date_range(known_to + mo(1), o + mo(12), freq="MS")
    f = np.exp(r.get_forecast(len(fut), exog=None if ex is None else ex.loc[fut]).predicted_mean)
    return r, f[pd.date_range(o + mo(1), periods=12, freq="MS")]


def models():
    out = [dict(name=f"{d} | {i}", order=d, input=i, dist="main", spec=spec)
           for d, spec in ORDERS.items() for i in ("none", "9~32", *RULES)]
    out += [dict(name=f"d=1 | {i} rt", order="d=1", input=i, dist="rt", spec=rt.D1) for i in RULES]
    return out


def paths(model):
    """Same origins and freezing as e37_e38_e41.paths; frozen blocks keep the first origin's distribution too."""
    rows, conv = [], []

    def add(period, o, f):
        rows.append(pd.DataFrame(dict(name=model["name"], period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))

    for o in rt.NORMAL:
        r, f = path(model, o)
        conv.append(dict(name=model["name"], period=NORMAL, origin=o, converged=r.mle_retvals["converged"]))
        add(NORMAL, o, f)
    for label, start in rt.BLOCKS.items():
        res0, o0 = None, pd.Timestamp(start)
        for o in pd.date_range(o0, periods=20, freq="MS"):
            r, f = path(model, o, res0=res0, dist_o=o0)
            if res0 is None:
                res0 = r
                conv.append(dict(name=model["name"], period=label, origin=o, converged=r.mle_retvals["converged"]))
            add(label, o, f)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(conv)


def lag_share(s, lo, hi):
    w = weights(s, 10)
    return w[lo:hi + 1].sum()


def describe():
    rows = []
    first = [*((f"rt normal {o:%Y-%m}", o) for o in rt.NORMAL), *((f"rt {k} (first origin)", pd.Timestamp(v)) for k, v in rt.BLOCKS.items())]
    for src, s, ys in [("main 2005-2015", MAIN, "2005-2015"),
                       *((lab, *secondary(o - mo(rt.PUB_LAG))) for lab, o in first)]:
        a1, a2 = window_rule(s, .5), window_rule(s, .7)
        rows.append(dict(source=src, years=ys if isinstance(ys, str) else f"{ys[0]}-{ys[-1]}",
                         **{f"share {b}": v for b, v in zip(BINS, s)},
                         A1=f"{a1[0]}~{a1[1]}", A1_cover=lag_share(s, *a1), A2=f"{a2[0]}~{a2[1]}", A2_cover=lag_share(s, *a2),
                         share_9_32=lag_share(s, 9, 32), B1_mean_lag=(weights(s, 5) * np.arange(60)).sum(),
                         B2_mean_lag=(weights(s, 10) * np.arange(120)).sum()))
    return pd.DataFrame(rows)


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


def summarize(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    M = P.groupby(["period", "name", "origin"]).ape.mean().groupby(["period", "name"]).mean().unstack("period")[PERIODS]
    for name, want in (("d=1 | none", (3.96, 9.52)), ("d=1 | 9~32", (4.57, 6.00))):
        for p, v in zip((NORMAL, REB), want):
            assert abs(M.loc[name, p] - v) < .015, f"E10 not reproduced: {name} {p} {M.loc[name, p]:.3f} vs {v}"
    print("self-check passed (E10: none 3.96 / 9.52, 9~32 4.57 / 6.00)")

    tm = P.groupby(["period", "target", "name"]).ape.mean().unstack("name")
    rng = np.random.default_rng(60)
    idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in PERIODS}
    ci = lambda x, p: np.percentile(x[idx[p]].mean(axis=1), [2.5, 97.5])
    rows = []
    for m in [m for m in models() if m["input"] not in ("none", "9~32")]:
        r = dict(name=m["name"], order=m["order"], rule=m["input"], dist=m["dist"])
        for p in PERIODS:
            g = tm.loc[p]
            for tag, base in (("vs none", f"{m['order']} | none"), ("vs 9~32", f"{m['order']} | 9~32")):
                diff = (g[base] - g[m["name"]]).to_numpy()  # positive: rule better
                lo, hi = ci(diff, p)
                r |= {f"{p} {tag}": diff.mean(), f"{p} {tag} lo": lo, f"{p} {tag} hi": hi}
            r[f"{p} mape"] = M.loc[m["name"], p]
        lo, hi = r[f"{REB} vs none lo"], r[f"{REB} vs none hi"]
        r["verdict"] = ("결과를 보지 않고 정한 창으로도 이득이 남는다" if lo > 0 else "남지 않는다" if hi < 0 else "판단 보류")
        lo, hi = r[f"{REB} vs 9~32 lo"], r[f"{REB} vs 9~32 hi"]
        r["vs 9~32"] = "9~32와 구분되지 않는다" if lo <= 0 <= hi else "9~32보다 낫다" if lo > 0 else "9~32보다 나쁘다"
        r["gain>0 segments"] = sum(r[f"{p} vs none"] > 0 for p in PERIODS)
        rows.append(r)
    return M, pd.DataFrame(rows)


if __name__ == "__main__":
    for o in [*rt.NORMAL, *(pd.Timestamp(v) for v in rt.BLOCKS.values())]:
        kt = o - mo(rt.PUB_LAG)
        assert max(secondary(kt)[1]) + 1 <= kt.year - (kt.month < 9)  # no table published after known_to
    data, conv_file = OUT / "e60_paths.csv", OUT / "e60_convergence.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(paths, models()))
        pd.concat([r[0] for r in res], ignore_index=True).to_csv(data, index=False)
        pd.concat([r[1] for r in res], ignore_index=True).to_csv(conv_file, index=False)
    C = pd.read_csv(conv_file)
    print(f"fits not converged: {int((~C['converged']).sum())} of {len(C)}")
    if (~C["converged"]).any():
        print(C[~C["converged"]].to_string(index=False))
    Dd = describe()
    Dd.to_csv(OUT / "e60_distribution.csv", index=False)
    M, S = summarize(pd.read_csv(data, parse_dates=["origin", "target"]))
    M.round(3).to_csv(OUT / "e60_mape.csv")
    S.to_csv(OUT / "e60_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(Dd.round(3).to_string(index=False))
    print(M.round(2).to_string())
    cols = ["name", f"{NORMAL} vs none", f"{NORMAL} vs none lo", f"{NORMAL} vs none hi",
            f"{REB} vs none", f"{REB} vs none lo", f"{REB} vs none hi",
            f"{REB} vs 9~32", f"{REB} vs 9~32 lo", f"{REB} vs 9~32 hi", "gain>0 segments", "verdict", "vs 9~32"]
    print(S[cols].round(2).to_string(index=False))

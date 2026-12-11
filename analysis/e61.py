"""E61: rank 26 forecasting models (2 orders x 13 inputs) over all six evaluation segments, two training starts.

Design is in sarimax_etc/notes/decisions.md (E61). Saved E59/E60 cells are reused; only missing cells are fitted.
Run from the repo root: python -I analysis/e61.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e59  # noqa: E402  (also extends rt.log_wd back to 1988 for the 1991 start)
import e60  # noqa: E402
from e37_e38_e41 import ORDERS, PERIODS, stationary_idx  # noqa: E402
import realtime as rt  # noqa: E402

STARTS = ["2005-01", "1991-01"]
NORMAL, REB = "official normal", "rebound 2023-12"
A1, A2 = e60.window_rule(e60.MAIN, .5), e60.window_rule(e60.MAIN, .7)
assert (A1, A2) == ((0, 35), (0, 47)), (A1, A2)
B1 = e60.weights(e60.MAIN, 5)
W, WD = dict(women="safe"), dict(women="safe", calendar=True)
INPUTS = {  # input -> (marriage term, extra regressors)
    "none": (None, {}), "women": (None, W),
    "9~32": (("win", 9, 32), {}), "9~32 + women": (("win", 9, 32), W), "9~32 + weekdays + women": (("win", 9, 32), WD),
    "A1": (("win", *A1), {}), "A1 + women": (("win", *A1), W), "A1 + weekdays + women": (("win", *A1), WD),
    "A2": (("win", *A2), {}), "A2 + women": (("win", *A2), W), "A2 + weekdays + women": (("win", *A2), WD),
    "B1": (("dl", B1), {}), "B1 + women": (("dl", B1), W),
}
MODELS = {f"{d} | {i}": dict(name=f"{d} | {i}", spec=spec, calendar=False, marr=m) | x
          for d, spec in ORDERS.items() for i, (m, x) in INPUTS.items()}
MAIN = "d=1 | 9~32"
CHECKS = ["d=1 | A2", "d=1 | B1", "d=0 | 9~32 + women"]  # refit on 2005 only to show the new code reproduces saved paths


def frames(model, o):
    ex, known_to = rt.frames({k: v for k, v in model.items() if k != "marr"}, o)  # weekdays / women, no marriage
    if model["marr"] is not None:
        ext = rt.extend_marr(known_to, o + rt.mo(12))
        x = rt.window(*model["marr"][1:], ext) if model["marr"][0] == "win" else e60.dl(model["marr"][1], ext)
        ex["marr"] = x.reindex(ex.index)
    assert ex.notna().all().all(), (model["name"], o)
    return ex, known_to


def path(model, o, res0=None):
    ex, known_to = frames(model, o)
    tr = rt.y[:known_to]
    r = rt.fit(tr, rt.xo(ex), model["spec"]) if res0 is None else res0.apply(tr, exog=rt.xo(ex.loc[tr.index]))
    fut = ex.loc[known_to + rt.mo(1):]
    f = np.exp(r.get_forecast(len(fut), exog=rt.xo(fut)).predicted_mean)
    return r, f[pd.date_range(o + rt.mo(1), periods=12, freq="MS")]


def run(task):
    start, name = task
    e59.setup(start)
    model, rows, fits = MODELS[name], [], []

    def add(period, o, r, f):
        rows.append(pd.DataFrame(dict(name=name, period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))

    for o in rt.NORMAL:
        r, f = path(model, o)
        fits.append(e59.coef_row(start, "base", name, NORMAL, o, r))
        add(NORMAL, o, r, f)
    for label, s in rt.BLOCKS.items():
        res0 = None
        for o in pd.date_range(s, periods=20, freq="MS"):
            r, f = path(model, o, res0=res0)
            if res0 is None:
                res0 = r
                fits.append(e59.coef_row(start, "base", name, label, o, r))
            add(label, o, r, f)
    return pd.concat(rows, ignore_index=True).assign(start=start), pd.DataFrame(fits)


def saved():
    P59 = pd.read_csv(OUT / "e59_paths.csv", parse_dates=["origin", "target"])
    P59 = P59[(P59.variant == "base") & P59.name.isin(MODELS)].drop(columns="variant")
    P60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"])
    P60 = P60[P60.name.isin(MODELS) & ~P60.name.isin(P59.name)].assign(start="2005-01")  # none / 9~32 are in both files
    return pd.concat([P59.assign(source="E59"), P60.assign(source="E60")], ignore_index=True)


def missing(S):
    have = set(zip(S.start, S.name))
    return [(s, n) for s in STARTS for n in MODELS if (s, n) not in have]


def rank(T):
    """Sort by S; then swap neighbours whose S differ by < 0.10 %p when the lower one has the lower worst segment."""
    order = list(T.sort_values("S").index)
    changed = True
    while changed:  # each swap removes one inversion of the worst-segment order, so this ends
        changed = False
        for i in range(len(order) - 1):
            a, b = T.loc[order[i]], T.loc[order[i + 1]]
            if b.S - a.S < 0.10 and b.worst < a.worst:
                order[i], order[i + 1] = order[i + 1], order[i]
                changed = True
    return pd.Series(range(1, len(order) + 1), index=order)


def summarize(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    assert (P.groupby(["start", "name"]).size() == (8 + 5 * 20) * 12).all() and len(P.groupby(["start", "name"])) == 2 * len(MODELS)
    M = P.groupby(["start", "name", "period", "origin"]).ape.mean().groupby(["start", "name", "period"]).mean().unstack("period")[PERIODS]
    for n, want in [("d=1 | none", (3.96, 9.52)), (MAIN, (4.57, 6.00)), ("d=1 | 9~32 + women", (4.65, 5.49)), ("d=1 | A2", (3.84, 5.85))]:
        for p, v in zip((NORMAL, REB), want):
            assert abs(M.loc[("2005-01", n), p] - v) < .015, f"not reproduced: {n} {p} {M.loc[('2005-01', n), p]:.3f} vs {v}"

    T = M.assign(S=M.mean(axis=1), worst=M.max(axis=1), worst_segment=M.idxmax(axis=1))
    ranks = {s: rank(T.loc[s]) for s in STARTS}
    T["rank"] = [ranks[s][n] for s, n in T.index]
    T = T.loc[sorted(T.index, key=lambda k: (STARTS.index(k[0]), T.loc[k, "rank"]))]
    src = P.groupby(["start", "name"]).source.first()
    T["source"] = src
    r05, r91 = T.loc["2005-01", "rank"], T.loc["1991-01", "rank"]
    T["rank_other_start"] = [(r91 if s == "2005-01" else r05)[n] for s, n in T.index]
    rho = stats.spearmanr(r05, r91[r05.index])

    top = list(r05.sort_values().index[:3])
    tm = P[P.start == "2005-01"].groupby(["period", "target", "name"]).ape.mean().unstack("name")
    rng = np.random.default_rng(61)
    idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in PERIODS}  # one draw set per segment, shared
    comps = []
    for label, ref in (("main - top", MAIN), ("runner-up - top", top[1])):
        if ref == top[0]:
            comps.append(dict(comparison=label, ref=ref, cand=top[0], dS_by_origin=0.0, dS_target=0.0, ci_lo=0.0, ci_hi=0.0))
            continue
        draws = np.mean([(tm.loc[p][ref] - tm.loc[p][top[0]]).to_numpy()[idx[p]].mean(axis=1) for p in PERIODS], axis=0)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        comps.append(dict(comparison=label, ref=ref, cand=top[0], dS_by_origin=T.loc[("2005-01", ref), "S"] - T.loc[("2005-01", top[0]), "S"],
                          dS_target=np.mean([(tm.loc[p][ref] - tm.loc[p][top[0]]).mean() for p in PERIODS]), ci_lo=lo, ci_hi=hi))
    C = pd.DataFrame(comps)
    c1, c2 = r91[top[0]] <= 3, C.loc[0, "ci_lo"] > 0
    verdict = "최종 예측 모델 후보" if c1 and c2 else "최종 후보를 하나로 정하지 못함"
    hyp = top[0] in ("d=1 | A2", "d=1 | A1 + women") and not any(n.startswith("d=0") for n in top)
    Sm = C.assign(top1=top[0], top2=top[1], top3=top[2], top1_rank_1991=r91[top[0]], c1_top3_1991=c1, c2_ci_above_0=c2,
                  verdict=verdict, spearman=rho.statistic, spearman_p=rho.pvalue, hypothesis_holds=hyp)
    return T, Sm, top


def coefs(top):
    e59.setup("2005-01")
    rows = []
    for n in top:
        r, _ = path(MODELS[n], pd.Timestamp(rt.BLOCKS[REB]))
        rows.append(e59.coef_row("2005-01", "base", n, REB, pd.Timestamp(rt.BLOCKS[REB]), r))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t0 = time.time()
    S = saved()
    new = missing(S)
    assert len(new) == 26, new
    data, conv = OUT / "e61_paths.csv", OUT / "e61_convergence.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(16) as ex:
            res = list(ex.map(run, new + [("2005-01", n) for n in CHECKS]))
        new_P = pd.concat([p for p, _ in res[:len(new)]], ignore_index=True)
        new_P.to_csv(data, index=False)
        Fits = pd.concat([f for _, f in res], ignore_index=True)
        Fits.to_csv(conv, index=False)
        key = ["name", "period", "origin", "target"]
        for p, _ in res[len(new):]:  # new code against saved E59/E60 paths
            j = p.merge(S[S.start == "2005-01"], on=key, suffixes=("", "_saved"))
            assert len(j) == len(p), p.name.iloc[0]
            err = ((j.forecast - j.forecast_saved).abs() / j.forecast_saved).max()
            print(f"check refit {p.name.iloc[0]}: max relative difference vs saved {err:.2e}")
            assert err < 1e-4
    Fits = pd.read_csv(conv)
    bad = Fits[~Fits.converged]
    print(f"{len(Fits)} estimated fits (incl. checks); not converged:", bad.to_string(index=False) if len(bad) else "none")
    P = pd.concat([S, pd.read_csv(data, parse_dates=["origin", "target"]).assign(source="E61")], ignore_index=True)
    T, Sm, top = summarize(P)
    print("self-checks passed (E10 3.96 / 9.52, 4.57 / 6.00; E59 d=1 9~32 + women 4.65 / 5.49; E60 d=1 A2 3.84 / 5.85)")
    T.round(3).to_csv(OUT / "e61_ranking.csv")
    Sm.round(4).to_csv(OUT / "e61_summary.csv", index=False)
    Co = coefs(top)
    assert Co.converged.all()
    Co.to_csv(OUT / "e61_coefs.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for s in STARTS:
        print(f"Ranking, start {s}\n", T.loc[s].round(2).to_string())
    print(Sm.round(3).T.to_string())
    print(Co.round(3).to_string(index=False))
    print(f"run time {time.time() - t0:.0f} s")

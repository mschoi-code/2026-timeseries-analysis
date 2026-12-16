"""E65: the same marriage inputs (none, 9~32, A1 0~35, A2 0~47, A2 + women) for every family that takes an exogenous input.

Design in sarimax_etc/notes/decisions.md (E65). Run from the repo root: python -I analysis/e65.py [--workers N] [--device cuda]
Writes analysis/e65_{paths,summary,gains,ensemble}.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import multiprocessing as mp
import sys
import warnings

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
for d in ("analysis", "evaluation", "var", "timesfm_e45", "global_e55", "sarimax_etc/scripts"):  # python -I leaves these off sys.path
    sys.path.append(str(ROOT / d))
from harness import TRAIN_START, evaluate, extend_marr, mo, newlywed  # noqa: E402
import e64  # noqa: E402

warnings.filterwarnings("ignore")
LAG = 2
WINS = {"9~32": (9, 32), "A1": (0, 35), "A2": (0, 47)}
INPUTS = ["none", "9~32", "A1", "A2", "A2+women"]
FAMS = {"F0": "SARIMAX", "F1": "AR2 reg", "F2": "VAR dummy", "F3": "ridge panel", "F4": "TimesFM"}
# known (normal, rebound) MAPE from E10, E60, ols_ar2 (AR2-C, lag 2), var/results_delay2, E55, E45
KNOWN = {"F0 | none": (3.96, 9.52), "F0 | 9~32": (4.57, 6.00), "F0 | A2": (3.84, 5.85), "F1 | 9~32": (6.09, 8.73),
         "F2 | VARX-2 women": (6.09, 7.89), "F3 | none": (4.74, 7.97), "F4 | 9~32": (5.94, 8.25),
         "F2 | none": (5.88, 8.20), "HW | none": (4.78, 10.45)}  # last two: VAR-1 dummy (results_delay2), E64 M3


def win_of(inp):
    return WINS["A2" if inp == "A2+women" else inp]


def marr_x(data, end, inp):
    """log mean of marriages over the window; months after the last published one are the same month a year earlier."""
    return newlywed(extend_marr(data.marr, end), *win_of(inp))


def women_x(data, end):
    """log women 30~34, E59 'safe': before the 2023-12 projection vintage, extended by the last 12-month slope."""
    import realtime as rt
    known_to = data.index[-1]
    return rt.women_series(known_to + mo(months=LAG), known_to, pd.date_range(TRAIN_START, end, freq="MS"), "safe")


def f0(inp):
    from check import Sarimax

    class F0(Sarimax):
        def _x(self, data, end):
            x = super()._x(data, end)
            if inp == "A2+women":
                x["women"] = women_x(data, end)
            return x
    return F0(f"F0 | {inp}", None if inp == "none" else win_of(inp))


class F1:
    """Team AR2 design: log births ~ const + t/120 + 11 month dummies [+ log window] [+ log women], AR(2) errors."""

    def __init__(self, inp):
        self.inp, self.name = inp, f"F1 | {inp}"

    def _X(self, data, end):
        idx = pd.date_range(TRAIN_START, end, freq="MS")
        X = pd.DataFrame({"const": 1.0, "t": np.arange(len(idx)) / 120}, index=idx)
        for m in range(1, 12):
            X[f"m{m}"] = (idx.month == m).astype(float)
        if self.inp != "none":
            X["nw"] = marr_x(data, end, self.inp).reindex(idx)
        if self.inp == "A2+women":
            X["women"] = women_x(data, end)
        assert X.notna().all().all()
        return X

    def fit(self, data):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        y = np.log(data.births[TRAIN_START:])
        return SARIMAX(y, exog=self._X(data, y.index[-1]), order=(2, 0, 0)).fit(disp=False).params

    def predict(self, params, data, targets):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        y = np.log(data.births[TRAIN_START:])
        X = self._X(data, targets[-1])
        r = SARIMAX(y, exog=X.loc[y.index], order=(2, 0, 0)).filter(params)  # frozen coefficients, newer data
        fut = X.loc[y.index[-1] + mo(months=1):]
        return np.exp(r.forecast(len(fut), exog=fut))[targets]


class F2(e64.VarX2):
    """VAR dummy, p = 11. inp 'none' = VAR-1; windows add (1-B) log window; 'A2+women' = team VARX-2 + A2."""

    def __init__(self, inp):
        import var_model as vm
        self.vm, self.inp, self.name = vm, inp, f"F2 | {inp}"
        raw = vm.read_csv(ROOT / "var/data/monthly.csv")
        women = inp in ("A2+women", "VARX-2 women")
        self.base = vm.exog_for(vm.build_exog(raw, ["women30_34"] if women else []), "dummy")

    def _xt(self, data, end):
        if self.inp in ("none", "VARX-2 women"):
            return self.base
        return self.base.assign(nw=marr_x(data, end, self.inp).diff().reindex(self.base.index))

    def fit(self, data):
        return self.vm.Model("dummy", self._levels(data), self._xt(data, data.index[-1]), 11)

    def predict(self, state, data, targets):
        L = self._levels(data)
        steps = len(pd.date_range(L.index[-1] + mo(months=1), targets[-1], freq="MS"))
        return np.exp(state.forecast(L, self._xt(data, targets[-1]), steps)["births"])[targets]


def f3(inp):
    """E55 ridge panel; window inputs add d12 of the log window mean of each series' own marriages."""
    import run_e55 as e55
    if "nw A2" not in e55.INPUTS:
        v = pd.read_csv(e55.RAW / "kosis_api_20261110/vital_events_monthly_by_province.csv", low_memory=False)
        v = v[(v.C2_NM == "혼인건수(건)") & v.C1_NM.isin(e55.SERIES)]
        v = v.assign(t=pd.to_datetime(v.PRD_DE.astype(str), format="%Y%m"), DT=pd.to_numeric(v.DT, errors="coerce"))
        M = v.pivot_table("DT", "t", "C1_NM").asfreq("MS")
        for k, w in WINS.items():
            for s in e55.SERIES:
                e55.FEATS[s][f"nw {k}"] = e55.d12(newlywed(M[s], *w)).reindex(e55.FEATS[s].index)
            e55.INPUTS[f"nw {k}"] = e55.INPUTS["all"] + [f"nw {k}"]
    key = {"none": "all", "births only": "births"}.get(inp, f"nw {inp}")
    m = e55.Global("ridge", key, "panel")
    m.name = f"F3 | {inp}"
    return m


def f4(inp, device):
    import timesfm
    from run_e45 import STEPS, TimesFM
    m3 = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=device)

    class F4(TimesFM):
        def inputs(self, data):
            y = data.births[self.start:].to_numpy()
            if inp == "none":
                return y, None
            end = data.index[-1] + mo(months=STEPS)
            lo, hi = win_of(inp)
            cov = extend_marr(data.marr, end).rolling(hi - lo + 1).sum().shift(lo)[self.start:].to_numpy()
            if inp == "A2+women":
                cov = np.vstack([cov, np.exp(women_x(data, end))[self.start:].to_numpy()])
            assert cov.shape[-1] == len(y) + STEPS and not np.isnan(cov).any()
            return y, cov

    m = F4("3.0", lambda y, cov: m3.predict(y, STEPS, past_future_covariates=cov).forecast, TRAIN_START, x=inp != "none")
    m.name = f"F4 | {inp}"
    return m


def run(job):
    fam, inps, device = job
    models = [f4(i, device) if fam == "F4" else {"F0": f0, "F1": F1, "F2": F2, "F3": f3}[fam](i) for i in inps]
    _, _, s, p = evaluate(models, lag=LAG, paths=True)
    print(f"done {fam} {inps}", flush=True)
    return s, p


def jobs(device):
    out = [("F4", INPUTS, device)]  # GPU, one model load
    out += [("F3", [i], device) for i in ["none", "births only", "9~32", "A1", "A2"]]  # all already holds women 30~34
    out += [(f, [i], device) for f in ("F0", "F1", "F2") for i in INPUTS]
    return out + [("F2", ["VARX-2 women"], device)]


def tm_losses(P):
    ape = (P.forecast / P.actual - 1).abs() * 100
    return P.assign(ape=ape).groupby(["name", "period", "target"]).ape.mean()


def compare(tm, idx, ref, cand):
    """Point and 95% interval of target-month loss differences (ref - cand) for normal, rebound and S2."""
    d = {p: (tm.loc[ref, p] - tm.loc[cand, p]).to_numpy() for p in idx}
    draws = {p: d[p][idx[p]].mean(axis=1) for p in idx}
    draws["S2"] = (draws["normal"] + draws["rebound"]) / 2
    pt = {p: d[p].mean() for p in idx}
    pt["S2"] = (pt["normal"] + pt["rebound"]) / 2
    row = dict(ref=ref, cand=cand)
    for p, dr in draws.items():
        row[p], (row[f"{p} lo"], row[f"{p} hi"]) = pt[p], np.percentile(dr, [2.5, 97.5])
    return row


def verdict(lo, hi):
    return "낫다" if lo > 0 else "나쁘다" if hi < 0 else "구분되지 않음"


def metrics(P):
    M = e64.per_origin(P).unstack("period")
    T = pd.DataFrame({"normal": M[("mape", "normal")], "rebound": M[("mape", "rebound")]})
    T["S2"] = T.mean(axis=1)
    T["worst"] = T[["normal", "rebound"]].max(axis=1)
    T["rebound_bias"] = M[("bias", "rebound")]
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run, jobs(a.device)))
    P = pd.concat([p for _, p in res], ignore_index=True)
    hw = pd.read_csv(OUT / "e64_paths.csv", parse_dates=["origin", "target"]).query("model == 'M3'")
    P = pd.concat([P, hw.drop(columns="model").assign(name="HW | none")], ignore_index=True)
    assert P.groupby(["name", "period"]).size().unstack().eq([96, 240]).all().all(), "every model: 8x12 normal, 20x12 rebound"
    P.to_csv(OUT / "e65_paths.csv", index=False)

    T = metrics(P)
    S = pd.concat([s for s, _ in res]).pivot_table(index="name", columns="period", values="mape")
    assert np.allclose(S.normal, T.normal[S.index]) and np.allclose(S.rebound, T.rebound[S.index])  # same as harness summary
    R = pd.DataFrame([dict(name=k, normal=T.normal[k], rebound=T.rebound[k], known_normal=v[0], known_rebound=v[1]) for k, v in KNOWN.items()])
    R["max_abs_diff"] = np.maximum((R.normal - R.known_normal).abs(), (R.rebound - R.known_rebound).abs())
    R["reproduced"] = R.max_abs_diff <= .05

    # bootstrap indices shared by every comparison
    tm = tm_losses(P)
    rng = np.random.default_rng(65)
    idx = {p: e64.stationary_idx(len(tm.loc["F0 | none", p]), 6, 5000, rng) for p in ("normal", "rebound")}

    # within family: each input vs the family's none and its 9~32
    G = []
    for f in FAMS:
        names = [n for n in T.index if n.startswith(f"{f} |")]
        for ref in (f"{f} | none", f"{f} | 9~32"):
            G += [dict(family=f, kind="within", **compare(tm, idx, ref, c)) for c in names if c != ref]
    # across families: each family's best-by-S2 declared input vs F0 A2
    best = {f: T.loc[[f"{f} | {i}" for i in INPUTS if f"{f} | {i}" in T.index], "S2"].idxmin() for f in FAMS}
    best["HW"] = "HW | none"
    G += [dict(family=f, kind="across best", **compare(tm, idx, "F0 | A2", b)) for f, b in best.items() if b != "F0 | A2"]
    G += [dict(family=f, kind="across A2", **compare(tm, idx, "F0 | A2", f"{f} | A2")) for f in FAMS if f != "F0"]
    G = pd.DataFrame(G)
    G["verdict S2"] = [verdict(lo, hi) for lo, hi in zip(G["S2 lo"], G["S2 hi"])]
    G.round(4).to_csv(OUT / "e65_gains.csv", index=False)

    T.insert(0, "family", [n.split(" |")[0] for n in T.index])
    T.insert(1, "input", [n.split("| ")[1] for n in T.index])
    T["best_in_family"] = T.index.isin(best.values())
    T.round(4).to_csv(OUT / "e65_summary.csv")

    # secondary: E64 combinations with each family's A2 version
    MEM = {"M1": "F0 | A2", "M2": "F2 | A2", "M3": "HW | none", "M4": "F3 | A2", "M5": "F4 | A2"}
    key = ["period", "origin", "target", "h"]
    W = P[P.name.isin(MEM.values())].pivot_table(index=key, columns="name", values="forecast").rename(columns={v: k for k, v in MEM.items()})
    A = P.groupby(key).actual.first()
    assert W.notna().all().all() and len(W) == 12 * 28
    LF, ly = np.log(W[e64.MEMBERS]), np.log(A[W.index])
    Wt = e64.c3_weights(LF, ly)
    wmap = Wt.set_index(["period", "origin"])[e64.MEMBERS]
    C = {"C1": LF.mean(axis=1), "C2": LF[["M1", "M2", "M3", "M4"]].mean(axis=1),
         "C3": (LF * wmap.reindex(LF.index.droplevel(["target", "h"])).to_numpy()).sum(axis=1), "C4": LF.median(axis=1)}
    PC = pd.DataFrame({k: np.exp(v) for k, v in C.items()}).stack().rename("forecast").reset_index().rename(columns={"level_4": "name"})
    PC = PC.merge(A.rename("actual").reset_index(), on=key)
    E = metrics(PC)
    tmc = pd.concat([tm, tm_losses(PC)])
    for c in E.index:
        for ref in ("F0 | A2", "F0 | 9~32"):
            r = compare(tmc, idx, ref, c)
            for p in ("normal", "rebound", "S2"):
                E.loc[c, f"vs {ref} {p}"], E.loc[c, f"vs {ref} {p} lo"], E.loc[c, f"vs {ref} {p} hi"] = r[p], r[f"{p} lo"], r[f"{p} hi"]
    E.round(4).to_csv(OUT / "e65_ensemble.csv")

    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    print(T[["normal", "rebound", "S2", "worst", "rebound_bias", "best_in_family"]].round(2).to_string())
    print(G[["family", "kind", "ref", "cand", "normal", "rebound", "S2", "S2 lo", "S2 hi", "verdict S2"]].round(2).to_string(index=False))
    print(E.round(2).to_string())
    print(Wt.round(3).to_string(index=False))

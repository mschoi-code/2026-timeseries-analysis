"""E81: Chronos-2 zero-shot with the main model's marriage window 0~47 as a known future covariate.

Design in sarimax_etc/notes/decisions.md (E81). Same 6 periods and origins as E54/E60; GPU.
Run from the repo root with the chronos venv: ~/.venvs/chronos/bin/python -I analysis/e81.py
Writes analysis/e81_paths.csv, analysis/e81_summary.csv, analysis/e81_mape.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e54  # noqa: E402

rt = e54.rt
H = 14  # known_to + 1 .. origin + 12
CONTEXTS = {"2005": pd.Timestamp("2005-01-01"), "1981": pd.Timestamp("1985-01-01")}  # 0~47 window is empty before 1984-12
ORIGINS = [("official normal", o) for o in rt.NORMAL] + [
    (p, o) for p, s in rt.BLOCKS.items() for o in pd.date_range(s, periods=20, freq="MS")]


def frames(start, cov):
    ctx, fut = [], []
    for i, (p, o) in enumerate(ORIGINS):
        known_to, end = o - rt.mo(rt.PUB_LAG), o + rt.mo(12)
        idx = pd.date_range(start, known_to, freq="MS")
        c = pd.DataFrame({"item_id": i, "timestamp": idx, "target": rt.m.births[idx].to_numpy(dtype=float)})
        if cov:
            w = rt.window(0, 47, rt.extend_marr(known_to, end))
            c["marr"] = w[idx].to_numpy()
            fidx = pd.date_range(known_to + rt.mo(1), end, freq="MS")
            assert len(fidx) == H
            fut.append(pd.DataFrame({"item_id": i, "timestamp": fidx, "marr": w[fidx].to_numpy()}))
        ctx.append(c)
    ctx = pd.concat(ctx, ignore_index=True)
    assert ctx.notna().all().all()
    return ctx, (pd.concat(fut, ignore_index=True) if cov else None)


def run(pipe, start, cov, name):
    ctx, fut = frames(start, cov)
    f = pipe.predict_df(ctx, future_df=fut, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9])
    rows = []
    for i, (p, o) in enumerate(ORIGINS):
        g = f[f.item_id == i].set_index("timestamp")
        tg = pd.date_range(o + rt.mo(1), periods=12, freq="MS")
        rows.append(pd.DataFrame(dict(name=name, period=p, origin=o, target=tg, h=range(1, 13), forecast=g.loc[tg, "predictions"].to_numpy(),
                                      lo80=g.loc[tg, "0.1"].to_numpy(), hi80=g.loc[tg, "0.9"].to_numpy(), actual=rt.level[tg].to_numpy())))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    assert np.allclose(rt.m.births["2005":rt.y.index[-1]], rt.level), "births level differs from realtime.level"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu")
    P = pd.concat([run(pipe, s, cov, f"chronos2 {k} | {'0~47' if cov else 'none'}")
                   for k, s in CONTEXTS.items() for cov in (False, True)], ignore_index=True)

    MAIN = "d=1 | A2"
    e60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name == @MAIN")
    keys = ["period", "origin", "target"]
    for n, g in P.groupby("name"):
        chk = g.merge(e60, on=keys, suffixes=("", "_e60"))
        assert len(chk) == len(e60) == len(g) and np.allclose(chk.actual, chk.actual_e60), n
    A = pd.concat([P, e60.assign(name=MAIN)], ignore_index=True)
    A["ape"] = (A.forecast - A.actual).abs() / A.actual * 100
    Mt = A.groupby(["name", "period", "origin"]).ape.mean().groupby(["name", "period"]).mean().unstack("period")[e54.PERIODS]
    Mt["S6"] = Mt.mean(axis=1)
    tl = A.groupby(["name", "period", "target"]).ape.mean()

    comps = []
    for k in CONTEXTS:
        comps.append((f"covariate gain, {k}", f"chronos2 {k} | none", f"chronos2 {k} | 0~47"))
        comps.append((f"main vs chronos, {k}", MAIN, f"chronos2 {k} | 0~47"))
    rng = np.random.default_rng(81)
    rows, draws = [], {c[0]: [] for c in comps}
    for p in e54.PERIODS:
        idx = None
        for lab, base, other in comps:
            D = (tl.loc[(base, p)] - tl.loc[(other, p)]).to_numpy()
            idx = e54.stationary_idx(len(D), 6, 5000, rng) if idx is None else idx
            dm = D[idx].mean(axis=1)
            draws[lab].append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            rows.append(dict(comparison=lab, base=base, other=other, period=p, diff=D.mean(), ci_lo=lo, ci_hi=hi))
    for lab, base, other in comps:
        dm = np.mean(draws[lab], axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        rows.append(dict(comparison=lab, base=base, other=other, period="S6",
                         diff=np.mean([r["diff"] for r in rows if r["comparison"] == lab]), ci_lo=lo, ci_hi=hi))
    S = pd.DataFrame(rows)
    S["verdict"] = np.where(S.ci_lo > 0, "낫다", np.where(S.ci_hi < 0, "나쁘다", "구분되지 않음"))

    reb = P[P.period == "rebound 2023-12"]
    cov = reb.assign(inside=(reb.lo80 <= reb.actual) & (reb.actual <= reb.hi80), above=reb.actual > reb.hi80).groupby("name")[["inside", "above"]].mean() * 100
    bias = reb.assign(b=(reb.forecast / reb.actual - 1) * 100).groupby("name").b.mean()

    P.to_csv(OUT / "e81_paths.csv", index=False)
    Mt.to_csv(OUT / "e81_mape.csv")
    S.to_csv(OUT / "e81_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("same origins, targets and actuals as e60_paths.csv\n")
    print("MAPE\n", Mt.round(2).to_string())
    print("\nbase - other (target-month loss, positive = other better)\n", S.drop(columns=["base", "other"]).round(2).to_string(index=False))
    print("\nrebound 80% band: inside % / actual above band %, mean signed error %\n", cov.round(1).join(bias.round(1).rename("bias")).to_string())

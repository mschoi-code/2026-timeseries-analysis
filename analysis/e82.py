"""E82: Chronos-2 with the 0~47 window plus women 30~34, and with the A1 window (0~35), against E81's Chronos-2 + 0~47.

Design in sarimax_etc/notes/decisions.md (E82). Same origins, contexts and settings as E81.
Run from the repo root with the chronos venv: ~/.venvs/chronos/bin/python -I analysis/e82.py
Writes analysis/e82_paths.csv, analysis/e82_mape.csv, analysis/e82_summary.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e81  # noqa: E402  (ORIGINS, CONTEXTS, H, rt)

rt, H = e81.rt, e81.H
CELLS = {"0~47": dict(lo=0, hi=47, women=False), "0~47 + women": dict(lo=0, hi=47, women=True), "A1 0~35": dict(lo=0, hi=35, women=False)}


def frames(start, cell):
    ctx, fut = [], []
    for i, (p, o) in enumerate(e81.ORIGINS):
        known_to, end = o - rt.mo(rt.PUB_LAG), o + rt.mo(12)
        idx = pd.date_range(start, known_to, freq="MS")
        fidx = pd.date_range(known_to + rt.mo(1), end, freq="MS")
        allidx = idx.append(fidx)
        cov = pd.DataFrame({"marr": rt.window(cell["lo"], cell["hi"], rt.extend_marr(known_to, end)).reindex(allidx).to_numpy()}, index=allidx)
        if cell["women"]:
            cov["women"] = rt.women_series(o, known_to, allidx, "safe").to_numpy()
        c = pd.DataFrame({"item_id": i, "timestamp": idx, "target": rt.m.births[idx].to_numpy(dtype=float)})
        ctx.append(pd.concat([c, cov.loc[idx].reset_index(drop=True)], axis=1))
        fut.append(pd.concat([pd.DataFrame({"item_id": i, "timestamp": fidx}), cov.loc[fidx].reset_index(drop=True)], axis=1))
    ctx, fut = pd.concat(ctx, ignore_index=True), pd.concat(fut, ignore_index=True)
    assert ctx.notna().all().all() and fut.notna().all().all()
    return ctx, fut


def run(pipe, start, cell, name):
    ctx, fut = frames(start, CELLS[cell])
    f = pipe.predict_df(ctx, future_df=fut, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9])
    rows = []
    for i, (p, o) in enumerate(e81.ORIGINS):
        g = f[f.item_id == i].set_index("timestamp")
        tg = pd.date_range(o + rt.mo(1), periods=12, freq="MS")
        rows.append(pd.DataFrame(dict(name=name, period=p, origin=o, target=tg, h=range(1, 13), forecast=g.loc[tg, "predictions"].to_numpy(),
                                      lo80=g.loc[tg, "0.1"].to_numpy(), hi80=g.loc[tg, "0.9"].to_numpy(), actual=rt.level[tg].to_numpy())))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu")
    P = pd.concat([run(pipe, s, c, f"chronos2 {k} | {c}") for k, s in e81.CONTEXTS.items() for c in CELLS], ignore_index=True)

    old = pd.read_csv(OUT / "e81_paths.csv", parse_dates=["origin", "target"])
    keys = ["name", "period", "origin", "target"]
    chk = P.merge(old, on=keys, suffixes=("", "_e81"))
    assert len(chk) == 2 * 108 * 12 and np.allclose(chk.forecast, chk.forecast_e81, rtol=1e-6), "E81 Chronos 0~47 not reproduced"
    P = P[~P.name.str.endswith("| 0~47")]  # keep only the new cells; the 0~47 cells are E81's

    e60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name == 'd=1 | A2'")
    e61 = pd.read_csv(OUT / "e61_paths.csv", parse_dates=["origin", "target"]).query("start == '2005-01' and name == 'd=1 | A2 + women'")
    k3 = ["period", "origin", "target"]
    for n, g in P.groupby("name"):
        c = g.merge(e60, on=k3, suffixes=("", "_e60"))
        assert len(c) == len(e60) == len(g) and np.allclose(c.actual, c.actual_e60), n
    A = pd.concat([P, old[old.name.str.endswith("| 0~47")], e60.assign(name="d=1 | A2"),
                   e61.drop(columns="start").assign(name="d=1 | A2 + women")], ignore_index=True)
    A["ape"] = (A.forecast - A.actual).abs() / A.actual * 100
    Mt = A.groupby(["name", "period", "origin"]).ape.mean().groupby(["name", "period"]).mean().unstack("period")[e81.e54.PERIODS]
    Mt["S6"] = Mt.mean(axis=1)
    tl = A.groupby(["name", "period", "target"]).ape.mean()

    comps = []
    for k in e81.CONTEXTS:
        c47, cw, ca1 = f"chronos2 {k} | 0~47", f"chronos2 {k} | 0~47 + women", f"chronos2 {k} | A1 0~35"
        comps += [(f"(a) women gain, {k}", c47, cw), (f"(b) A1 vs 0~47, {k}", c47, ca1),
                  (f"(c) main vs chronos+women, {k}", "d=1 | A2", cw), (f"(d) sensitivity vs chronos+women, {k}", "d=1 | A2 + women", cw)]
    rng = np.random.default_rng(82)
    rows, draws = [], {c[0]: [] for c in comps}
    for p in e81.e54.PERIODS:
        idx = None
        for lab, base, other in comps:
            D = (tl.loc[(base, p)] - tl.loc[(other, p)]).to_numpy()
            idx = e81.e54.stationary_idx(len(D), 6, 5000, rng) if idx is None else idx
            dm = D[idx].mean(axis=1)
            draws[lab].append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            rows.append(dict(comparison=lab, period=p, diff=D.mean(), ci_lo=lo, ci_hi=hi))
    for lab, _, _ in comps:
        dm = np.mean(draws[lab], axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        rows.append(dict(comparison=lab, period="S6", diff=np.mean([r["diff"] for r in rows if r["comparison"] == lab]), ci_lo=lo, ci_hi=hi))
    S = pd.DataFrame(rows)
    S["verdict"] = np.where(S.ci_lo > 0, "낫다", np.where(S.ci_hi < 0, "나쁘다", "구분되지 않음"))

    P.to_csv(OUT / "e82_paths.csv", index=False)
    Mt.to_csv(OUT / "e82_mape.csv")
    S.to_csv(OUT / "e82_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("reproduced E81 Chronos-2 + 0~47 (both contexts); same origins, targets and actuals as e60_paths.csv\n")
    print("MAPE\n", Mt.round(2).to_string())
    print("\nbase - other (positive = other better)\n", S.round(2).to_string(index=False))

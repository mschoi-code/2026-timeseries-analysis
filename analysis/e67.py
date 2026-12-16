"""E67: score the rule "at each origin, take the E61 candidate with the lowest loss on forecasts scored by then".

Design is in sarimax_etc/notes/decisions.md (E67). Saved E59/E60/E61 paths only; nothing is refitted.
Run from the repo root: python -I analysis/e67.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e61  # noqa: E402
from e37_e38_e41 import stationary_idx  # noqa: E402

LAG = pd.DateOffset(months=2)  # realtime.PUB_LAG
SEGS = ["2017-08 start", "2019-04 start", "2020-12 start", e61.REB]  # every origin has scored forecasts before it
FIXED = {"A2": "d=1 | A2", "9~32": e61.MAIN, "none": "d=1 | none", "A2 + women": "d=1 | A2 + women"}
RULES = ("all", "recent36")
A2_FAMILY = {"d=1 | A2", "d=1 | A2 + women", "d=1 | A2 + weekdays + women"}

P = pd.concat([e61.saved(), pd.read_csv(OUT / "e61_paths.csv", parse_dates=["origin", "target"])], ignore_index=True)
P["ape"] = (P.forecast - P.actual).abs() / P.actual * 100
assert (P.groupby(["start", "name"]).size() == 108 * 12).all() and P.groupby(["start", "name"]).ngroups == 2 * len(e61.MODELS)


def pick(S, o, rule):
    """Candidate with the lowest target-month loss over saved forecasts whose target was published by origin o."""
    known = o - LAG
    v = S[S.target <= known]
    if rule == "recent36":
        v = v[v.target > known - pd.DateOffset(months=36)]
    loss = v.groupby(["name", "target"]).ape.mean().groupby("name").mean()
    assert len(loss) == len(e61.MODELS), (o, rule, len(loss))
    return loss.idxmin(), v.target.nunique()


rule_paths, picks = [], []
for s in e61.STARTS:
    S = P[P.start == s]
    for rule in RULES:
        for seg in SEGS:
            E = S[S.period == seg]
            for o in sorted(set(E.origin)):
                name, n = pick(S, o, rule)
                picks.append(dict(start=s, rule=rule, period=seg, origin=o.date(), pick=name, n_scored_targets=n))
                rule_paths.append(E[(E.name == name) & (E.origin == o)].assign(name=f"rule {rule}"))
R = pd.concat(rule_paths + [P[P.name.isin(FIXED.values()) & P.period.isin(SEGS)]], ignore_index=True)
assert (R.groupby(["start", "name", "period"]).size() == 20 * 12).all()

M = R.groupby(["start", "name", "period", "origin"]).ape.mean().groupby(["start", "name", "period"]).mean().unstack("period")[SEGS]
M["S4"] = M[SEGS].mean(axis=1)
for n, v in [("d=1 | none", 9.52), (e61.MAIN, 6.00), ("d=1 | A2", 5.85)]:
    assert abs(M.loc[("2005-01", n), e61.REB] - v) < .015, f"not reproduced: {n} {M.loc[('2005-01', n), e61.REB]:.3f} vs {v}"
print("self-checks passed (2005 rebound: d=1 none 9.52, 9~32 6.00, A2 5.85)")

rng = np.random.default_rng(67)
Pk = pd.DataFrame(picks)
summ = []
for s in e61.STARTS:
    tm = R[R.start == s].groupby(["period", "target", "name"]).ape.mean().unstack("name")
    idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in SEGS}  # shared by every comparison in this start
    for rule in RULES:
        r = dict(start=s, rule=rule, S4_rule=M.loc[(s, f"rule {rule}"), "S4"], reb_rule=M.loc[(s, f"rule {rule}"), e61.REB])
        for k, n in FIXED.items():
            r |= {f"S4_{k}": M.loc[(s, n), "S4"], f"reb_{k}": M.loc[(s, n), e61.REB]}
        for k in ("A2", "9~32"):
            for lab, ps in (("S4", SEGS), ("reb", [e61.REB])):
                diffs = [(tm.loc[p][FIXED[k]] - tm.loc[p][f"rule {rule}"]).to_numpy() for p in ps]
                draws = np.mean([d[idx[p]].mean(axis=1) for d, p in zip(diffs, ps)], axis=0)
                lo, hi = np.percentile(draws, [2.5, 97.5])
                r |= {f"d{lab}_{k}": np.mean([d.mean() for d in diffs]), f"d{lab}_{k}_lo": lo, f"d{lab}_{k}_hi": hi}
        pk = Pk[(Pk.start == s) & (Pk.rule == rule)]
        r["a2_family_share"] = pk["pick"].isin(A2_FAMILY).mean()
        r["picks"] = "; ".join(f"{k} x{v}" for k, v in pk["pick"].value_counts().items())
        lo, hi = r["dS4_A2_lo"], r["dS4_A2_hi"]
        r["vs_A2"] = "규칙이 A2 고정보다 나음" if lo > 0 else "A2 고정 성적에 선택 몫이 있음" if hi < 0 else "A2 고정과 구분되지 않음"
        lo, hi = r["dS4_9~32_lo"], r["dS4_9~32_hi"]
        r["vs_main"] = "주 모델보다 나았음" if lo > 0 else "주 모델보다 나빴음" if hi < 0 else "주 모델과 구분되지 않음"
        summ.append(r)

Sm = pd.DataFrame(summ)
h = Sm[(Sm.start == "2005-01") & (Sm.rule == "all")].iloc[0]
Sm["hypothesis_holds"] = bool(h.a2_family_share > .5 and h["dS4_9~32_lo"] > 0 and h["dreb_9~32_lo"] > 0
                              and h.dS4_A2_lo <= 0 <= h.dS4_A2_hi and h.dreb_A2_lo <= 0 <= h.dreb_A2_hi)
Sm.round(4).to_csv(OUT / "e67_summary.csv", index=False)
M.round(3).to_csv(OUT / "e67_mape.csv")
Pk.to_csv(OUT / "e67_picks.csv", index=False)

pd.set_option("display.width", 250)
print(M.round(2).to_string())
print(Sm.drop(columns="picks").round(2).T.to_string())
for _, r in Sm.iterrows():
    print(r.start, r.rule, r.picks)
print(Pk.pivot_table(index=["period", "origin"], columns=["start", "rule"], values="pick", aggfunc="first").to_string())

"""E51: share of the 2027-2031 outlook spread from model choice vs marriage path. Saved E36 outlook only.

Run from the repo root: python -I analysis/e51.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
W = pd.read_csv(OUT / "e35_e36_width.csv")
L = W.melt(id_vars=["order", "window", "year"], value_vars=["low", "hold", "high"], var_name="path", value_name="births")
L["model"] = L["order"] + " " + L["window"]
o = pd.read_csv(OUT / "e32_outlook.csv").assign(model=lambda x: x["order"] + " " + x["window"])
chk = L[L["year"] == 2031].merge(o, on=["model", "path"])
assert len(chk) == 12 and ((chk["births"] / chk["births_2031"] - 1).abs() < 1e-3).all(), "E32 2031 outlook not reproduced"

rows = []
for yr, g in L.groupby("year"):
    t = g.pivot(index="model", columns="path", values="births")
    grand = t.values.mean()
    ss_total = ((t - grand) ** 2).values.sum()
    ss_model = t.shape[1] * ((t.mean(axis=1) - grand) ** 2).sum()
    ss_path = t.shape[0] * ((t.mean(axis=0) - grand) ** 2).sum()
    ss_int = ss_total - ss_model - ss_path
    rows.append(dict(year=yr, model_pct=ss_model / ss_total * 100, path_pct=ss_path / ss_total * 100,
                     interaction_pct=ss_int / ss_total * 100, model_range_hold=t["hold"].max() - t["hold"].min(),
                     path_range_min=(t["high"] - t["low"]).min(), path_range_max=(t["high"] - t["low"]).max()))
S = pd.DataFrame(rows)
last = S.iloc[-1]
S["verdict"] = ""
S.loc[S.index[-1], "verdict"] = ("주로 시나리오에 좌우" if last.path_pct >= 50 else "주로 모델에 좌우" if last.model_pct >= 50 else "섞여 있다")
S.to_csv(OUT / "e51_shares.csv", index=False)
print("self-check passed (E32 2031 outlook reproduced)")
print(S.round(1).to_string(index=False))

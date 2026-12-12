"""E72: frozen 2026-10 forecast of the 0~47 main model next to E50's, under E50's conditions.

Run from the repo root: python -I analysis/e72.py   (one new fit per model; the file is never overwritten)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FROZEN = OUT / "e72_frozen.csv"
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
from e32_final import R  # noqa: E402  (API data through 2026-08)

assert R.y.index[-1] == pd.Timestamp("2026-08-01") and R.PUB_LAG == 2
o = pd.Timestamp("2026-10-01")
MODELS = {
    "d=1 | none": dict(spec=R.D1, calendar=False),
    "d=1 | 9~32": dict(spec=R.D1, calendar=False, kind="win", lo=9, hi=32),
    "d=1 | 0~47": dict(spec=R.D1, calendar=False, kind="win", lo=0, hi=47),
    "d=1 | 0~47 + women": dict(spec=R.D1, calendar=False, kind="win", lo=0, hi=47, women="safe"),
}
rows = []
for name, model in MODELS.items():
    res, f = R.path(None, model | dict(name=name), o)
    assert res.mle_retvals["converged"], name
    rows += [dict(name=name, origin=o.date(), target=t.date(), h=h, forecast=v, made="2026-12-11")
             for h, (t, v) in enumerate(f.items(), 1)]
new = pd.DataFrame(rows)

# the E50 models must come back unchanged before the new ones are trusted
old = pd.read_csv(OUT / "e50_frozen.csv")
chk = new.astype({"target": str}).merge(old, on=["name", "target"], suffixes=("", "_e50"))
assert len(chk) == 24 and np.allclose(chk.forecast, chk.forecast_e50, rtol=1e-6), "E50 frozen forecast not reproduced"
print("reproduced e50_frozen.csv (d=1 none, d=1 9~32)")

keep = new[new.name.str.contains("0~47")]
if FROZEN.exists():
    print(f"{FROZEN.name} exists, left unchanged")
else:
    keep.to_csv(FROZEN, index=False)
wide = new.pivot(index="target", columns="name", values="forecast")
print(wide[list(MODELS)].round(0).to_string())
print("0~47 vs 9~32, % by month:", ((wide["d=1 | 0~47"] / wide["d=1 | 9~32"] - 1) * 100).round(1).tolist())

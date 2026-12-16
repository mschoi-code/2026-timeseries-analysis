"""E26 table from saved outputs: LSTM cells as seed mean [min, max], baselines as single values.

Run from the repo root after lstm/run_e26.py: python lstm/table_e26.py
"""
from pathlib import Path

import pandas as pd

s = pd.read_csv(Path(__file__).resolve().parent / "results" / "e26_summary.csv")
s["cell"] = s.name.str.replace(r" s\d+$", "", regex=True)
g = s.groupby(["lag", "cell", "period"], sort=False)
t = g.mape.agg(["mean", "min", "max", "count"]).join(g.bias.mean().rename("bias")).reset_index()
t["mape"] = [f"{r.mean:.2f}" if r.count == 1 else f"{r.mean:.2f} [{r.min:.2f}, {r.max:.2f}]" for r in t.itertuples()]
w = t.pivot_table(index=["lag", "cell"], columns="period", values=["mape", "bias"], aggfunc="first", sort=False)
print(w.reindex(columns=[("mape", "normal"), ("mape", "rebound"), ("bias", "normal"), ("bias", "rebound")]).round(2).to_string())

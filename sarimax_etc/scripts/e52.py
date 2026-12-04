"""E52: split the 2019->2025 (and 2022->2025) marriage change, wife ages 22~39, into population size and marriage rate.

Reuses E8's single-age marriages M and women W. Run from sarimax_etc/: python -I scripts/e52.py
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))  # appended last: scripts run with python -I
sys.path.append(str(ROOT / "scripts"))
import pandas as pd  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):  # importing E8 reruns it (same outputs); keep its printout out
    from marriage_cohorts import M, W  # noqa: E402
from common import REP  # noqa: E402

BANDS = {"22~29": range(22, 30), "30~34": range(30, 35), "35~39": range(35, 40), "22~39": range(22, 40)}
r = M / W  # marriages per woman
rows = []
for y0, y1 in ((2019, 2025), (2022, 2025)):
    size = (W.loc[y1] - W.loc[y0]) * (r.loc[y0] + r.loc[y1]) / 2
    rate = (r.loc[y1] - r.loc[y0]) * (W.loc[y0] + W.loc[y1]) / 2
    for band, ages in BANDS.items():
        a = list(ages)
        dm = M.loc[y1, a].sum() - M.loc[y0, a].sum()
        s, q = size[a].sum(), rate[a].sum()
        assert abs(s + q - dm) < 1e-6 * max(1, abs(dm)), (y0, y1, band)  # symmetric split is exact
        rows.append(dict(span=f"{y0}->{y1}", band=band, marriages_0=M.loc[y0, a].sum(), marriages_1=M.loc[y1, a].sum(),
                         change=dm, size_part=s, rate_part=q, size_pct=s / dm * 100, rate_pct=q / dm * 100,
                         women_change_pct=(W.loc[y1, a].sum() / W.loc[y0, a].sum() - 1) * 100))
S = pd.DataFrame(rows)
main = S[(S.span == "2019->2025") & (S.band == "22~39")].iloc[0]
S["verdict"] = ""
v = "혼인율 상승이 주" if main.rate_pct >= 50 else "코호트 규모가 주" if main.size_pct >= 50 else "어느 쪽도 절반 미만"
if main.size_part * main.rate_part < 0:
    v += " (두 몫의 부호가 다름)"
S.loc[main.name, "verdict"] = v
S.to_csv(REP / "52_size_rate_split.csv", index=False)
print("self-check passed (size + rate = change)")
print(S.round(1).to_string(index=False))

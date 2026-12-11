"""2031 scenarios as rates: implied TFR and marriages per 1,000 women 25~34 (E22 paths, projected population).

Report only. Run from sarimax_etc/: python -I scripts/rate_scenarios.py <out.png>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "src"), str(ROOT / "scripts")]
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from kosis_check import AGES, national_rates, women  # noqa: E402

REP = ROOT / "reports"
for p in fm.findSystemFonts():
    if "malgun" in p.lower() or "nanum" in p.lower():
        fm.fontManager.addfont(p)
plt.rcParams["font.family"] = [f.name for f in fm.fontManager.ttflist if "Malgun" in f.name or "Nanum" in f.name][:1] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

R, W = national_rates(), women()
mon = pd.read_csv(ROOT / "data/raw/월간_인구동향_출생_혼인.csv", skiprows=2, header=None, names=["t", "b", "m"])
mon["yr"] = mon.t.astype(str).str[:4].astype(int)
B, M = mon.groupby("yr").b.sum(), mon.groupby("yr").m.sum()
last = mon.t.astype(str).iloc[-1][:7]

w2534 = W["25 - 29세"] + W["30 - 34세"]
w1549 = W[AGES].sum(axis=1)
expected = lambda yr: sum(R.loc[2025, a] * W.loc[yr, a] for a in AGES) / 1000  # births at 2025 age rates
implied = lambda b, yr: R.loc[2025, "합계출산율"] * (b / expected(yr)) / (B[2025] / expected(2025))

hist = range(2015, 2026)
tfr = R.loc[2015:2025, "합계출산율"]
assert abs(implied(B[2025], 2025) - tfr[2025]) < 1e-9

paths = pd.read_csv(REP / "34_scenarios_paths.csv").query("population == 'projected'")
paths["tfr"] = [implied(b, y) for b, y in zip(paths.births, paths.year)]
paths["gfr"] = paths.births / w1549.loc[paths.year].values * 1000

# marriage rate: last 12 known months over women 25~34; decline compounds -5%/yr from 2027
# shortcut: annual approximation of the monthly scenario rule in realtime.scenarios, fine for a chart
r0 = mon.m.iloc[-12:].sum() / w2534[2026] * 1000
mr_hist = (M / w2534.reindex(M.index) * 1000).loc[2015:2025]
fut = range(2026, 2032)
mr = {"hold": [r0] * 6, "decline": [r0 * 0.95 ** max(0, y - 2026) for y in fut]}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
main = ("d=1", "9~32")
for (o, w, rate), g in paths.groupby(["order", "window", "rate"]):
    is_main = (o, w) == main
    ax[0].plot(g.year, g.tfr, color="#c0392b" if rate == "hold" else "#2471a3",
               lw=2.4 if is_main else 0.9, alpha=1 if is_main else 0.45, ls="-" if is_main else "--")
ax[0].plot(list(hist), tfr.values, color="#222", lw=2.4, marker="o", ms=3)
ax[0].plot([], [], color="#c0392b", label="혼인율 유지"); ax[0].plot([], [], color="#2471a3", label="혼인율 -5%/년")
ax[0].plot([], [], color="#888", lw=2.4, label="굵은 선: 주 모델 d=1 + 9–32"); ax[0].plot([], [], color="#888", ls="--", lw=0.9, label="점선: 다른 3개 모델")
ax[0].set_title("합계출산율 (2026–31은 2025 연령별 출산율 구조로 환산)")
ax[0].legend(fontsize=8, frameon=False)
ax[1].plot(mr_hist.index, mr_hist.values, color="#222", lw=2.4, marker="o", ms=3)
ax[1].plot(list(fut), mr["hold"], color="#c0392b", lw=2.4, label="유지")
ax[1].plot(list(fut), mr["decline"], color="#2471a3", lw=2.4, label="-5%/년")
ax[1].set_title("혼인율 (25–34세 여성 1,000명당 혼인 건수)")
ax[1].legend(fontsize=8, frameon=False)
for a in ax:
    a.axvspan(2025.5, 2031.5, color="#eee", zorder=0); a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False); a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
fig.text(0.01, 0.01, f"실제: 2015–2025. 시나리오: E22 경로(추계 인구), 자료 {last}까지. 시나리오는 예측이 아니라 가정이에요.", fontsize=8, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(sys.argv[1], dpi=160)

y31 = paths[paths.year == 2031].set_index(["order", "window", "rate"])[["births", "tfr", "gfr"]]
y31["births"] = (y31.births / 1e4).round(1)
print(y31.round(3).to_string())
print("2025 actual: births", round(B[2025] / 1e4, 1), "TFR", tfr[2025], "GFR", round(B[2025] / w1549[2025] * 1000, 2))
print("marriage rate per 1,000 women 25-34:", mr_hist.round(1).to_dict(), "r0", round(r0, 1), "2031 decline", round(mr["decline"][-1], 1))

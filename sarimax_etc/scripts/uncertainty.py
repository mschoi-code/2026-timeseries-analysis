"""E25: MAPE by horizon chart, 80/95% prediction-interval coverage (normal vs rebound), fan chart at 2023-12.
Report only; rules in notes/decisions.md.

Run from sarimax_etc/: python -I scripts/uncertainty.py <horizon.png> <fan.png>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "src"), str(ROOT / "scripts")]  # appended last: scripts run with python -I
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import extend_rebound as E  # noqa: E402  (importing it swaps the API series into realtime)
import realtime as R  # noqa: E402
from common import fit  # noqa: E402

for p in fm.findSystemFonts():
    if "malgun" in p.lower() or "nanum" in p.lower():
        fm.fontManager.addfont(p)
plt.rcParams["font.family"] = [f.name for f in fm.fontManager.ttflist if "Malgun" in f.name or "Nanum" in f.name][:1] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

MAIN = dict(name="d=1 | newlywed 9~32 | no weekdays", spec=R.D1, calendar=False, kind="win", lo=9, hi=32)
NOX = dict(name="d=1 | SARIMA | no weekdays", spec=R.D1, calendar=False)
KO = {MAIN["name"]: "주 모델 (d=1 + 신혼부부 9~32)", NOX["name"]: "SARIMA (X 없음)", "seasonal naive": "seasonal naive"}
HGRP = {1: "1~3", 2: "1~3", 3: "1~3", 4: "4~6", 5: "4~6", 6: "4~6", 7: "7~9", 8: "7~9", 9: "7~9", 10: "10~12", 11: "10~12", 12: "10~12"}


def forecast(model, o, res0=None):
    """Like realtime.path, but keeps the log-scale 80/95% intervals (back-transformed)."""
    ex, known_to = R.frames(model, o)
    tr = R.y[:known_to]
    r = fit(tr, R.xo(ex), model["spec"]) if res0 is None else res0.apply(tr, exog=R.xo(ex.loc[tr.index]))
    fut = ex.loc[known_to + R.mo(1):]
    g = r.get_forecast(len(fut), exog=R.xo(fut))
    tg = pd.date_range(o + R.mo(1), periods=12, freq="MS")
    out = pd.DataFrame({"f": g.predicted_mean})
    for a in (80, 95):
        ci = g.conf_int(alpha=1 - a / 100)
        out[f"lo{a}"], out[f"hi{a}"] = ci.iloc[:, 0], ci.iloc[:, 1]
    return r, np.exp(out.loc[tg])


def rows_of(F, model, design, period, scheme, o):
    F = F[F.index <= E.LAST]
    a = R.level[F.index]
    return [dict(design=design, name=model["name"], period=period, scheme=scheme, o=o, h=h, t=t, actual=a[t], **F.loc[t].to_dict())
            for h, t in enumerate(F.index, 1)]


def run(job):
    design, lag, model = job
    R.PUB_LAG = lag
    rows = []
    for o in R.NORMAL:
        rows += rows_of(forecast(model, o)[1], model, design, "normal", "refit", o)
    res0 = None
    for o in E.ORIGINS:
        if res0 is None:
            res0, F = forecast(model, o)
            rows += rows_of(F, model, design, "rebound", "frozen", o) + rows_of(F, model, design, "rebound", "refit", o)
            continue
        rows += rows_of(forecast(model, o, res0)[1], model, design, "rebound", "frozen", o)
        rows += rows_of(forecast(model, o)[1], model, design, "rebound", "refit", o)
    return rows


def coverage(B):
    out = []
    for hg in ["all", "1~3", "4~6", "7~9", "10~12"]:
        g = B if hg == "all" else B[B.h.map(HGRP) == hg]
        for keys, s in g.groupby(["design", "name", "period", "scheme"], sort=False):
            r = dict(zip(["design", "name", "period", "scheme"], keys), h=hg, n=len(s))
            for a in (80, 95):
                above, below = s.actual > s[f"hi{a}"], s.actual < s[f"lo{a}"]
                miss = above | below
                r |= {f"cov{a}": 100 * (1 - miss.mean()), f"above{a}": 100 * above.sum() / miss.sum() if miss.any() else np.nan, f"misses{a}": int(miss.sum())}
            out.append(r)
    return pd.DataFrame(out)


def horizon_chart(path):
    H = pd.read_csv(R.REP / "34_extended_by_h.csv")
    H = H[H.scheme == "frozen"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    colors = {MAIN["name"]: "#2a78d6", NOX["name"]: "#eb6834", "seasonal naive": "#898781"}
    for name, c in colors.items():
        for design, lw, ls, suf in (("real-time (2-month lag)", 2.4, "-", "실시간"), ("deck (no lag)", 1.0, "--", "PPT")):
            s = H[(H.name == name) & (H.design == design)].set_index("h")["mean"]
            ax.plot(s.index, s.values, color=c, lw=lw, ls=ls, marker="o" if lw > 2 else None, ms=4, label=f"{KO[name]}, {suf}")
    n = H.groupby("h")["count"].first()
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("예측 거리 h (기준점 뒤 몇 달째)")
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, None)
    ax.set_title("반등기 예측 거리별 오차 (2023-12 계수 고정, 기준점 2023-12~2026-07)", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper left", frameon=False)
    fig.text(0.01, 0.005, f"채점 기준점 수: h=1 {n[1]}개, h=12 {n[12]}개 (목표 달 2026-08까지). 굵은 선 = 실시간(공표 지연 2개월), 가는 점선 = PPT(지연 0).",
             fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)


def fan_chart(B, path):
    o = pd.Timestamp("2023-12-01")
    act = R.level["2021-01":E.LAST]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, model, c in zip(axes, (MAIN, NOX), ("#2a78d6", "#eb6834")):
        F = B[(B.design == "real-time (2-month lag)") & (B.name == model["name"]) & (B.period == "rebound") & (B.scheme == "frozen") & (B.o == o)].set_index("t")
        ax.plot(act.index, act.values / 1000, color="#0b0b0b", lw=1.3, label="실제 출생")
        ax.fill_between(F.index, F.lo95 / 1000, F.hi95 / 1000, color=c, alpha=0.15, lw=0, label="95% 구간")
        ax.fill_between(F.index, F.lo80 / 1000, F.hi80 / 1000, color=c, alpha=0.30, lw=0, label="80% 구간")
        ax.plot(F.index, F.f / 1000, color=c, lw=2, label="점예측")
        ax.axvline(o, color="#898781", lw=0.8, ls=":")
        ax.text(o, 0.98, " 기준점 2023-12\n (자료는 2023-10까지)", fontsize=7.5, color="#555", va="top", transform=ax.get_xaxis_transform())
        cov = (F.actual.between(F.lo95, F.hi95)).sum()
        ax.set_title(f"{KO[model['name']]}: 95% 구간 안 {cov}/12달", fontsize=10)
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    axes[0].set_ylabel("월 출생 (천 명)")
    fig.suptitle("실시간 기준점 2023-12의 12개월 예측과 예측구간", fontsize=11)
    fig.text(0.01, 0.005, "구간은 statsmodels 모형 구간(log 척도, exp 변환)이에요. 미래 혼인 채움(전년 같은 달)과 계수 추정의 불확실성은 담지 않아요.", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)


def main():
    jobs = [(d, lag, mdl) for d, lag in E.DESIGNS.items() for mdl in (MAIN, NOX)]
    with ProcessPoolExecutor(4) as ex:
        B = pd.DataFrame([r for part in ex.map(run, jobs) for r in part])
    B.to_csv(R.REP / "37_intervals_by_origin_h.csv", index=False)

    # reproduction: frozen point forecasts equal E22, main-model 21-origin rebound MAPE equals 5.19 / 6.00
    old = pd.read_csv(R.REP / "34_extended_by_origin_h.csv", parse_dates=["o"])
    fr = B[(B.period == "rebound") & (B.scheme == "frozen")].merge(old[old.scheme == "frozen"], on=["design", "name", "o", "h"])
    assert len(fr) == len(B[(B.period == "rebound") & (B.scheme == "frozen")])
    assert np.allclose(fr.f - fr.actual, fr.err, atol=1e-6), "frozen point forecasts differ from E22"
    full = fr[fr.o.isin(E.FULL) & (fr.name == MAIN["name"])].groupby(["design", "o"]).ape.mean().groupby("design").mean()
    assert abs(full["deck (no lag)"] - 5.19) < 0.01 and abs(full["real-time (2-month lag)"] - 6.00) < 0.01, full
    print("reproduced E22 main-model rebound MAPE:", full.round(3).to_dict())

    C = coverage(B)
    C.to_csv(R.REP / "37_coverage.csv", index=False)
    pd.set_option("display.width", 220)
    for design in E.DESIGNS:
        c = C[(C.design == design)]
        print(f"\n{design}: coverage % (above = share of misses where actual > upper)\n",
              c.pivot_table(index=["name", "period", "scheme"], columns="h", values=["cov80", "cov95", "above80"], sort=False).round(0).to_string())
    horizon_chart(sys.argv[1])
    fan_chart(B, sys.argv[2])


if __name__ == "__main__":
    main()

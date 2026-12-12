"""E86: final model (d=1 + marriages 0~47 + women 30~34) - true test, model vs scenario effect, scoreboard, slide figures.

Design in sarimax_etc/notes/decisions.md (E86). No new backtests: saved forecasts only, plus one decomposition fit.
Run from the repo root: python -I analysis/e86.py   (rerun after a new KOSIS pull to score more months)
Writes analysis/e86_{scoreboard,holdout,decomp}.csv and analysis/figures/final_*.png.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e70  # noqa: E402  (R through 2026-08, scenario rates, population freeze, structure)
import econ_var as ev  # noqa: E402
import slide_style as st  # noqa: E402

R = e70.R
FINAL, MAIN = "d=1 | 0~47 + women", "d=1 | 0~47"
PERIODS = ["official normal", "2015-12 start", "2017-08 start", "2019-04 start", "2020-12 start", "rebound 2023-12"]
SHORT = ["평시", "2015-12", "2017-08", "2019-04", "2020-12", "반등기"]


# ---------------------------------------------------------------- scoreboard
def period_mape(P):
    """Origin-mean APE, then mean over origins, per name x period (same as every E-script)."""
    P = P.assign(ape=(P.forecast / P.actual - 1).abs() * 100)
    return P.groupby(["name", "period", "origin"]).ape.mean().groupby(["name", "period"]).mean().unstack("period")


def scoreboard():
    rows = []

    def add(label, group, src, per=None, normal=None, rebound=None):
        if per is not None:
            per = [float(per[p]) for p in PERIODS]
            normal, rebound = per[0], per[-1]
        rows.append(dict(model=label, group=group, source=src, normal=normal, rebound=rebound,
                         S2=(normal + rebound) / 2, S6=np.mean(per) if per else np.nan,
                         **{s: (per[i] if per else np.nan) for i, s in enumerate(SHORT)}))

    r61 = pd.read_csv(OUT / "e61_ranking.csv").query("start == '2005-01'").set_index("name")
    for name, label, group in [("d=1 | A2 + women", "최종: 0–47 + 여성", "final"),
                               ("d=1 | A2 + weekdays + women", "0–47 + 평일 + 여성", "sarimax"),
                               ("d=1 | A2", "0–47 (12-11 주 모델)", "sarimax"),
                               ("d=1 | B1 + women", "B1 창 + 여성", "sarimax"),
                               ("d=1 | 9~32", "9–32 (이전 주 모델)", "sarimax"),
                               ("d=1 | none", "SARIMA (혼인 없음)", "sarimax")]:
        add(label, group, "E61", per=r61.loc[name])
    assert abs(rows[0]["S6"] - 3.8954) < 1e-3 and abs(rows[2]["S6"] - 4.2046) < 1e-3, "E61 not reproduced"

    for f, name, label in [("e82_mape", "chronos2 1981 | 0~47 + women", "Chronos-2 + 0–47 + 여성"),
                           ("e81_mape", "chronos2 2005 | 0~47", "Chronos-2 + 0–47")]:
        add(label, "other", f[:3].upper(), per=pd.read_csv(OUT / f"{f}.csv").set_index("name").loc[name])
    for e, name, label in [("e83", "d=1 | 0~47 bagged mean", "0–47 bagging"),
                           ("e84", "d=1 | 0~47 + 0~11", "0–47 + 최근 1년 창"),
                           ("e85", "d=1 | 0~47 winsorized", "0–47 혼인 winsorizing")]:
        add(label, "sarimax", e.upper(), per=period_mape(pd.read_csv(OUT / f"{e}_paths.csv")).loc[name])

    # teammate PR #10 (feat/birth-order-split 3fcaaca, birth_order/results/segments.csv, split A+B): same six periods
    add("출생순위 분리 A+B (PR #10)", "other", "PR #10",
        per=dict(zip(PERIODS, [3.5800, 3.6927, 2.0678, 3.3311, 4.9893, 6.7254])))

    s65 = pd.read_csv(OUT / "e65_summary.csv").set_index("name")
    for name, label in [("F2 | A2+women", "VAR + 0–47 + 여성"), ("F3 | A2", "ridge 패널 + 0–47"),
                        ("F1 | A2+women", "AR2 회귀 + 0–47 + 여성"), ("F4 | A2", "TimesFM + 0–47"), ("HW | none", "Holt-Winters")]:
        add(label, "other", "E65", normal=s65.at[name, "normal"], rebound=s65.at[name, "rebound"])
    s73 = pd.read_csv(OUT / "e73_ensemble.csv").set_index("name")
    add("앙상블 (5계열 평균)", "other", "E73", normal=s73.at["main mean", "normal"], rebound=s73.at["main mean", "rebound"])
    cm = pd.read_csv(OUT / "common_metrics.csv").set_index(["model", "period"]).MAPE_pct
    add("VAR 팀 harness (PR #8)", "other", "common_metrics", normal=cm["VAR-1 dummy", "normal"], rebound=cm["VAR-1 dummy", "rebound"])
    # teammate PR #4 (feat/lstm, lstm/README.md): best LSTM by S2, births only, differenced, seed mean
    add("LSTM (PR #4)", "other", "PR #4", normal=7.46, rebound=12.28)
    add("계절 naive (전년 동월)", "naive", "common_metrics", normal=cm["naive", "normal"], rebound=cm["naive", "rebound"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- true test
def latest_pull():
    return max(p for p in ev.RAW.glob("kosis_api_*") if (p / "vital_events_monthly_by_province.csv").exists())


def holdout():
    """Sealed forecasts (fit on data through 2026-08) scored on months published after that."""
    keep, ev.KOSIS = ev.KOSIS, latest_pull()
    births = ev.vital("출생아수(명)")
    ev.KOSIS = keep
    rev = (births[:R.y.index[-1]] - R.level).dropna()
    M = pd.read_csv(OUT / "e74_monthly.csv", parse_dates=["target"])
    new = births[births.index > R.y.index[-1]]
    M = M[M.target.isin(new.index)].copy()
    naive = pd.DataFrame(dict(name="seasonal naive", target=new.index,
                              forecast=[births[t - R.mo(12)] for t in new.index]))
    H = pd.concat([M, naive], ignore_index=True)
    H["actual"] = H.target.map(births)
    H["err_pct"] = (H.forecast / H.actual - 1) * 100
    H["in80"] = ((H.lo80 <= H.actual) & (H.actual <= H.hi80)).where(H.lo80.notna())
    H["in95"] = ((H.lo95 <= H.actual) & (H.actual <= H.hi95)).where(H.lo95.notna())
    H["pull"] = latest_pull().name
    return H, rev, births


# ---------------------------------------------------------------- model vs scenario effect
def decomposition():
    """E74's split for the final model; women held at the last observed month as in E70."""
    wom = R.log_w.copy()
    wom[wom.index > e70.last] = R.log_w[e70.last]
    idx = pd.date_range(R.y.index[0], e70.end, freq="MS")

    def X(g, frozen=False):
        ext = R.m.marr.copy()
        for i, t in enumerate(e70.fut_m):
            ext[t] = e70.rate[e70.rate.index.month == t.month].iloc[0] * (1 + g) ** (i // 12 + 1) * e70.pop[e70.last]
        x = pd.DataFrame({"marr": R.window(0, 47, ext), "women": wom}).reindex(idx)
        if frozen:
            x.loc[e70.fut_m, "marr"] = x.at[e70.last, "marr"]  # no marriage information after 2026-08
        return x

    Xs = {name: X(g) for name, g in e70.rates}
    base = R.fit(R.y, Xs["low"], R.D1)
    assert base.mle_retvals["converged"]
    fut = e70.fut_m

    def annual(x):
        r = base.apply(R.y, exog=x.loc[R.y.index])
        return np.exp(r.get_forecast(len(fut), exog=x.loc[fut]).predicted_mean).groupby(fut.year).sum()

    A = e70.ACTUAL[2025]
    F0, Fh = annual(X(0.0, frozen=True)), annual(Xs["hold"])
    rows = []
    for p, x in Xs.items():
        Fp = annual(x)
        for yr in e70.YEARS:
            k = e70.structure[yr] / e70.structure[2026]
            rows.append(dict(path=p, year=yr, actual_2025=A, flow=F0[yr] - A, observed_marr=Fh[yr] - F0[yr],
                             future_marr=Fp[yr] - Fh[yr], structure=Fp[yr] * (k - 1), births=Fp[yr] * k))
    D = pd.DataFrame(rows)
    assert np.allclose(D[["actual_2025", "flow", "observed_marr", "future_marr", "structure"]].sum(axis=1), D.births, rtol=1e-9)
    ref = pd.read_csv(OUT / "e70_outlook.csv").query("order == 'd=1' and window == '0~47 + women'")
    chk = D.merge(ref, on=["path", "year"], suffixes=("", "_e70"))
    assert len(chk) == 15 and ((chk.births / chk.births_e70 - 1).abs() < 1e-6).all(), "E70 0~47 + women outlook not reproduced"
    D["model_effect"] = D.actual_2025 + D.flow + D.observed_marr  # what already-observed data implies
    D["scenario_effect"] = D.future_marr
    return D


# ---------------------------------------------------------------- figures
def figures(S, H, D, births):
    import matplotlib.pyplot as plt
    figs = []

    # 1) every model, normal vs rebound MAPE (dot plot, sorted by S2)
    T = S.sort_values("S2", ascending=False).reset_index(drop=True)
    fig, ax = st.figure("모델별 예측 오차 (MAPE %, 12개월 앞, 2005 학습·실시간)",
                        "평시 = 2016–2023 12월 기준점 8개 · 반등기 = 2023-12부터 20개 · 낮을수록 좋음",
                        size=(10, 7.2), horizontal=True)
    y = np.arange(len(T))
    for i, r in T.iterrows():
        ax.plot([r.normal, r.rebound], [i, i], color=st.GRID, lw=3, zorder=1, solid_capstyle="round")
    ax.scatter(T.normal, y, s=46, color=st.BASELINE, zorder=3, label="평시", edgecolor="white", linewidth=1.5)
    ax.scatter(T.rebound, y, s=46, color=st.NAVY, zorder=3, label="반등기", edgecolor="white", linewidth=1.5)
    f = T.index[T.group == "final"][0]
    ax.axhspan(f - 0.45, f + 0.45, color=st.MARRIAGE, alpha=0.10, lw=0, zorder=0)
    ax.set_yticks(y, [("★ " if g == "final" else "") + m for m, g in zip(T.model, T.group)])
    for t, g in zip(ax.get_yticklabels(), T.group):
        t.set_fontweight("bold" if g == "final" else "normal")
    ax.set_xlim(0, 16)
    ax.set_xlabel("MAPE (%)")
    st.legend(ax)
    figs.append(st.save(fig, "final_models_mape"))
    plt.close(fig)

    # 2) six periods for models that have them (table-like heatmap, one sequential hue)
    G = S.dropna(subset=["S6"]).sort_values("S6").reset_index(drop=True)
    V = G[SHORT + ["S6"]].values
    fig, ax = st.figure("6개 평가 구간 MAPE (%) · S6 = 여섯 구간 평균",
                        "같은 기준점·목표 월 · 진할수록 오차 큼", size=(10, 4.6))
    ax.grid(False)
    ax.imshow(V, cmap="Blues", vmin=1.5, vmax=9, aspect="auto")
    for (i, j), v in np.ndenumerate(V):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                color="white" if v > 6.5 else st.BODY, fontweight="bold" if j == V.shape[1] - 1 else "normal")
    ax.set_xticks(range(V.shape[1]), SHORT + ["S6"])
    ax.set_yticks(range(len(G)), [("★ " if g == "final" else "") + m for m, g in zip(G.model, G.group)])
    ax.axvline(V.shape[1] - 1.5, color="white", lw=3)
    ax.tick_params(length=0)
    figs.append(st.save(fig, "final_six_periods"))
    plt.close(fig)

    # 3) monthly forecast of the final model (model effect) with the true-test month
    M = pd.read_csv(OUT / "e74_monthly.csv", parse_dates=["target"]).query("name == @FINAL").set_index("target")
    a = births["2024-01":]
    fig, ax = st.figure("최종 모델 월별 예측 (2026-08까지 자료로 적합, 2026-12-11 봉인)",
                        "음영 = 80% 예측구간 · 점 = 실제 출생아 수 · 봉인 후 공표된 달이 진짜 test", size=st.WIDE)
    st.band(ax, M.index, M.lo80 / 1e4, M.hi80 / 1e4, label="80% 구간")
    ax.plot(M.index, M.forecast / 1e4, color=st.MARRIAGE, label="최종 모델 예측")
    fit_part = a[:R.y.index[-1]]
    ax.plot(fit_part.index, fit_part / 1e4, color=st.NAVY, label="실제 (학습에 쓴 달)")
    test = a[a.index > R.y.index[-1]]
    ax.plot(test.index, test / 1e4, "o", color=st.OTHER, markersize=9, markeredgecolor="white", label="실제 (진짜 test)")
    for t, v in test.items():
        e = H.query("name == @FINAL and target == @t").err_pct.iloc[0]
        ax.annotate(f"{t:%Y-%m} 실제 {v:,.0f}명\n예측 오차 {e:+.1f}%", (t, v / 1e4), xytext=(-150, -110), arrowprops=dict(arrowstyle="-", color=st.MUTED, lw=0.8),
                    textcoords="offset points", fontsize=10, color=st.BODY)
    ax.axvline(R.y.index[-1] + pd.Timedelta(days=15), color=st.MUTED, lw=1, ls=":")
    ax.set_ylabel("월 출생아 수 (만 명)")
    st.legend(ax, ncol=4)
    figs.append(st.save(fig, "final_monthly_forecast"))
    plt.close(fig)

    # 4) scenario outlook, annual, with the 80% simulation interval of the hold path
    B = pd.read_csv(OUT / "e70_bands.csv").query("order == 'd=1' and window == '0~47 + women'").set_index("path")
    act = births.groupby(births.index.year).sum()[lambda s: s.index.isin(range(2015, 2026))]
    fig, ax = st.figure("최종 모델 연간 출생아 수: 혼인 시나리오별 (만 명)",
                        "낮음·유지·높음 = 2026-08 이후 혼인 증가율 가정 · 막대 = 2031년 유지 경로 80% 시뮬레이션 구간",
                        size=st.WIDE)
    ax.plot(act.index, act / 1e4, color=st.NAVY, marker="o", markersize=5, label="실제")
    colors = {"low": st.ORANGE, "hold": st.MARRIAGE, "high": st.GREEN}
    names = {"low": "낮음", "hold": "유지", "high": "높음"}
    for p, g in D.groupby("path"):
        xs = [2025] + g.year.tolist()
        ys = [act[2025] / 1e4] + (g.births / 1e4).tolist()
        ax.plot(xs, ys, color=colors[p], marker="o", markersize=5, label=f"{names[p]} 시나리오")
        ax.text(2031.15, ys[-1], f"{names[p]} {ys[-1]:.1f}", va="center", fontsize=11, color=st.BODY)
    st.interval(ax, [2031.45], [B.at["hold", "m2_p10"] / 1e4], [B.at["hold", "m2_p90"] / 1e4], horizontal=False)
    ax.text(2031.5, B.at["hold", "m2_p90"] / 1e4, " 유지 80%", va="bottom", fontsize=10, color=st.BODY)
    ax.set_xlim(2014.5, 2032.2)
    ax.set_xticks(range(2015, 2032, 2))
    ax.set_ylabel("연간 출생아 수 (만 명)")
    st.legend(ax, ncol=4)
    figs.append(st.save(fig, "final_scenarios"))
    plt.close(fig)

    # 5) model effect vs scenario effect: 2025 -> each year, hold path parts + scenario deltas
    fig, ax = st.figure("2025년 대비 증가분 나누기 (만 명): 모델 효과 vs 시나리오 효과",
                        "흐름·관측 혼인 = 이미 본 자료로 정해지는 몫 · 미래 혼인 = 시나리오 가정 · 구조 = 가임 인구 감소",
                        size=st.WIDE)
    hold = D[D.path == "hold"].set_index("year")
    yrs = np.array(list(e70.YEARS))
    w = 0.26
    parts = [("flow", "흐름 (지금 추세)", st.BASELINE), ("observed_marr", "관측 혼인 (2026-08까지)", st.MARRIAGE)]
    bottom = np.zeros(len(yrs))
    for c, lab, col in parts:
        v = hold.loc[yrs, c].values / 1e4
        ax.bar(yrs - w, v, w * 0.92, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=1)
        bottom += v
    s = hold.loc[yrs, "structure"].values / 1e4
    ax.bar(yrs - w, s, w * 0.92, color=st.NAVY, label="구조 (인구)", edgecolor="white", linewidth=1)
    for k, (p, col) in enumerate([("low", st.ORANGE), ("high", st.GREEN)]):
        v = D[D.path == p].set_index("year").loc[yrs, "future_marr"].values / 1e4
        ax.bar(yrs + w * k, v, w * 0.92, color=col, label=f"미래 혼인: {names[p]}", edgecolor="white", linewidth=1)
    ax.axhline(0, color=st.MUTED, lw=0.8)
    ax.set_xticks(yrs)
    ax.set_ylabel("2025년 대비 (만 명)")
    st.legend(ax, ncol=3)
    figs.append(st.save(fig, "final_effects"))
    plt.close(fig)
    return figs


if __name__ == "__main__":
    S = scoreboard()
    H, rev, births = holdout()
    D = decomposition()
    S.to_csv(OUT / "e86_scoreboard.csv", index=False)
    H.to_csv(OUT / "e86_holdout.csv", index=False)
    D.to_csv(OUT / "e86_decomp.csv", index=False)
    figs = figures(S, H, D, births)

    pd.set_option("display.width", 230)
    print("1) scoreboard\n", S.drop(columns="source").round(2).sort_values("S2").to_string(index=False))
    print(f"\n2) true test, pull {H.pull.iloc[0]}; revisions through 2026-08: {(rev.abs() > 0.5).sum()} months changed, max |diff| {rev.abs().max():.0f}")
    print(H.drop(columns="pull").round(2).to_string(index=False))
    hd = D.assign(**{c: D[c] / 1e4 for c in ["flow", "observed_marr", "future_marr", "structure", "births", "model_effect"]})
    print("\n3) decomposition (10,000s)\n", hd.drop(columns=["actual_2025", "scenario_effect"]).round(2).to_string(index=False))
    print("\nfigures:", *figs, sep="\n  ")

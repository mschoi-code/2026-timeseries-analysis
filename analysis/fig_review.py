"""Slide charts for the review checks E50, E51 and E52 (Korean labels).

Reads saved CSVs only; fits nothing. E52's table is git-ignored; if it is missing run
    cd sarimax_etc && python -I scripts/e52.py
Run from the repo root:
    python -I analysis/fig_review.py
"""

import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import slide_style as ss  # noqa: E402
from fig_window import heading, panel_title, second_panel, zero_line  # noqa: E402

DATA = Path(__file__).resolve().parent
E52_TABLE = DATA.parent / "sarimax_etc" / "reports" / "52_size_rate_split.csv"
REBOUND = "rebound 2023-12"


def check(value, expected, what, decimals=2):
    assert f"{value:.{decimals}f}" == f"{expected:.{decimals}f}", f"{what}: {value} != {expected}"


def pct_p(value):
    return f"{value:+.2f}%p"


# ---------- E50 ----------

def e50_rebound():
    summary = pd.read_csv(DATA / "e50_summary.csv").set_index(["d", "rule"])
    spa = pd.read_csv(DATA / "e38_spa.csv")
    fixed = spa[spa["period"] == REBOUND].set_index("order")  # same by-target gain as E50
    # Saved values that decisions.md quotes (E50 결과).
    check(summary.loc[("d=1", "all"), "mape_selected"], 7.27, "E50 d=1 all MAPE")
    check(summary.loc[("d=1", "all"), "gain_vs_none"], 2.43, "E50 d=1 all gain")
    check(summary.loc[("d=1", "recent36"), "lo_vs_none"], -0.02, "E50 d=1 recent36 lo")
    check(summary.loc[("d=0", "all"), "gain_vs_none"], 3.29, "E50 d=0 all gain")
    check(summary.loc[("d=0", "recent36"), "gain_vs_none"], 1.92, "E50 d=0 recent36 gain")
    check(fixed.loc["d=1", "gain_9_32"], 3.80, "E38 d=1 fixed gain")
    assert (summary["lo_vs_none"] > 0).drop(("d=1", "recent36")).all()  # title: only this one is 보류

    kinds = [("none", "혼인 없음", ss.BASELINE), ("all", "고른 창 (전체 기간)", ss.MARRIAGE),
             ("recent36", "고른 창 (최근 36개월)", ss.OTHER), ("fixed", "9–32개월 고정", ss.NAVY)]
    rows = {}  # (d, kind) -> (y, mape, gain, lo, hi)
    for g, d in enumerate(["d=1", "d=0"]):
        s = summary.loc[(d, "all")]
        mapes = {"none": s["mape_none"], "fixed": s["mape_9_32"],
                 "all": s["mape_selected"], "recent36": summary.loc[(d, "recent36"), "mape_selected"]}
        for i, (kind, _, _) in enumerate(kinds):
            if kind == "none":
                gain = lo = hi = None
            elif kind == "fixed":
                f = fixed.loc[d]
                gain, lo, hi = f["gain_9_32"], f["ci_lo"], f["ci_hi"]
            else:
                r = summary.loc[(d, kind)]
                gain, lo, hi = r["gain_vs_none"], r["lo_vs_none"], r["hi_vs_none"]
            rows[(d, kind)] = (g * 5 + i, mapes[kind], gain, lo, hi)

    fig, ax = ss.figure(horizontal=True)
    right = second_panel(fig, ax, sharey=ax)
    heading(fig, "그때 자료로 창을 골라도 반등기 이득이 남음 (d=1 최근 36개월 규칙만 보류)")
    for (d, kind), (y, mape, gain, lo, hi) in rows.items():
        color = dict((k, c) for k, _, c in kinds)[kind]
        bar = ax.barh(y, mape, height=0.7, color=color)
        ss.value_labels(ax, bar, unit="%")
        if gain is None:
            continue
        ss.interval(right, [y], [lo], [hi], center=[gain], color=color)
        note = "  보류" if lo < 0 else ""
        right.text(hi, y, f"  {pct_p(gain)}{note}", va="center", ha="left", color=ss.BODY, fontsize=10)
    zero_line(right)
    ticks = [(rows[(d, k)][0], f"{d}  {label}" if k == "none" else label)
             for d in ["d=1", "d=0"] for k, label, _ in kinds]
    ax.set_yticks([y for y, _ in ticks], [t for _, t in ticks])
    ax.set_ylim(8.7, -0.7)
    ax.set_xlim(0, 11.5)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("반등기 MAPE (%)", color=ss.MUTED)
    right.tick_params(labelleft=False)
    right.set_xlim(-1.5, 8.5)
    right.set_xlabel("이득 (%p, 목표 월 기준, 95% 구간)", color=ss.MUTED)
    panel_title(ax, "반등기 MAPE")
    panel_title(right, "혼인 없음 대비 이득")
    return ss.save(fig, "e50_window_choice")


# ---------- E51 ----------

def e51_shares():
    shares = pd.read_csv(DATA / "e51_shares.csv").set_index("year")
    check(shares.loc[2031, "path_pct"], 61.4, "E51 2031 path", 1)
    check(shares.loc[2031, "model_pct"], 32.0, "E51 2031 model", 1)
    check(shares.loc[2027, "model_pct"], 99.0, "E51 2027 model", 1)
    parts = [("model_pct", "모델", ss.MARRIAGE), ("path_pct", "혼인 경로", ss.OTHER),
             ("interaction_pct", "상호작용", ss.BASELINE)]
    fig, ax = ss.figure(f"2031년 전망 차이는 주로 혼인 경로({shares.loc[2031, 'path_pct']:.0f}%), "
                        f"2027년은 거의 모델({shares.loc[2027, 'model_pct']:.0f}%)",
                        "연도별 분산의 몫 (%), 모델 4개 × 경로 3개의 이원 분산분해")
    bottom = pd.Series(0.0, index=shares.index)
    for col, label, color in parts:
        bars = ax.bar(shares.index, shares[col], bottom=bottom, width=0.62, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.0f}%" if v >= 5 else "" for v in shares[col]],
                     label_type="center", color="white" if col != "interaction_pct" else ss.BODY,
                     fontsize=11, fontweight="bold")
        bottom += shares[col]
    ax.set_xticks(shares.index)
    ax.set_ylim(0, 100)
    ax.set_ylabel("분산의 몫 (%)", color=ss.MUTED)
    ss.legend(ax, ncol=3)
    return ss.save(fig, "e51_shares")


# ---------- E52 ----------

def e52_split():
    assert E52_TABLE.exists(), f"missing {E52_TABLE}; run sarimax_etc/scripts/e52.py"
    table = pd.read_csv(E52_TABLE)
    rows = table[table["span"] == "2019->2025"].set_index("band").loc[["22~29", "30~34", "35~39", "22~39"]]
    total = rows.loc["22~39"]
    check(total["change"], 7535, "E52 change", 0)
    check(total["rate_part"], 8369, "E52 rate part", 0)
    check(total["size_part"], -834, "E52 size part", 0)
    check(total["women_change_pct"], -8.0, "E52 women change", 1)
    assert abs(rows["size_part"] + rows["rate_part"] - rows["change"]).max() < 1e-6

    fig, ax = ss.figure(f"22~39세 혼인 증가 {total['change']:+,.0f}건: 혼인율 몫 {total['rate_part']:+,.0f}, "
                        f"인구 규모 몫 {total['size_part']:+,.0f}",
                        "2019→2025 혼인 건수 변화를 여성 인구 규모 몫과 혼인율 몫으로 나눔", horizontal=True)
    zero_line(ax)
    ys = [0, 1, 2, 3.4]
    for j, (col, label, color) in enumerate([("size_part", "인구 규모 몫", ss.OTHER),
                                             ("rate_part", "혼인율 몫", ss.MARRIAGE),
                                             ("change", "실제 변화 (합)", ss.NAVY)]):
        bars = ax.barh([y + (j - 1) * 0.27 for y in ys], rows[col], height=0.25, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:+,.0f}" for v in rows[col]], padding=3, color=ss.BODY, fontsize=10)
    ax.set_yticks(ys, [f"{band}세\n(여성 {row['women_change_pct']:+.1f}%)" for band, row in rows.iterrows()])
    ax.set_ylim(4, -0.6)
    ax.set_xlim(-26000, 30000)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("2019→2025 혼인 건수 변화 (건)", color=ss.MUTED)
    ss.legend(ax, ncol=3)
    return ss.save(fig, "e52_size_rate_split")


# ---------- E53 ----------

def e53_length():
    t = pd.read_csv(DATA / "e53_length.csv")
    t = t[t["period"] == REBOUND].set_index(["order", "start"])
    check(t.loc[("d=1", 9), "mape_12"], 7.16, "E53 d=1 9~20")
    check(t.loc[("d=1", 12), "diff_12_minus_24"], -1.12, "E53 d=1 start 12 diff")
    check(t.loc[("d=0", 9), "mape_12"], 5.75, "E53 d=0 9~20")
    assert (t.loc["d=0", "ci_hi"] < 0).all()  # title: d=0 12 months better at every start
    assert not (t.loc["d=1", "ci_lo"] > 0).all() and not (t.loc["d=1", "ci_hi"] < 0).all()  # title: d=1 depends

    fig, ax = ss.figure(horizontal=True)
    right = second_panel(fig, ax, sharey=ax)
    heading(fig, "반등기: d=0은 12개월 창이 모든 시작에서 나음, d=1은 시작 시점에 따라 다름")
    for panel, d in ((ax, "d=1"), (right, "d=0")):
        none = t.loc[(d, 9), "mape_none"]
        panel.axvline(none, color=ss.BASELINE, linewidth=1.2, linestyle="--")
        panel.text(none, -0.55, f" 혼인 없음 {none:.2f}%", color=ss.MUTED, fontsize=10, va="bottom")
        for i, s in enumerate((9, 12, 14)):
            for j, (col, label, color) in enumerate([("mape_12", "12개월", ss.OTHER), ("mape_24", "24개월", ss.MARRIAGE)]):
                bar = panel.barh(i + (j - 0.5) * 0.36, t.loc[(d, s), col], height=0.34, color=color,
                                 label=label if i == 0 else None)
                ss.value_labels(panel, bar, unit="%")
        panel.set_xlim(0, 12.5)
        panel.set_xlabel("반등기 MAPE (%)", color=ss.MUTED)
        panel_title(panel, d)
    ax.set_yticks(range(3), [f"시작 {s}개월\n({s}~{s + 11} / {s}~{s + 23})" for s in (9, 12, 14)])
    ax.set_ylim(2.6, -0.8)
    right.tick_params(labelleft=False)
    ss.legend(ax, ncol=2)
    return ss.save(fig, "e53_window_length")


# ---------- E54 ----------

def e54_rules():
    s = pd.read_csv(DATA / "e54_summary.csv")
    s = s[s["period"] == REBOUND].set_index(["d", "rule"])
    fixed = pd.read_csv(DATA / "e38_spa.csv")
    fixed = fixed[fixed["period"] == REBOUND].set_index("order")
    check(s.loc[("d=1", "A"), "gain"], 3.66, "E54 d=1 A gain")
    check(s.loc[("d=1", "B"), "gain"], 1.18, "E54 d=1 B gain")
    assert (s["ci_lo"] > 0).all()  # title: every rule keeps a rebound gain

    pick = lambda d, r: s.loc[(d, r), "picks"].split(";")[0].split(" x")[0].replace("~", "–")
    kinds = [("none", "혼인 없음", ss.BASELINE), ("A", "규칙 A: 과거 예측 오차", ss.MARRIAGE),
             ("B", "규칙 B: AIC", ss.OTHER), ("fixed", "9–32개월 고정", ss.NAVY)]
    fig, ax = ss.figure(horizontal=True)
    right = second_panel(fig, ax, sharey=ax)
    heading(fig, f"격자에서 규칙으로 골라도 반등기 이득이 남음 (d=1: A {s.loc[('d=1', 'A'), 'gain']:+.2f}%p, "
                 f"B {s.loc[('d=1', 'B'), 'gain']:+.2f}%p)")
    ticks = []
    for g, d in enumerate(["d=1", "d=0"]):
        for i, (kind, label, color) in enumerate(kinds):
            y = g * 5 + i
            if kind == "none":
                mape, gain = s.loc[(d, "A"), "mape_none"], None
            elif kind == "fixed":
                f = fixed.loc[d]
                mape = s.loc[(d, "A"), "mape_none"] - f["gain_9_32_by_origin"]
                gain, lo, hi = f["gain_9_32"], f["ci_lo"], f["ci_hi"]
            else:
                r = s.loc[(d, kind)]
                mape, gain, lo, hi = r["mape_selected"], r["gain"], r["ci_lo"], r["ci_hi"]
                label = f"{label} ({pick(d, kind)})"
            bar = ax.barh(y, mape, height=0.7, color=color)
            ss.value_labels(ax, bar, unit="%")
            ticks.append((y, f"{d}  {label}" if kind == "none" else label))
            if gain is not None:
                ss.interval(right, [y], [lo], [hi], center=[gain], color=color)
                right.text(hi, y, f"  {pct_p(gain)}", va="center", ha="left", color=ss.BODY, fontsize=10)
    zero_line(right)
    ax.set_yticks([y for y, _ in ticks], [t for _, t in ticks])
    ax.set_ylim(8.7, -0.7)
    ax.set_xlim(0, 11.5)
    ax.set_xlabel("반등기 MAPE (%)", color=ss.MUTED)
    right.tick_params(labelleft=False)
    right.set_xlim(-1.5, 8.5)
    right.set_xlabel("이득 (%p, 목표 월 기준, 95% 구간)", color=ss.MUTED)
    panel_title(ax, "반등기 MAPE")
    panel_title(right, "혼인 없음 대비 이득")
    return ss.save(fig, "e54_grid_rules")


if __name__ == "__main__":
    with mpl.rc_context({"font.family": [ss.FONT, "DejaVu Sans"], "font.size": 11,
                         "axes.unicode_minus": False}):
        for make in [e50_rebound, e51_shares, e52_split, e53_length, e54_rules]:
            print(make())

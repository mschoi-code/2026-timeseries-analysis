"""Slide charts for the replication experiments E39, E40 and E44 (saved CSVs only)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import slide_style as ss  # noqa: E402

HERE = Path(__file__).resolve().parent
ARROW = {"up": "↑", "down": "↓"}
PROVINCE = {11: "Seoul", 21: "Busan", 22: "Daegu", 23: "Incheon", 24: "Gwangju",
            25: "Daejeon", 26: "Ulsan", 31: "Gyeonggi", 32: "Gangwon", 33: "Chungbuk",
            34: "Chungnam", 35: "Jeonbuk", 36: "Jeonnam", 37: "Gyeongbuk",
            38: "Gyeongnam", 39: "Jeju"}
REBOUND = "rebound 2023-12"
NORMAL = "official normal"


def read(name):
    return pd.read_csv(HERE / name)


def signed_bars(ax, y, values, colors):
    bars = ax.barh(y, values, color=colors, height=0.62)
    ss.value_labels(ax, bars, unit=" pp", signed=True)
    ax.axvline(0, color=ss.MUTED, linewidth=0.9)
    return bars


def pad_x(ax, low, high, share=0.22):
    span = high - low
    ax.set_xlim(low - share * span, high + share * span)


def rebound_line_chart(title, actual, lines, name):
    """Deck look: black actual, thin forecast lines with markers, grey rebound shade."""
    fig, ax = ss.figure(title, presented=True)
    ax.axvspan(pd.Timestamp("2023-12-01") + pd.DateOffset(days=15),
               actual.index[-1] + pd.DateOffset(days=15), color=ss.PERIOD_SHADE, zorder=0)
    ax.plot(actual / 1e3, color=ss.PRESENTED_ACTUAL, lw=2.5, label="actual")
    for label, series, color, style in lines:
        ax.plot(series / 1e3, color=color, label=label, **{"lw": 1.5, "ms": 4, **style})
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.25 * (high - low))  # headroom so the legend clears the 2021 actuals
    ax.set_ylabel("monthly births (thousands)", fontsize=13)
    ax.tick_params(labelsize=12)
    ss.legend(ax, presented=True)
    return ss.save(fig, name)


# ---------- E39: earlier turning points ----------
def e39():
    eps = read("e39_episodes.csv")
    summ = read("e39_summary.csv")
    eps["date"] = pd.to_datetime(eps["episode"])
    eps["label"] = eps["date"].dt.strftime("%Y-%m") + " " + eps["direction"].map(ARROW)
    main = eps[(eps.version == "1991-01") & (eps.order == "d=1")].sort_values("date")
    earlier, rebound = main[main.episode != "2024-07-01"], main[main.episode == "2024-07-01"]
    row = summ[(summ.version == "1991-01") & (summ.order == "d=1") & (summ.input == "9~32")
               & (summ.group == "all")].iloc[0]
    n_pos = int((earlier["gain_9~32"] > 0).sum())
    assert (len(earlier), n_pos) == (11, 3) == (row.n, row.n_gain_pos)
    assert round(rebound["gain_9~32"].iloc[0], 2) == 1.63
    late = eps[(eps.version == "2005-01") & (eps.order == "d=1") & (eps.episode == "2024-07-01")]
    assert round(late["gain_9~32"].iloc[0], 2) == 3.52

    # (a) gains at each earlier turning point, top = earliest, rebound separated below
    fig, ax = ss.figure("Marriage gain does not repeat at earlier turning points",
                        f"positive at {n_pos} of 11 earlier turning points "
                        "(d=1, marriages 9–32, training from 1991-01)",
                        size=(8.05, 5.6), horizontal=True)
    y = list(range(len(earlier))) + [len(earlier) + 0.9]
    gains = list(earlier["gain_9~32"]) + [rebound["gain_9~32"].iloc[0]]
    colors = [ss.MARRIAGE if g > 0 else ss.BASELINE for g in gains[:-1]] + [ss.REBOUND]
    signed_bars(ax, y, gains, colors)
    ax.set_yticks(y, list(earlier["label"]) + ["2024-07 ↑  rebound"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(ss.REBOUND)
    ax.axhline(len(earlier) - 0.05, color=ss.GRID, linewidth=1)
    ax.invert_yaxis()
    pad_x(ax, min(gains), max(gains))
    ax.set_xlabel("MAPE gain from marriages (pp, no marriages − marriages; > 0 = better)",
                  color=ss.MUTED)
    paths = [ss.save(fig, "e39_turning_point_gains")]

    # (b) the four turning points present under both training starts
    both = eps[(eps.order == "d=1") & eps.episode.isin(
        set(eps.loc[eps.version == "2005-01", "episode"]) - {"2024-07-01"})]
    wide = both.pivot_table(index=["date", "label"], columns="version",
                            values="gain_9~32").reset_index().sort_values("date")
    assert len(wide) == 4 and ((wide["1991-01"] > 0) == (wide["2005-01"] > 0)).all()
    fig, ax = ss.figure("Same sign under both training starts",
                        "d=1, marriages 9–32: MAPE gain at the 4 shared turning points (pp)",
                        horizontal=True)
    pos = pd.Series(range(len(wide)), dtype=float)
    for shift, version, color, text in [(-0.2, "1991-01", ss.MARRIAGE, "training from 1991-01"),
                                        (0.2, "2005-01", ss.OTHER, "training from 2005-01")]:
        bars = ax.barh(pos + shift, wide[version], height=0.38, color=color, label=text)
        ss.value_labels(ax, bars, unit=" pp", signed=True)
    ax.axvline(0, color=ss.MUTED, linewidth=0.9)
    ax.set_yticks(pos, wide["label"])
    ax.invert_yaxis()
    pad_x(ax, min(wide[["1991-01", "2005-01"]].min()), max(wide[["1991-01", "2005-01"]].max()))
    ax.set_xlabel("MAPE gain from marriages (pp; > 0 = better)", color=ss.MUTED)
    ss.legend(ax)
    paths.append(ss.save(fig, "e39_training_start_signs"))
    return paths


# ---------- E40: provinces ----------
def e40():
    prov = read("e40_provinces.csv")
    summ = read("e40_summary.csv").set_index(["period", "comparison"])
    reb = prov[prov.period == REBOUND].assign(name=lambda d: d.unit.map(PROVINCE))
    assert reb.name.notna().all() and len(reb) == 16
    main = summ.loc[(REBOUND, "none - own")]
    n_pos = int((reb.gain_none_own > 0).sum())
    assert n_pos == main.n_gain_pos == 13
    assert (round(main.mean_gain, 2), round(main.ci_lo, 2), round(main.ci_hi, 2)) == (1.54, 0.89, 2.21)
    rest = summ.loc[(REBOUND, "rest - own")]
    assert round(rest.mean_gain, 2) == -0.49 and rest.n_gain_pos == 4

    # (a) gain per province, sorted, with the mean row and its bootstrap interval
    r = reb.sort_values("gain_none_own", ascending=False)
    fig, ax = ss.figure("Own-province marriages help in most provinces",
                        f"{n_pos} of 16 provinces: rebound period MAPE gain (pp), "
                        "no marriages − own-province marriages",
                        size=(8.05, 6.2), horizontal=True)
    y = list(range(16))
    signed_bars(ax, y, r.gain_none_own, [ss.MARRIAGE if g > 0 else ss.BASELINE
                                          for g in r.gain_none_own])
    mean_y = 17
    ss.interval(ax, [mean_y], [main.ci_lo], [main.ci_hi], center=[main.mean_gain], color=ss.NAVY)
    ax.text(main.ci_hi + 0.12, mean_y,
            f"+{main.mean_gain:.2f} pp (95% {main.ci_lo:.2f}–{main.ci_hi:.2f})",
            va="center", color=ss.NAVY, fontsize=11, fontweight="bold")
    ax.axhline(16.2, color=ss.GRID, linewidth=1)
    ax.set_yticks(y + [mean_y], list(r.name) + ["mean of 16"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(ss.NAVY)
    ax.invert_yaxis()
    pad_x(ax, r.gain_none_own.min(), r.gain_none_own.max())
    ax.set_xlabel("MAPE gain (pp; > 0 = own-province marriages better)", color=ss.MUTED)
    paths = [ss.save(fig, "e40_province_gains")]

    # (b) dumbbell: own-province vs rest-of-country marriages, sorted by the difference
    r = reb.assign(diff=reb.mape_own - reb.mape_rest).sort_values("diff", ascending=False)
    assert round(r["diff"].mean(), 2) == 0.49
    fig, ax = ss.figure("National signal is at least as good as own-province marriages",
                        "rebound period MAPE (%): rest-of-country marriages lower it by "
                        f"{r['diff'].mean():.2f} pp on average",
                        size=(8.05, 6.2), horizontal=True)
    y = list(range(16))
    ax.hlines(y, r.mape_own, r.mape_rest, color=ss.BASELINE, linewidth=2, zorder=1)
    ax.scatter(r.mape_own, y, color=ss.MARRIAGE, s=48, zorder=2, label="own-province marriages")
    ax.scatter(r.mape_rest, y, color=ss.OTHER, s=48, zorder=2, label="rest-of-country marriages")
    right = max(r.mape_own.max(), r.mape_rest.max()) + 0.5
    for yi, d in zip(y, r["diff"]):
        ax.text(right, yi, f"{d:+.2f}", va="center", ha="left", fontsize=11,
                color=ss.BODY if d > 0 else ss.MUTED)
    ax.text(right, -1.0, "own − rest (pp)", va="center", ha="left", fontsize=10,
            color=ss.MUTED)
    ax.set_yticks(y, r.name)
    ax.set_ylim(15.6, -1.6)
    ax.set_xlim(min(r.mape_own.min(), r.mape_rest.min()) - 0.5, right + 1.6)
    ax.set_xticks(range(6, int(right) + 1))
    ax.set_xlabel("rebound period MAPE (%)", color=ss.MUTED)
    ss.legend(ax)
    paths.append(ss.save(fig, "e40_own_vs_rest"))

    # (c) deck-style line chart for Gyeonggi (gain closest to the 16-province mean)
    p = read("e40_paths.csv")
    p = p[p.unit == 31].assign(target=lambda d: pd.to_datetime(d.target))
    actual = p.drop_duplicates("target").set_index("target")["actual"].sort_index()["2021":]
    assert actual.index[0] == pd.Timestamp("2021-01-01")
    h12 = p[(p.period == REBOUND) & (p.h == 12)].set_index("target")
    paths.append(rebound_line_chart(
        "Gyeonggi: own-province marriages lift the rebound forecast", actual,
        [("no marriages forecast (12 months ahead)", h12[h12.input == "none"].forecast,
          ss.PRESENTED_SARIMA, {"marker": "o"}),
         ("own-province marriages 9–32 forecast (12 months ahead)",
          h12[h12.input == "own"].forecast, ss.PRESENTED_SARIMAX, {"marker": "o"})],
        "e40_gyeonggi_forecast"))
    return paths


# ---------- E44: economy ablation ----------
def e44():
    mape = read("e44_mape.csv").set_index("name")
    summ = read("e44_summary.csv")
    s = summ[(summ.order == "d=1") & (summ.period == REBOUND)].iloc[0]
    assert (round(s.gain_marr, 2), round(s.gain_marr_given_econ, 2)) == (3.52, 3.49)
    assert round(s.retained_share * 100) == 99 and round(s.gain_econ, 2) == -0.03

    # (a) MAPE by input, normal and rebound periods
    names = [("d=1 | none", "no marriages"), ("d=1 | 9~32", "marriages 9–32"),
             ("d=1 | econ", "economy"), ("d=1 | 9~32 + econ", "marriages + economy")]
    fig, ax = ss.figure("Economy adds nothing; marriages carry the rebound gain",
                        "d=1 SARIMAX, mean MAPE (%) over forecast origins (lower is better)",
                        horizontal=True)
    pos = pd.Series(range(len(names)), dtype=float)
    for shift, col, color, text in [(-0.2, NORMAL, ss.NORMAL, "normal period"),
                                    (0.2, REBOUND, ss.REBOUND, "rebound period")]:
        vals = [mape.loc[n, col] for n, _ in names]
        bars = ax.barh(pos + shift, vals, height=0.38, color=color, label=text)
        ss.value_labels(ax, bars, unit="%")
    ax.set_yticks(pos, [label for _, label in names])
    ax.invert_yaxis()
    ax.set_xlim(0, mape.loc[[n for n, _ in names], REBOUND].max() * 1.18)
    ax.set_xlabel("MAPE (%)", color=ss.MUTED)
    ss.legend(ax)
    paths = [ss.save(fig, "e44_mape_by_input")]

    # (b) the marriage gain with and without the economy, plus economy alone
    fig, ax = ss.figure(f"{s.retained_share:.0%} of the gain remains with the economy in the model",
                        "rebound period, d=1: MAPE gain (pp) from adding each input",
                        size=(8.05, 3.6), horizontal=True)
    rows = [("marriages, added to\nno-input model", s.gain_marr, ss.MARRIAGE),
            ("marriages, added to\neconomy model", s.gain_marr_given_econ, ss.MARRIAGE),
            ("economy alone", s.gain_econ, ss.BASELINE)]
    signed_bars(ax, range(3), [v for _, v, _ in rows], [c for _, _, c in rows])
    ax.set_yticks(range(3), [t for t, _, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(-0.6, 4.4)
    ax.set_xlabel("MAPE gain (pp; > 0 = better)", color=ss.MUTED)
    paths.append(ss.save(fig, "e44_gain_retained"))

    # (c) deck-style line chart: none, economy only, marriages + economy
    p = read("e44_paths.csv").assign(target=lambda d: pd.to_datetime(d.target))
    p = p[p.name.str.startswith("d=1")]
    actual = p.drop_duplicates("target").set_index("target")["actual"].sort_index()["2021":]
    assert actual.index[0] == pd.Timestamp("2021-01-01")
    h12 = p[(p.period == REBOUND) & (p.h == 12)].set_index("target")
    paths.append(rebound_line_chart(
        "Adding the economy does not move the forecast; marriages do", actual,
        [("no marriages forecast (12 months ahead)", h12[h12.name == "d=1 | none"].forecast,
          ss.PRESENTED_SARIMA, {"marker": "o"}),
         ("economy only forecast (12 months ahead)", h12[h12.name == "d=1 | econ"].forecast,
          ss.PRESENTED_OTHER, {"marker": "s", "ls": "--", "ms": 3.5}),
         ("marriages 9–32 + economy forecast (12 months ahead)",
          h12[h12.name == "d=1 | 9~32 + econ"].forecast, ss.PRESENTED_SARIMAX, {"marker": "o"})],
        "e44_rebound_forecast"))
    return paths


if __name__ == "__main__":
    for path in e39() + e40() + e44():
        print(path.name)

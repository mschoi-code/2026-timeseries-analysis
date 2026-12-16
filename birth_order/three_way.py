"""Three-way birth-order split: first <- marriages 0~47, second <- earlier first births, third+ <- earlier second births.
Each previous-order input counts only mothers in the age band that leads to the next birth (team 70% rule on ages,
shifted back by the lag window). Run from the repo root:
    python birth_order/three_way.py grid       # lag window per part, chosen on that part's normal-period MAPE (~3 min)
    python birth_order/three_way.py evaluate   # team six segments: team main vs 2-way A vs 3-way (~1 min)
    python birth_order/three_way.py housing    # apartment price lag grid in the second-birth equation, then checks (~2 min)
    python birth_order/three_way.py housing2   # the same grid in the first and third+ equations (~5 min)
    python birth_order/three_way.py structures # housing in none / second+third+ / all parts, windows locked (~2 min)
    python birth_order/three_way.py real       # robustness: CPI-deflated prices, fixed windows and a re-run grid (~5 min)
    python birth_order/three_way.py procedure  # fixed procedure: real prices, per-part grid, keep parts with p < 0.05 (~2 min)
    python birth_order/three_way.py housing_real  # real-price housing lag grid for every part (writes housing_grid_real.csv, ~2 min)
Current pipeline: grid -> evaluate -> housing_real -> procedure. The housing / housing2 / structures / real modes are the
earlier nominal-price runs, kept only so their files in results/ can be regenerated.
"""
import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "birth_order"), str(ROOT / "evaluation"), str(ROOT / "sarimax_etc" / "src")]
from harness import NORMAL, extend_marr, load, mo, newlywed  # noqa: E402
from split_sarimax import TRAIN_START, Part, window_log_mean  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "birth_order" / "results"
SECOND_START = pd.Timestamp("2005-01-01")  # MDIS microdata starts here
AGE = {"second": (28, 35), "third": (30, 37)}  # team 70% rule on 2005~2015 MDIS births by mother's age
PREV = {"second": "first", "third": "second"}
# Rules fixed before running: starts x lengths, window end <= 71 months (MDIS starts 2005, so longer lags leave
# too little training before the 2015-12 origin); lowest part MAPE on the 8 normal origins; ties within 0.05%p -> shorter.
GRID = [(a, a + L - 1) for a in (15, 18, 24, 30, 36, 42, 48) for L in (12, 24, 36, 48) if a + L - 1 <= 71]


def load_data():
    d = load()
    c = pd.read_csv(ROOT / "birth_order" / "data" / "monthly_order_age.csv", dtype={"t": str})
    c["date"] = pd.to_datetime(c.t, format="%Y.%m")
    d = d.join(c.pivot_table(index="date", columns="order", values="n", aggfunc="sum"), how="left")
    by_age = c.pivot_table(index="date", columns=["order", "age"], values="n", aggfunc="sum").fillna(0)
    return d, by_age


D, BY_AGE = load_data()


def band(part, lo, hi):
    """Mother's age at the previous birth: next-birth ages minus the lag window, in whole years."""
    a_lo, a_hi = AGE[part]
    return a_lo - math.ceil(hi / 12), a_hi - math.floor(lo / 12)


def prev_series(part, lo, hi):
    b_lo, b_hi = band(part, lo, hi)
    ages = [a for a in BY_AGE[PREV[part]].columns if b_lo <= a <= b_hi]
    return BY_AGE[PREV[part]][ages].sum(axis=1)


def make_part(part, lo, hi):
    src = prev_series(part, lo, hi)
    start = SECOND_START + mo(months=hi)
    return Part(part, lambda d, end: window_log_mean(src[: d.index[-1]], lo, hi, end).reindex(pd.date_range(start, end, freq="MS")), start)


def first_part(start=TRAIN_START):
    return Part("first", lambda d, end: newlywed(extend_marr(d.marr, end), 0, 47).reindex(pd.date_range(start, end, freq="MS")), start)


def part_mape(p, origins=NORMAL):
    e = []
    for o in origins:
        seen = D[: o - mo(months=2)]
        tg = pd.date_range(o + mo(months=1), periods=12, freq="MS")
        e.append(float((abs(p.predict(p.fit(seen), seen, tg) / D[p.target][tg] - 1)).mean() * 100))
    return np.mean(e)


def grid_job(args):
    part, lo, hi = args
    return dict(part=part, window=f"{lo}~{hi}", lo=lo, hi=hi, length=hi - lo + 1, age_band="%d~%d" % band(part, lo, hi),
                normal_mape=part_mape(make_part(part, lo, hi)))


def pick(g):
    best = g.normal_mape.min()
    return g[g.normal_mape <= best + 0.05].sort_values(["length", "normal_mape"]).iloc[0]


class Split3:
    name = "3-way split: first + second + third+"

    def __init__(self, w2, w3):
        self.parts = [first_part(), make_part("second", *w2), make_part("third", *w3)]

    def fit(self, data):
        return [p.fit(data) for p in self.parts]

    def predict(self, state, data, targets):
        return sum(p.predict(s, data, targets) for p, s in zip(self.parts, state))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:] == ["grid"]:
        jobs = [(p, lo, hi) for p in ("second", "third") for lo, hi in GRID]
        with ProcessPoolExecutor(2) as ex:
            G = pd.DataFrame(list(ex.map(grid_job, jobs)))
        G.to_csv(OUT / "three_way_grid.csv", index=False)
        for part, g in G.groupby("part"):
            print(f"\n== {part}: top 5 by normal-period MAPE of {part} births")
            print(g.sort_values("normal_mape").head(5)[["window", "age_band", "normal_mape"]].round(3).to_string(index=False))
            print("chosen:", pick(g)[["window", "age_band", "normal_mape"]].to_dict())
    elif sys.argv[1:] == ["evaluate"]:
        import evaluate_segments as E  # team six-segment loop and the 2-way versions
        G = pd.read_csv(OUT / "three_way_grid.csv")
        w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
        models = {"team": E.version("team"), "2-way A": E.version("A"), "3-way": Split3(w["second"], w["third"])}
        rows = []
        for name, m in models.items():
            if name == "3-way":
                E.d = D  # same births and marriages; "second" here is second births only (2-way uses second+)
            r = E.segs(m, E.ALL)
            r["S5"] = np.mean([v for k, v in r.items() if k != "rebound"])
            rows.append(pd.Series(r, name=name))
        T = pd.DataFrame(rows)[list(E.ALL) + ["S5"]]
        T.to_csv(OUT / "three_way_segments.csv")
        print("windows:", w)
        print(T.round(2).to_string())


# ---- housing: national apartment sales price index (Korea Real Estate Board), lags >= 15 so values are always observed
HOUSE = pd.read_csv(ROOT / "birth_order" / "data" / "apt_price_index.csv", parse_dates=["date"]).set_index("date").apt_price_index
HGRID = [(a, a + L - 1) for a in (15, 18, 21, 24, 30, 36) for L in (6, 12, 24)]


def house_input(lo, hi):
    return lambda d, end: window_log_mean(HOUSE[: d.index[-1]], lo, hi, end)


def second_with_house(w2, hw):
    p = make_part("second", *w2)
    p.extra = {"house": house_input(*hw)}
    return p


def house_job(args):
    w2, hw = args
    return dict(window=f"{hw[0]}~{hw[1]}", lo=hw[0], hi=hw[1], length=hw[1] - hw[0] + 1, normal_mape=part_mape(second_with_house(w2, hw)))


class Split3H(Split3):
    name = "3-way + housing"

    def __init__(self, w2, w3, hw):
        super().__init__(w2, w3)
        self.parts[1] = second_with_house(w2, hw)


if __name__ == "__main__" and sys.argv[1:] == ["housing"]:
    import evaluate_segments as E
    G = pd.read_csv(OUT / "three_way_grid.csv")
    w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
    base = part_mape(make_part("second", *w["second"]))
    with ProcessPoolExecutor(2) as ex:
        H = pd.DataFrame(list(ex.map(house_job, [(w["second"], hw) for hw in HGRID])))
    H.to_csv(OUT / "housing_grid.csv", index=False)
    print(f"second-birth normal MAPE without housing: {base:.3f}")
    print(H.sort_values("normal_mape").head(6)[["window", "normal_mape"]].round(3).to_string(index=False))
    best = pick(H)
    hw = (int(best.lo), int(best.hi))
    st = second_with_house(w["second"], hw).fit(D[: pd.Timestamp("2023-10-01")])
    print(f"chosen lag {hw}: coef {st.params['house']:.3f} (se {st.bse['house']:.3f}), fit to 2023-10")
    E.d = D
    rows = []
    for name, m in {"3-way": Split3(w["second"], w["third"]), "3-way + housing": Split3H(w["second"], w["third"], hw)}.items():
        r = E.segs(m, E.ALL)
        r["S5"] = np.mean([v for k, v in r.items() if k != "rebound"])
        rows.append(pd.Series(r, name=name))
    T = pd.DataFrame(rows)[list(E.ALL) + ["S5"]]
    T.to_csv(OUT / "housing_segments.csv")
    print(T.round(2).to_string())


def part_with_house(part, w, hw):
    # the price index starts 2003-11, so the first-birth equation starts once the price window is complete
    p = first_part(max(TRAIN_START, HOUSE.index[0] + mo(months=hw[1]))) if part == "first" else make_part(part, *w[part])
    p.extra = {"house": house_input(*hw)}
    return p


def house_job2(args):
    part, w, hw = args
    return dict(part=part, window=f"{hw[0]}~{hw[1]}", lo=hw[0], hi=hw[1], length=hw[1] - hw[0] + 1,
                normal_mape=part_mape(part_with_house(part, w, hw)))


class Split3Any(Split3):
    """3-way split with housing in any subset of parts: houses = {part: (lo, hi)}."""

    def __init__(self, w, houses, name):
        super().__init__(w["second"], w["third"])
        self.name = name
        for i, part in enumerate(("first", "second", "third")):
            if part in houses:
                self.parts[i] = part_with_house(part, w, houses[part])


if __name__ == "__main__" and sys.argv[1:] == ["housing2"]:
    import evaluate_segments as E
    from scipy.stats import norm
    G = pd.read_csv(OUT / "three_way_grid.csv")
    w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
    base = {"first": part_mape(first_part()), "third": part_mape(make_part("third", *w["third"]))}
    with ProcessPoolExecutor(2) as ex:
        H = pd.DataFrame(list(ex.map(house_job2, [(p, w, hw) for p in ("first", "third") for hw in HGRID])))
    H.to_csv(OUT / "housing_grid_first_third.csv", index=False)
    chosen = {}
    for part, g in H.groupby("part"):
        print(f"\n== {part}: normal MAPE without housing {base[part]:.3f}")
        print(g.sort_values("normal_mape").head(5)[["window", "normal_mape"]].round(3).to_string(index=False))
        b = pick(g); hw = (int(b.lo), int(b.hi))
        st = part_with_house(part, w, hw).fit(D[: pd.Timestamp("2023-10-01")])
        c, se = st.params["house"], st.bse["house"]
        chosen[part] = (hw, c, se, 2 * norm.sf(abs(c / se)))
        print(f"chosen {hw}: coef {c:.3f} (se {se:.3f}), p = {chosen[part][3]:.3f}")
    E.d = D
    models = {"3-way": {}, "3-way + housing(first)": {"first": chosen["first"][0]}, "3-way + housing(third+)": {"third": chosen["third"][0]}}
    rows = []
    for name, houses in models.items():
        r = E.segs(Split3Any(w, houses, name), E.ALL)
        r["S5"] = np.mean([v for k, v in r.items() if k != "rebound"])
        rows.append(pd.Series(r, name=name))
    T = pd.DataFrame(rows)[list(E.ALL) + ["S5"]]
    T.to_csv(OUT / "housing_first_third_segments.csv")
    print(T.round(2).to_string())


if __name__ == "__main__" and sys.argv[1:] == ["structures"]:
    # Rule fixed before running: among variants whose every housing coefficient has p < 0.05, the lowest S5 wins;
    # the rebound is read after choosing. Windows locked from the per-part grids (sequential selection).
    import evaluate_segments as E
    from scipy.stats import norm
    G = pd.read_csv(OUT / "three_way_grid.csv")
    w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
    H2 = pd.read_csv(OUT / "housing_grid.csv")
    H13 = pd.read_csv(OUT / "housing_grid_first_third.csv")
    hw = {"second": tuple(int(v) for v in pick(H2)[["lo", "hi"]])}
    hw.update({p: tuple(int(v) for v in pick(g)[["lo", "hi"]]) for p, g in H13.groupby("part")})
    pv = {}
    for part in ("first", "second", "third"):
        st = part_with_house(part, w, hw[part]).fit(D[: pd.Timestamp("2023-10-01")])
        pv[part] = 2 * norm.sf(abs(st.params["house"] / st.bse["house"]))
    variants = {"none": {}, "second + third+": {k: hw[k] for k in ("second", "third")}, "all": dict(hw)}
    E.d = D
    rows = []
    for name, houses in variants.items():
        r = E.segs(Split3Any(w, houses, name), E.ALL)
        r["S5"] = np.mean([v for k, v in r.items() if k != "rebound"])
        r["max housing p"] = max([pv[k] for k in houses], default=np.nan)
        r["eligible (all p < 0.05)"] = all(pv[k] < 0.05 for k in houses)
        rows.append(pd.Series(r, name=name))
    T = pd.DataFrame(rows)[list(E.ALL) + ["S5", "max housing p", "eligible (all p < 0.05)"]]
    T.to_csv(OUT / "housing_structures.csv")
    print("housing windows:", hw, " p-values:", {k: round(v, 3) for k, v in pv.items()})
    print(T.round(3).to_string())
    print("chosen:", T[T["eligible (all p < 0.05)"]].S5.idxmin())


if __name__ == "__main__" and sys.argv[1:] == ["real"]:
    # Robustness only, decided before running: does not change what is adopted.
    import evaluate_segments as E
    from scipy.stats import norm
    CPI = pd.read_csv(ROOT / "birth_order" / "data" / "cpi.csv", parse_dates=["date"]).set_index("date").cpi
    nominal = HOUSE.copy()
    real = (nominal / CPI.reindex(nominal.index) * 100).dropna()
    G = pd.read_csv(OUT / "three_way_grid.csv")
    w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
    hw = {"second": tuple(int(v) for v in pick(pd.read_csv(OUT / "housing_grid.csv"))[["lo", "hi"]])}
    hw.update({p: tuple(int(v) for v in pick(g)[["lo", "hi"]]) for p, g in pd.read_csv(OUT / "housing_grid_first_third.csv").groupby("part")})
    rows = []
    for label, series in (("nominal", nominal), ("real", real)):
        HOUSE = series  # read by house_input at call time; forked workers inherit it
        for part in ("first", "second", "third"):
            st = part_with_house(part, w, hw[part]).fit(D[: pd.Timestamp("2023-10-01")])
            c, se = st.params["house"], st.bse["house"]
            rows.append(dict(prices=label, part=part, window="%d~%d" % hw[part], coef=c, se=se, p=2 * norm.sf(abs(c / se))))
    C = pd.DataFrame(rows)
    print("== fixed windows: housing coefficient (fit to 2023-10)")
    print(C.round(3).to_string(index=False))
    with ProcessPoolExecutor(2) as ex:  # HOUSE is now the real series
        R = pd.DataFrame(list(ex.map(house_job2, [(p, w, h) for p in ("first", "second", "third") for h in HGRID])))
    R.to_csv(OUT / "housing_grid_real.csv", index=False)
    print("\n== grid with real prices: chosen window per part (nominal choice in brackets)")
    for part, g in R.groupby("part"):
        b = pick(g)
        top = ", ".join(f"{r.window} {r.normal_mape:.3f}" for r in g.sort_values("normal_mape").head(3).itertuples())
        print(f"{part}: {b.window} (nominal {hw[part][0]}~{hw[part][1]}); top 3: {top}")
    E.d = D
    T = []
    for label, series in (("nominal", nominal), ("real", real)):
        HOUSE = series
        r = E.segs(Split3Any(w, {k: hw[k] for k in ("second", "third")}, label), E.ALL)
        r["S5"] = np.mean([v for k, v in r.items() if k != "rebound"])
        T.append(pd.Series(r, name=f"second + third+ housing, {label}"))
    T = pd.DataFrame(T)[list(E.ALL) + ["S5"]]
    C.to_csv(OUT / "housing_real_coefs.csv", index=False)
    T.to_csv(OUT / "housing_real_segments.csv")
    print("\n== second + third+ housing, fixed windows")
    print(T.round(2).to_string())


if __name__ == "__main__" and sys.argv[1:] == ["housing_real"]:
    CPI = pd.read_csv(ROOT / "birth_order" / "data" / "cpi.csv", parse_dates=["date"]).set_index("date").cpi
    HOUSE = (HOUSE / CPI.reindex(HOUSE.index) * 100).dropna()  # forked workers inherit the real series
    G = pd.read_csv(OUT / "three_way_grid.csv")
    w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
    with ProcessPoolExecutor(2) as ex:
        R = pd.DataFrame(list(ex.map(house_job2, [(p, w, h) for p in ("first", "second", "third") for h in HGRID])))
    R.to_csv(OUT / "housing_grid_real.csv", index=False)
    for part, g in R.groupby("part"):
        top = ", ".join(f"{r.window} {r.normal_mape:.3f}" for r in g.sort_values("normal_mape").head(3).itertuples())
        print(f"{part}: chosen {pick(g).window}; top 3: {top}")


if __name__ == "__main__" and sys.argv[1:] == ["procedure"]:
    # 1 real prices; 2 per-part lag grid (housing_grid_real.csv); 3 keep housing in a part if p < 0.05 (fit to 2023-10);
    # 4 adopt if total S5 improves over no housing; 5 read the rebound once.
    import evaluate_segments as E
    from scipy.stats import norm
    CPI = pd.read_csv(ROOT / "birth_order" / "data" / "cpi.csv", parse_dates=["date"]).set_index("date").cpi
    HOUSE = (HOUSE / CPI.reindex(HOUSE.index) * 100).dropna()
    G = pd.read_csv(OUT / "three_way_grid.csv")
    w = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in G.groupby("part")}
    R = pd.read_csv(OUT / "housing_grid_real.csv")
    hw = {p: (int(pick(g).lo), int(pick(g).hi)) for p, g in R.groupby("part")}
    rows = []
    for part in ("first", "second", "third"):
        st = part_with_house(part, w, hw[part]).fit(D[: pd.Timestamp("2023-10-01")])
        c, se = st.params["house"], st.bse["house"]
        rows.append(dict(part=part, window="%d~%d" % hw[part], coef=c, se=se, p=2 * norm.sf(abs(c / se))))
    P = pd.DataFrame(rows)
    keep = {r.part: hw[r.part] for r in P.itertuples() if r.p < 0.05}
    print("== step 3: per-part housing (real prices, real-grid windows)")
    print(P.round(3).to_string(index=False))
    print("kept:", keep)
    E.d = D
    T = []
    for name, houses in (("none", {}), ("procedure", keep)):
        r = E.segs(Split3Any(w, houses, name), E.ALL)
        r["S5"] = np.mean([v for k, v in r.items() if k != "rebound"])
        T.append(pd.Series(r, name=name))
    T = pd.DataFrame(T)[list(E.ALL) + ["S5"]]
    P.to_csv(OUT / "procedure_coefs.csv", index=False)
    T.to_csv(OUT / "procedure_segments.csv")
    print("\n== step 4-5")
    print(T.round(2).to_string())
    print("adopted:", bool(keep) and T.loc["procedure", "S5"] < T.loc["none", "S5"])

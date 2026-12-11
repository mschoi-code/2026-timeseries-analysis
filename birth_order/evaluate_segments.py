"""Team six-segment evaluation (2-month publication lag): official normal (8 December origins, refit) + four frozen 20-origin
segments (2015-12, 2017-08, 2019-04, 2020-12 starts) + rebound (frozen at 2023-12). Run from the repo root:
    python birth_order/evaluate_segments.py          # team main vs split vs split + policy cash
    python birth_order/evaluate_segments.py grid     # second+ window grid on the 5 pre-rebound segments only
"""
import itertools
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "birth_order"), str(ROOT / "evaluation"), str(ROOT / "sarimax_etc" / "src")]
from harness import NORMAL, extend_marr, mo, newlywed  # noqa: E402
from split_sarimax import TRAIN_START, Part, Split, load_all, policy  # noqa: E402
from check import Sarimax  # noqa: E402

warnings.filterwarnings("ignore")
d = load_all()
PRE = {"official normal": None, **{f"{s} start": pd.date_range(s, periods=20, freq="MS") for s in ("2015-12", "2017-08", "2019-04", "2020-12")}}
ALL = {**PRE, "rebound": pd.date_range("2023-12", periods=20, freq="MS")}


def segs(m, segments):
    out = {}
    for name, origins in segments.items():
        mp, st = [], None
        for o in (NORMAL if origins is None else origins):
            seen = d[: o - mo(months=2)]
            if origins is None or st is None:
                st = m.fit(seen)
            tg = pd.date_range(o + mo(months=1), periods=12, freq="MS")
            mp.append(float((abs(m.predict(st, seen, tg) / d.births[tg] - 1)).mean() * 100))
        out[name] = np.mean(mp)
    return out


def split(lo=36, hi=59, driver="first", with_policy=False):
    m = Split(lo, hi, driver=driver)
    m.name = f"split: first <- marr 0~47, second+ <- {driver} {lo}~{hi}" + (" + policy cash" if with_policy else "")
    m.first = Part("first", lambda d_, end: newlywed(extend_marr(d_.marr, end), 0, 47).reindex(
        pd.date_range(TRAIN_START, end, freq="MS")), extra={"cash": policy("first")} if with_policy else None)
    m.second.extra = {"cash": policy("second")} if with_policy else {}
    return m


def main_job(k):
    m = [Sarimax("team main: total <- marr 0~47", (0, 47)), split(), split(with_policy=True)][k]
    r = segs(m, ALL)
    r["S5"] = np.mean([v for n, v in r.items() if n != "rebound"])
    r["model"] = m.name
    return r


def grid_job(w):
    driver, lo, hi = w
    r = segs(split(lo, hi, driver), PRE)
    r["S5"] = np.mean(list(r.values()))
    r["window"] = f"{driver} {lo}~{hi}"
    return r


if __name__ == "__main__":
    out = ROOT / "birth_order" / "results"
    out.mkdir(exist_ok=True)
    if sys.argv[1:] == ["grid"]:
        grid = [("marr", lo, hi) for lo, hi in itertools.product((15, 24, 36, 48), (59, 71, 83, 95, 107, 119)) if hi - lo >= 23]
        grid += [("first", lo, hi) for lo, hi in ((15, 38), (15, 50), (21, 45), (24, 47), (24, 59), (36, 59))]
        with ProcessPoolExecutor(2) as ex:
            G = pd.DataFrame(list(ex.map(grid_job, grid))).sort_values("S5")
        G.to_csv(out / "second_window_grid.csv", index=False)
        print(G.round(2).to_string(index=False))
    else:
        with ProcessPoolExecutor(2) as ex:
            T = pd.DataFrame(list(ex.map(main_job, range(3)))).set_index("model")
        T.to_csv(out / "segments.csv")
        print(T[list(ALL) + ["S5"]].round(2).to_string())

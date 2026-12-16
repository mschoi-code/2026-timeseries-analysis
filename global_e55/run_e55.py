"""E55: ridge / LSTM / Transformer on high-dimensional monthly inputs, trained on the national series or a province panel.

Cells: model {ridge, lstm, tf} x input {births, marr, all} x unit {national, panel}; deep cells use seeds 0-4.
Fixed spec, no tuning (declared in sarimax_etc/notes/decisions.md on the analysis branch). Baselines run in the same call.

Run from the repo root:
    python -I global_e55/run_e55.py [--smoke] [--cells SUBSTR ...] [--workers N]   # writes global_e55/results/
    python -I global_e55/run_e55.py --table                                       # table from saved results
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "evaluation"))
from harness import TRAIN_START, evaluate, load, mo  # noqa: E402

RAW = ROOT / "sarimax_etc/data/raw"
OUT = ROOT / "global_e55/results"
WIN, OUT_H, HID = 36, 14, 32  # 14 steps cover targets at lag 2 (h = 3..14 after the last observation)
LR, WD, EPOCHS, PATIENCE, VAL = 1e-3, 1e-4, 1000, 50, 12
ALPHAS = 10.0 ** np.arange(-2, 4)
PROVINCES = ["서울특별시", "부산광역시", "대구광역시", "인천광역시", "광주광역시", "대전광역시", "울산광역시", "경기도",
             "강원특별자치도", "충청북도", "충청남도", "전북특별자치도", "전라남도", "경상북도", "경상남도", "제주특별자치도"]
SERIES = ["전국"] + PROVINCES  # 세종 and 전남광주통합특별시 left out as in E40
KINDS = {"출생아수(명)": "b", "혼인건수(건)": "m", "이혼건수(건)": "dv", "사망자수(명)": "dt"}
ECON = {"base_rate": False, "loan_rate_mortgage_new": False, "household_loans_depository": True,
        "house_price_kb_national": True, "house_price_kb_seoul": True, "cpi": True}  # True: take logs first
INPUTS = {"births": ["b"], "marr": ["b", "m"]}
MODELS, UNITS = ("ridge", "lstm", "tf"), ("national", "panel")
torch.set_num_threads(1)


def d12(s):
    return s - s.shift(12)


def build():
    """Per-series monthly features (12-month differences; logs for counts and levels) on one month index."""
    v = pd.read_csv(RAW / "kosis_api_20261110/vital_events_monthly_by_province.csv", low_memory=False)
    v = v[v.C2_NM.isin(KINDS) & v.C1_NM.isin(SERIES)]
    v = v.assign(t=pd.to_datetime(v.PRD_DE.astype(str), format="%Y%m"), DT=pd.to_numeric(v.DT, errors="coerce"))
    vital = v.pivot_table("DT", "t", ["C1_NM", "C2_NM"]).asfreq("MS")

    e = pd.read_csv(RAW / "ecos_20261110/ecos_monthly.csv")
    e = e[e.series.isin(ECON)].assign(t=lambda x: pd.to_datetime(x.month.astype(str), format="%Y%m"))
    e = e.pivot_table("value", "t", "series").asfreq("MS")
    nat = pd.DataFrame({k: d12(np.log(e[k]) if lg else e[k]) for k, lg in ECON.items()})

    lab = pd.read_csv(RAW / "kosis_api_20261110/labor_force_by_sex_age_monthly.csv", low_memory=False)
    lab = lab[(lab.ITM_NM == "고용률") & lab.C1_NM.isin(["남자", "여자"]) & lab.C2_NM.isin(["25 - 29세", "30 - 34세", "35 - 39세"])]
    lab = lab.assign(t=pd.to_datetime(lab.PRD_DE.astype(str), format="%Y%m"), k="emp " + lab.C1_NM + " " + lab.C2_NM)
    for k, s in lab.pivot_table("DT", "t", "k").asfreq("MS").items():
        nat[k] = d12(s)

    p = pd.read_csv(ROOT / "data/성_및_연령별_추계인구_1세별_5세별_전국.csv", header=[0, 1, 2])
    w = p[p.iloc[:, 0] == "30 - 34세"].iloc[0, 1:].astype(float)
    w.index = pd.to_datetime([f"{c[2]}-07-01" for c in w.index])  # annual value placed mid-year, then interpolated
    lw = np.log(w).reindex(pd.date_range(w.index[0], w.index[-1], freq="MS")).interpolate()
    nat["women 30-34"] = d12(lw)

    idx = vital.index
    feats = {}
    for s in SERIES:
        f = pd.DataFrame({a: d12(np.log(vital[(s, k)])) for k, a in KINDS.items()}, index=idx)
        f["sin"], f["cos"] = np.sin(2 * np.pi * idx.month / 12), np.cos(2 * np.pi * idx.month / 12)
        feats[s] = f.join(nat.reindex(idx))
    return feats


FEATS = build()
NAT_COLS = [c for c in FEATS["전국"].columns if c not in KINDS.values() and c not in ("sin", "cos")]
INPUTS["all"] = list(KINDS.values()) + NAT_COLS


class Net(nn.Module):
    def __init__(self, kind, n_in):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.body = nn.LSTM(n_in, HID, batch_first=True)
        else:
            self.inp, self.pos = nn.Linear(n_in, HID), nn.Parameter(torch.zeros(WIN, HID))
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(HID, 4, 64, 0.1, batch_first=True), 2)
        self.head = nn.Linear(HID, OUT_H)

    def forward(self, x):
        h = self.body(x)[1][0][-1] if self.kind == "lstm" else self.body(self.inp(x) + self.pos)[:, -1]
        return self.head(h)


class Global:
    def __init__(self, model, inp, unit, seed=0, epochs=EPOCHS):
        self.model, self.inp, self.unit, self.seed, self.epochs = model, inp, unit, seed, epochs
        self.cell = f"{model} {inp} {unit}"
        self.name = self.cell if model == "ridge" else f"{self.cell} s{seed}"
        self.series = SERIES if unit == "panel" else ["전국"]
        self.cols = ["sin", "cos"] + INPUTS[inp]

    def _frame(self, s, last, st):
        f = FEATS[s].loc[:last, self.cols].copy()
        for c in INPUTS[self.inp]:
            f[c] = (f[c] - st[s][c][0]) / st[s][c][1]
        if self.unit == "panel":  # series one-hot
            for k in SERIES:
                f[k] = float(k == s)
        return f

    def _window(self, f, t):
        return f.loc[t - mo(months=WIN - 1):t].to_numpy(np.float32)

    def fit(self, data):
        last = data.index[-1]
        st = {s: {c: (FEATS[s].loc[TRAIN_START:last, c].mean(), FEATS[s].loc[TRAIN_START:last, c].std()) for c in INPUTS[self.inp]}
              for s in self.series}
        X, Y, T = [], [], []
        ends = pd.date_range(TRAIN_START + mo(months=WIN - 1), last - mo(months=OUT_H), freq="MS")
        for s in self.series:
            f = self._frame(s, last, st)
            for t in ends:
                x, y = self._window(f, t), f.b.loc[t + mo(months=1):t + mo(months=OUT_H)].to_numpy(np.float32)
                if not (np.isnan(x).any() or np.isnan(y).any()):
                    X.append(x), Y.append(y), T.append(t)
        X, Y, T = np.stack(X), np.stack(Y), pd.DatetimeIndex(T)
        va = T >= ends[-VAL]  # last 12 window ends, every series
        assert va.sum() >= VAL and (~va).sum() >= 2 * VAL, f"{self.name}: too few samples ({len(T)})"
        net = self._ridge(X, Y, va) if self.model == "ridge" else self._train(X, Y, va)
        return net, st

    def _ridge(self, X, Y, va):
        A = np.c_[X.reshape(len(X), -1), np.ones(len(X))]
        pen = np.r_[np.ones(A.shape[1] - 1), 0.0]  # intercept not penalised

        def solve(a, rows):
            return np.linalg.solve(A[rows].T @ A[rows] + a * np.diag(pen), A[rows].T @ Y[rows])
        err = [np.mean((A[va] @ solve(a, ~va) - Y[va]) ** 2) for a in ALPHAS]
        return solve(ALPHAS[int(np.argmin(err))], np.ones(len(A), bool))

    def _train(self, X, Y, va):
        dev = "cuda" if self.unit == "panel" and torch.cuda.is_available() else "cpu"
        X, Y = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
        tr, va = torch.tensor(~va, device=dev), torch.tensor(va, device=dev)
        torch.manual_seed(self.seed)
        net = Net(self.model, X.shape[2]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        best, best_sd, wait = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            opt.zero_grad()
            nn.functional.mse_loss(net(X[tr]), Y[tr]).backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(net(X[va]), Y[va]).item()
            if v < best:
                best, best_sd, wait = v, {k: t.detach().clone() for k, t in net.state_dict().items()}, 0
            elif (wait := wait + 1) >= PATIENCE:
                break
        net.load_state_dict(best_sd)
        return net.cpu().eval()

    def predict(self, state, data, targets):
        net, st = state
        last = data.index[-1]
        x = self._window(self._frame("전국", last, st), last)
        assert not np.isnan(x).any(), f"{self.name}: NaN input at {last:%Y-%m}"
        if self.model == "ridge":
            z = np.r_[x.ravel(), 1.0] @ net
        else:
            with torch.no_grad():
                z = net(torch.tensor(x)[None])[0].numpy()
        m, s = st["전국"]["b"]
        ly = np.log(data.births).copy()
        for t, v in zip(pd.date_range(last + mo(months=1), periods=OUT_H, freq="MS"), z * s + m):
            ly[t] = v + ly[t - mo(months=12)]  # past 12 steps this uses earlier forecasts
        return np.exp(ly[targets])


def run(job):
    model, inp, unit, seed, epochs = job
    t0 = time.time()
    res = evaluate([Global(model, inp, unit, seed, epochs)], lag=2, data=DATA)
    print(f"{Global(model, inp, unit, seed).name}: {time.time() - t0:.0f}s", flush=True)
    return res


DATA = load()
_nb = FEATS["전국"].b.loc[TRAIN_START:DATA.index[-1]].dropna()  # national births in the province file must match the team file
assert np.allclose(_nb, d12(np.log(DATA.births)).reindex(_nb.index), atol=1e-6), "province 전국 births differ from team file"


def table():
    S = pd.read_csv(OUT / "e55_by_origin.csv")
    S = S.assign(cell=S.name.str.replace(r" s\d$", "", regex=True))
    per_o = S.groupby(["cell", "period", "o"]).mape.mean().reset_index()  # seed mean per origin
    ref = per_o[per_o.cell == "newlywed 9~32"].set_index(["period", "o"]).mape
    per_o["win"] = per_o.mape.values < ref.reindex(pd.MultiIndex.from_frame(per_o[["period", "o"]])).values
    T = per_o.groupby(["cell", "period"]).agg(mape=("mape", "mean"), wins=("win", "sum")).unstack("period")
    T.columns = [f"{a} {b}" for a, b in T.columns]
    T = T[["mape normal", "mape rebound", "wins rebound"]].round(2)
    T["signal"] = (T["mape rebound"] < 6.00) & (T["mape normal"] <= 4.57) & (T["wins rebound"] >= 14)
    pd.set_option("display.width", 200)
    print(T.sort_values("mape rebound").to_string())
    T.to_csv(OUT / "e55_table.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.table:
        table()
        sys.exit()
    from check import EXPECTED, Sarimax  # noqa: E402  (statsmodels baselines, only for a run)
    seeds, epochs = ((0,), 20) if a.smoke else (range(5), EPOCHS)
    jobs = [(m, i, u, s, epochs) for m in MODELS for i in INPUTS for u in UNITS for s in (seeds if m != "ridge" else (0,))]
    jobs = [j for j in jobs if not a.cells or any(c in Global(*j[:3]).cell for c in a.cells)]
    res = [evaluate([Sarimax("SARIMA"), Sarimax("newlywed 9~32", (9, 32))], lag=2, data=DATA)]
    for r in res[0][2].itertuples():  # baselines must reproduce E10, or the comparison is off
        assert np.allclose((r.mape, r.rmse, r.bias), EXPECTED[(2, r.name, r.period)], atol=1e-3), r
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:  # spawn: CUDA in child processes
        for i, r in enumerate(ex.map(run, jobs), 1):
            res.append(r)
            print(f"PROGRESS: {i}/{len(jobs)}", flush=True)
    OUT.mkdir(exist_ok=True)
    tag = "smoke" if a.smoke else "e55"
    for k, i in (("by_origin", 0), ("by_h", 1), ("summary", 2)):
        pd.concat([r[i] for r in res]).to_csv(OUT / f"{tag}_{k}.csv", index=False)
    print(pd.concat([r[2] for r in res]).round(2).to_string(index=False))

"""E26: LSTM vs SARIMA(X) on the common evaluation (README "공통 평가 조건").

Cells: input {births only, births + newlywed 9~32} x target {standardized log births, 12-month difference of log births},
seeds 0-4. Fixed spec, no tuning (declared before running). Baselines run in the same call.

Run from the repo root: python lstm/run_e26.py [--smoke]
Writes lstm/results/e26_{by_origin,by_h,summary}.csv; lstm/table_e26.py builds the table from them.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "evaluation"))
from harness import TRAIN_START, SeasonalNaive, evaluate, extend_marr, mo, newlywed  # noqa: E402
from check import EXPECTED, Sarimax  # noqa: E402

OUT = ROOT / "lstm" / "results"
WIN, HID, OUT_H = 24, 32, 14  # 14 steps cover targets at lag 2 (h = 3..14 after the last observation)
LR, WD, EPOCHS, PATIENCE, VAL = 1e-3, 1e-4, 1000, 50, 12
NW = (9, 32)
torch.set_num_threads(1)


class Net(nn.Module):
    def __init__(self, n_in, n_fut):
        super().__init__()
        self.lstm = nn.LSTM(n_in, HID, batch_first=True)
        self.head = nn.Linear(HID + n_fut, OUT_H)

    def forward(self, seq, fut):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], fut], 1))


class Lstm:
    """LSTM on log births (diff=False) or log births minus the same month a year earlier (diff=True)."""

    def __init__(self, x, diff, seed):
        self.x, self.diff, self.seed = x, diff, seed
        self.cell = f"LSTM {'X' if x else 'noX'} {'diff12' if diff else 'level'}"
        self.name = f"{self.cell} s{seed}"

    def _frame(self, data, end):
        """Per-month features up to `end` (births NaN after the last observation)."""
        idx = pd.date_range(TRAIN_START, end, freq="MS")
        ly = np.log(data.births).reindex(idx)
        f = pd.DataFrame({"z": ly - ly.shift(12) if self.diff else ly, "sin": np.sin(2 * np.pi * idx.month / 12),
                          "cos": np.cos(2 * np.pi * idx.month / 12)}, index=idx)
        if self.x:
            f["nw"] = newlywed(extend_marr(data.marr, end), *NW).reindex(idx)
        return f

    def _norm(self, f, st):
        f = f.copy()
        for c, (m, s) in st.items():
            f[c] = (f[c] - m) / s
        return f

    def _sample(self, f, t):
        """Input window ending at month t and future newlywed for t+1..t+14."""
        seq = f.loc[t - mo(months=WIN - 1):t].to_numpy(np.float32)
        fut = f.nw.loc[t + mo(months=1):t + mo(months=OUT_H)].to_numpy(np.float32) if self.x else np.zeros(0, np.float32)
        return seq, fut

    def fit(self, data):
        last = data.index[-1]
        f = self._frame(data, last + mo(months=OUT_H))
        obs = f.loc[:last].dropna()
        st = {c: (obs[c].mean(), obs[c].std()) for c in ["z"] + (["nw"] if self.x else [])}
        f = self._norm(f, st)
        ends = pd.date_range(obs.index[0] + mo(months=WIN - 1), last - mo(months=OUT_H), freq="MS")
        seq, fut, y = zip(*[(*self._sample(f, t), f.z.loc[t + mo(months=1):t + mo(months=OUT_H)].to_numpy(np.float32))
                            for t in ends])
        seq, fut, y = map(lambda a: torch.tensor(np.stack(a)), (seq, fut, y))
        assert not (seq.isnan().any() or fut.isnan().any() or y.isnan().any()), "NaN in training samples"
        tr, va = slice(0, len(y) - VAL), slice(len(y) - VAL, None)
        torch.manual_seed(self.seed)
        net = Net(seq.shape[2], fut.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
        best, best_sd, wait = np.inf, None, 0
        for _ in range(EPOCHS):
            net.train()
            opt.zero_grad()
            nn.functional.mse_loss(net(seq[tr], fut[tr]), y[tr]).backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(net(seq[va], fut[va]), y[va]).item()
            if v < best:
                best, best_sd, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            elif (wait := wait + 1) >= PATIENCE:
                break
        net.load_state_dict(best_sd)
        return net.eval(), st

    def predict(self, state, data, targets):
        net, st = state
        last = data.index[-1]
        f = self._norm(self._frame(data, last + mo(months=OUT_H)), st)
        seq, fut = self._sample(f, last)
        with torch.no_grad():
            z = net(torch.tensor(seq)[None], torch.tensor(fut)[None])[0].numpy() * st["z"][1] + st["z"][0]
        steps = pd.date_range(last + mo(months=1), periods=OUT_H, freq="MS")
        ly = np.log(data.births).copy()
        for t, v in zip(steps, z):  # diff: add back the year-earlier log level, using earlier forecasts past 12 steps
            ly[t] = v + ly[t - mo(months=12)] if self.diff else v
        return np.exp(ly[targets])


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    seeds = [0] if smoke else range(5)
    lstms = [Lstm(x, d, s) for x in (False, True) for d in (False, True) for s in seeds]
    base = [Sarimax("SARIMA"), Sarimax("newlywed 9~32", NW), SeasonalNaive()]
    OUT.mkdir(exist_ok=True)
    res = {k: [] for k in ("by_origin", "by_h", "summary")}
    for lag in (2,) if smoke else (2, 0):
        t0 = time.time()
        for k, df in zip(res, evaluate(base + lstms, lag=lag)):
            res[k].append(df.assign(lag=lag))
        for r in res["summary"][-1].itertuples():  # baselines must reproduce E10, or the comparison is off
            if (lag, r.name, r.period) in EXPECTED:
                assert np.allclose((r.mape, r.rmse, r.bias), EXPECTED[(lag, r.name, r.period)], atol=1e-3), r
        print(f"lag {lag}: {time.time() - t0:.0f}s", flush=True)
    if smoke:
        print(res["summary"][0].round(3).to_string(index=False))
    else:
        for k, dfs in res.items():
            pd.concat(dfs).to_csv(OUT / f"e26_{k}.csv", index=False)
        print("wrote", OUT)

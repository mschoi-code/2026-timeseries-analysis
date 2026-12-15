"""혼인 창을 반등기(test) 결과 없이 평시(train) 성적만으로 고르기: 0~47개월 창 확인.

규칙 (실행 전 고정)
- 후보 35개: 시작 0·3·6·9·12·15·18개월 × 길이 12·24·36·48·60개월
- 선택: 평시(2016~2023 목표, 12월 기준점 8개) MAPE가 가장 낮은 창. 0.05%p 안 동률이면 짧은 창
- 보조 (SARIMAX d=1만): 2005-01~2023-10 자료의 AIC가 가장 낮은 창. 2 안 동률이면 짧은 창
- 반등기(기준점 2023-12~2025-07 20개, 2023-12 계수 고정)는 선택이 끝난 뒤 한 번만 채점
- 공통 평가 함수(evaluation/harness.py), 공표 지연 2개월, 미공표 혼인은 작년 같은 달

모델
- SARIMAX d=1 (0,1,1)(0,1,1)12 + log 신혼부부 (주 모델 형태). 신혼부부 = harness.newlywed (창 안 혼인 연평균의 log)
- SARIMAX d=0 (1,0,0)(0,1,1)12 + 상수 + log 신혼부부
- AR(2) 오차 회귀: 상수 + 추세 + 월 더미 11개 + log 신혼부부
- VAR(11): (1-B) log 혼인·출생, 상수 + 월 더미, 외생 (1-B) log 신혼부부
- 단순 Ridge (전국만, 시도·경제변수 없음): 예측 거리별 직접 회귀, 작년 같은 달 대비 log 변화를 예측

실행 (저장소 루트에서): python window_0_47months/select_window.py   (약 15분)
결과: window_0_47months/results/ 의 CSV 두 개
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "evaluation"), str(ROOT / "sarimax_etc" / "src")]
import harness  # noqa: E402
from harness import TRAIN_START, evaluate, extend_marr, load, mo, newlywed  # noqa: E402
from common import fit  # noqa: E402

warnings.filterwarnings("ignore")
WINDOWS = [(lo, lo + L - 1) for lo in (0, 3, 6, 9, 12, 15, 18) for L in (12, 24, 36, 48, 60)]
SPECS = {"SARIMAX d=1": dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None),
         "SARIMAX d=0": dict(order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend="c")}
MODELS = ["SARIMAX d=1", "SARIMAX d=0", "AR(2) 회귀", "VAR", "단순 Ridge"]
OUT = Path(__file__).resolve().parent / "results"


def label(win):
    return "없음" if win is None else f"{win[0]}~{win[1]}"


def dummies(idx):
    return pd.DataFrame({f"m{m}": (idx.month == m).astype(float) for m in range(1, 12)}, index=idx)


class Sarimax:
    """SARIMAX d=1, d=0, AR(2) 오차 회귀."""

    def __init__(self, kind, win):
        self.kind, self.win = kind, win
        self.name = f"{kind} | {label(win)}"

    def _y(self, data):
        return np.log(data.births[TRAIN_START:])

    def _x(self, data, end):
        idx = pd.date_range(TRAIN_START, end, freq="MS")
        cols = {}
        if self.kind == "AR(2) 회귀":
            cols["t"] = pd.Series(np.arange(len(idx)) / 120.0, index=idx)
            for m in range(2, 13):
                cols[f"m{m}"] = pd.Series((idx.month == m).astype(float), index=idx)
        if self.win is not None:
            cols["marr"] = newlywed(extend_marr(data.marr, end), *self.win).reindex(idx)  # harness: 이미 log
        return pd.DataFrame(cols, index=idx) if cols else None

    def fit(self, data):
        y = self._y(data)
        x = self._x(data, y.index[-1])
        if self.kind == "AR(2) 회귀":
            return SARIMAX(y, exog=x.loc[y.index], order=(2, 0, 0), trend="c").fit(disp=False, maxiter=500)
        return fit(y, None if x is None else x.loc[y.index], SPECS[self.kind])

    def predict(self, state, data, targets):
        y = self._y(data)
        x = self._x(data, targets[-1])
        r = state.apply(y, exog=None if x is None else x.loc[y.index])
        fut = None if x is None else x.loc[y.index[-1] + mo(months=1):]
        steps = len(pd.date_range(y.index[-1] + mo(months=1), targets[-1], freq="MS"))
        return np.exp(r.get_forecast(steps, exog=fut).predicted_mean)[targets]


class Var:
    def __init__(self, win, p=11):
        self.win, self.p = win, p
        self.name = f"VAR | {label(win)}"

    def _d(self, data):
        return np.log(data[["marr", "births"]][TRAIN_START:]).diff().dropna()

    def _x(self, data, idx):
        x = dummies(idx)
        if self.win is not None:
            x["w"] = newlywed(extend_marr(data.marr, idx[-1]), *self.win).diff().reindex(idx).values
        return x

    def fit(self, data):
        d = self._d(data)
        return VAR(d, exog=self._x(data, d.index)).fit(self.p, trend="c")

    def predict(self, state, data, targets):
        d = self._d(data)
        last = d.index[-1]
        fut = pd.date_range(last + mo(months=1), targets[-1], freq="MS")
        xf = self._x(data, pd.date_range(d.index[0], targets[-1], freq="MS")).loc[fut]
        f = state.forecast(d.values[-self.p:], len(fut), exog_future=xf.values)
        return pd.Series(np.exp(np.log(data.births[last]) + np.cumsum(f[:, 1])), index=fut)[targets]


class Ridge:
    """예측 거리 h(1~14)마다 따로 학습. 목표 = log 출생[t+h] − log 출생[기준], 기준 = 공표된 마지막 해의 같은 달."""
    H = 14

    def __init__(self, win):
        self.win = win
        self.name = f"단순 Ridge | {label(win)}"

    @staticmethod
    def _base(t, target):
        k = int(np.ceil(((target.year - t.year) * 12 + target.month - t.month) / 12))
        return target - mo(months=12 * k)

    def _series(self, data, end):
        lw = None if self.win is None else newlywed(extend_marr(data.marr, end), *self.win)
        return np.log(data.births), np.log(data.marr), lw

    def _row(self, lb, lm, lw, t, target):
        b = self._base(t, target)
        db, dm = lb.diff(12), lm.diff(12)
        x = [np.sin(2 * np.pi * target.month / 12), np.cos(2 * np.pi * target.month / 12)]
        x += [db[t - mo(months=i)] for i in range(3)] + [dm[t - mo(months=i)] for i in range(3)]
        if lw is not None:
            x.append(lw[target] - lw[b])
        return x, b

    def fit(self, data):
        last = data.index[-1]
        lb, lm, lw = self._series(data, last)
        origins = pd.date_range(pd.Timestamp(TRAIN_START) + mo(months=60), last, freq="MS")
        models = {}
        for h in range(1, self.H + 1):
            X, y = [], []
            for t in origins:
                target = t + mo(months=h)
                if target > last:
                    break
                x, b = self._row(lb, lm, lw, t, target)
                X.append(x)
                y.append(lb[target] - lb[b])
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=10.0 ** np.arange(-2, 4), cv=TimeSeriesSplit(5)))
            models[h] = m.fit(np.array(X), np.array(y))
        return models

    def predict(self, state, data, targets):
        t = data.index[-1]
        lb, lm, lw = self._series(data, targets[-1])
        out = {}
        for target in targets:
            h = (target.year - t.year) * 12 + target.month - t.month
            x, b = self._row(lb, lm, lw, t, target)
            out[target] = np.exp(lb[b] + state[h].predict(np.array([x]))[0])
        return pd.Series(out)[targets]


def make(model, win):
    if model == "VAR":
        return Var(win)
    if model == "단순 Ridge":
        return Ridge(win)
    return Sarimax(model, win)


def run(models, period):
    """한 기간만 평가 (평시를 볼 때 반등기는 아예 계산하지 않음)."""
    saved = harness.NORMAL, harness.REBOUND
    if period == "normal":
        harness.REBOUND = pd.DatetimeIndex([])
    else:
        harness.NORMAL = pd.DatetimeIndex([])
    try:
        _, _, s = evaluate(models, lag=2)
    finally:
        harness.NORMAL, harness.REBOUND = saved
    return s.set_index("name")[["mape", "bias"]]


def pick(scores, tol):
    near = scores[scores <= scores.min() + tol]
    return min(near.index, key=lambda w: (w[1] - w[0], scores[w]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    grid, summary = [], []

    # 1단계: 평시만으로 선택 (반등기는 계산하지 않음)
    picks = {}
    for model in MODELS:
        nm = run([make(model, w) for w in WINDOWS] + [make(model, None)], "normal")["mape"]
        scores = pd.Series({w: nm[make(model, w).name] for w in WINDOWS})
        picks[model] = (pick(scores, 0.05), nm[make(model, None).name])
        ranks = scores.rank(method="min")
        for w in WINDOWS:
            grid.append(dict(model=model, window=label(w), normal_mape=scores[w], normal_rank=int(ranks[w])))
        print(f"[{model}] 선택 {label(picks[model][0])}  평시 {scores[picks[model][0]]:.2f}  (혼인 없음 {picks[model][1]:.2f})")

    data = load()
    aic = pd.Series({w: make("SARIMAX d=1", w).fit(data[:pd.Timestamp("2023-10-01")]).aic for w in WINDOWS})
    aic_pick = pick(aic, 2.0)
    print(f"[SARIMAX d=1, AIC] 선택 {label(aic_pick)}")
    for row in grid:
        if row["model"] == "SARIMAX d=1":
            row["aic_to_2023_10"] = aic[tuple(map(int, row["window"].split("~")))]

    # 2단계: 선택이 끝난 뒤 반등기 한 번 채점
    for model in MODELS:
        chosen = picks[model][0]
        wins = list(dict.fromkeys([chosen, (0, 47), (9, 32), None] + ([aic_pick] if model == "SARIMAX d=1" else [])))
        rb = run([make(model, w) for w in wins], "rebound")
        rank = {r["window"]: r["normal_rank"] for r in grid if r["model"] == model}
        nm = {r["window"]: r["normal_mape"] for r in grid if r["model"] == model}
        for w in wins:
            role = "평시 규칙 선택" if w == chosen else ("AIC 규칙 선택" if w == aic_pick and model == "SARIMAX d=1"
                                                    else "비교")
            summary.append(dict(model=model, window=label(w), role=role,
                                normal_mape=picks[model][1] if w is None else nm[label(w)],
                                normal_rank=None if w is None else rank[label(w)],
                                rebound_mape=rb.loc[make(model, w).name, "mape"],
                                rebound_bias=rb.loc[make(model, w).name, "bias"]))

    pd.DataFrame(grid).to_csv(OUT / "grid_normal.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    print("\n=== 반등기 (선택 뒤 한 번 채점) ===")
    print(s.round(2).to_string(index=False))

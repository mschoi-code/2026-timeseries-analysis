# evaluation: 공통 평가 함수

모든 모델(선행연구 기준선, ML·DL, 새 외생변수)을 README의 "공통 평가 조건"과 똑같이 평가하는 함수입니다.
기준점, 공표 지연, 학습 범위, 지표 계산을 이 함수가 맡습니다. 모델은 학습과 예측만 구현하면 됩니다.

## 확인

```
python evaluation/check.py
```

중간 발표의 실시간 결과(E10)를 재현하는지 확인합니다.
SARIMA 계열 3개와 계절 나이브를, 공표 지연 2개월과 0개월로 평가합니다.
MAPE·RMSE·bias가 소수 셋째 자리까지 같으면 `OK`가 나옵니다. 약 15초 걸립니다.

## 모델 붙이는 법

모델은 `name`, `fit`, `predict` 세 가지를 가진 객체입니다.

```python
import sys
sys.path.append("evaluation")  # repo root 기준
from harness import evaluate, table, SeasonalNaive, TRAIN_START

class MyModel:
    name = "my model"

    def fit(self, data):
        # data: 기준점에서 공표된 월까지의 births, marr (월초 날짜 index, 1981.01부터)
        # TRAIN_START(2005.01) 이후만 학습에 쓴다
        return state  # 학습 결과 (계수, 학습된 네트워크 등)

    def predict(self, state, data, targets):
        # targets: 기준점 다음 달부터 12개월
        # 반환: targets를 index로 갖는 출생아 수 pd.Series (로그가 아닌 원래 단위)
        ...

by_origin, by_h, summary = evaluate([MyModel(), SeasonalNaive()], lag=2)
print(table(summary))
```

- 평시: 8개 12월 기준점마다 `fit`을 다시 부릅니다 (확장 윈도우).
- 반등기: 2023.12에서 `fit`을 한 번만 부르고, 이후 19개 기준점은 같은 `state`로 `predict`만 부릅니다.
  그래서 `predict`는 `data`의 최신 관측을 반영하되 계수는 바꾸지 않아야 합니다 (예: statsmodels의 `results.apply`).
- `data`는 이미 기준점 − 공표 지연에서 잘려 들어옵니다. 미래 값을 볼 방법이 없습니다.
- 미래 혼인 건수가 필요하면 `extend_marr(data.marr, targets[-1])`를 씁니다 (전년 같은 달로 채움).
  신혼부부 창 변수는 `newlywed(marr, lo, hi)`입니다.
- 무작위성이 있는 모델은 seed 5개로 돌려 평균과 범위를 보고합니다.
- 예시는 `check.py`의 `Sarimax`를 보세요.

## 출력

| 표 | 내용 |
|---|---|
| `by_origin` | 모델 × 기간 × 기준점별 MAPE, RMSE, bias, 12개월 앞 APE |
| `by_h` | 모델 × 기간 × 기준점 × 예측 시차(h = 1–12)별 APE |
| `summary` | 기준점 평균. 발표 표의 숫자 |

`lag=0`은 발표 자료의 설계(공표 지연 없음)이고, 보조 열로만 씁니다.

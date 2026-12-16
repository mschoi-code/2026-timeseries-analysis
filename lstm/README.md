# lstm: LSTM 비교 (E26)

교수님이 언급한 상위 모델(LSTM)이 SARIMA(X)보다 나은지 공통 평가(`evaluation/`)로 봅니다.

## 실행 (repo root에서)

```
python lstm/run_e26.py      # 약 3분, CPU. lstm/results/e26_*.csv 생성
python lstm/table_e26.py    # 저장된 결과로 표 출력
```

`--smoke`는 seed 1개, 공표 지연 2개월만 돌립니다 (약 25초).

## 설계 (결과를 보기 전에 고정, 탐색 없음)

- 교차 요인: 입력 {출생만, 출생 + 신혼부부 9\~32} × 목표 {표준화 log 출생, 12개월 차분 log 출생}, seed 0\~4
- LSTM 1층, hidden 32, 입력 창 24개월, 마지막 관측 뒤 14개월 direct 출력
- Adam lr 1e-3, weight decay 1e-4, 최대 1000 epoch, 학습 구간 마지막 12개 표본으로 early stopping
- 기준선(SARIMA, 신혼부부 9\~32, seasonal naive)을 같은 실행에서 돌리고 E10 재현을 assert로 확인

## 결과 (공표 지연 2개월, MAPE %, seed 평균)

| 모델 | 평시 | 반등기 |
|---|---|---|
| SARIMA | 3.96 | 9.52 |
| 신혼부부 9\~32 | 4.57 | 6.00 |
| LSTM 출생만, 수준 | 21.83 | 6.75 |
| LSTM 출생만, 차분 | 7.46 | 12.28 |
| LSTM + X, 수준 | 15.07 | 7.65 |
| LSTM + X, 차분 | 9.15 | 14.32 |

LSTM은 어느 칸도 신혼부부 9\~32 SARIMAX보다 낫지 않습니다.
수준 칸은 평시에 하락 추세를 따라가지 못합니다 (bias +21.5%).
차분 칸은 반등기에 감소를 이어 그려 과소예측합니다.

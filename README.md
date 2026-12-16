# 2026-timeseries-analysis

시계열데이터분석및실습 Team 21 프로젝트: 혼인 시차를 반영한 한국 월별 출생아 수 반등 예측

## 최종 결과

최종 모델은 SARIMAX d=1 (0,1,1)(0,1,1)₁₂ + 혼인 0\~47개월 창 + 여성 30\~34세다. 반등기 MAPE 5.28%, 6구간 평균 3.90%이고, 학습 뒤 공표된 2026-09 실적을 −2.3% 오차로 맞혔다(80% 구간 안). 모델별 성적, 진짜 test, 모델 효과·시나리오 효과, 발표용 그림은 [`analysis/README.md`의 최종 결과](analysis/README.md#최종-결과-e86-2026-12-12)에 있다.

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| `ols_ar2/` | 추세 + 계절 더미 회귀(OLS)와 AR(2) 오차 회귀 |
| `holt_winter/` | Holt-Winters (곱셈형, 로그 + 가산형 등 후보 비교, 공표 지연 0·2개월) |
| `var/` | VAR / VARX (출생 + 혼인 공동 예측) |
| `sarimax_etc/` | SARIMA / SARIMAX 및 추가 실험 |
| `newlywed_decomp/` | 신혼부부 이혼·재혼 보정, 출생 5요인 분해 (중간발표 2.1\~2.4) |
| `lstm/` | LSTM 비교 (E26, `lstm/README.md`) |
| `timesfm_e45/` | TimesFM 사전학습 모델 비교 (E45, `timesfm_e45/README.md`) |
| `birth_order/` | 출생순위(첫째·둘째·셋째) 분리 SARIMAX와 외생 변수 시험: 실질 주택 가격·정책 현금 (`birth_order/README.md`) |
| `analysis/` | 혼인 시차 분석 E32\~E86, 최종 모델(혼인 0\~47 + 여성 30\~34)과 발표용 그림 (`analysis/README.md`) |
| `global_e55/` | 고차원 입력 ridge·LSTM·Transformer 비교 (E55, 전국·시도 패널) |
| `causal/` | 원인 분석: 그랜저 인과·IRF, 단절 시계열(ITS), 이벤트 스터디, 코로나 기간, 혼인 원인(경제·VIX·정책) (`causal/README.md`, `causal/SUMMARY.md`) |
| `window_0_47months/` | 혼인 창을 평시 성적만으로 골라도 0\~47개월이 나오는지 확인 |
| `official_compare/` | 통계청 장래인구추계(2023.12)와 주 모델 비교 (7월\~6월 연간 기준) |
| `evaluation/` | 공통 평가 함수: 모든 모델을 같은 기준점·공표 지연·지표로 평가 (`evaluation/README.md`) |
| `data/` | KOSIS 원자료 (월간 인구동향 출생·혼인, 성·연령별 추계인구) |

## 공통 평가 조건

- 학습 시작: 2005.01 (2026년 값은 잠정치)
- 모델 형태·차수 확정: 2005\~2015년 자료만 사용
- 평시 평가 (2016\~2023): 매년 12월 기준점, 확장 윈도우로 재학습, 1\~12개월 앞 예측 8회
- 반등기 평가 (2024.01\~2026.07): 2023.12 시점에 계수 고정, 기준점 2023.12\~2025.07에서 1\~12개월 앞 예측 20회
- 공표 지연 2개월 반영: 기준점에서 2개월 전까지만 관측했다고 가정
- 지표: MAPE (주), RMSE (보조)

## 실행 방법

- `ols_ar2/`: 폴더 안에서 `python ols_ar2_regression.py` (같은 폴더의 `출생아수_혼인건수_월별.csv` 사용)
- `holt_winter/`: 폴더 안에서 각 스크립트 실행 (`../data/` 원자료 사용)
- `var/`: 폴더 안의 `README.md` 참고 (`data/monthly.csv` 포함)
- `newlywed_decomp/`: 폴더 안의 `README.md` 참고 (`data/` 포함)
- `window_0_47months/`: 저장소 루트에서 `python window_0_47months/select_window.py`
- `official_compare/`: 저장소 루트에서 `python official_compare/compare_official.py`
- `birth_order/`: 저장소 루트에서 `python birth_order/three_way.py grid` → `evaluate` → `housing_real` → `procedure` (월별 집계 포함, MDIS 원자료 불필요. 자세한 내용은 `birth_order/README.md`)
- `analysis/`: 저장소 루트에서 `python analysis/build_comparison.py` (`analysis/README.md` 참고)
- `global_e55/`: 저장소 루트에서 `python -I global_e55/run_e55.py` (`--table`로 저장된 결과 표만 출력)
- `causal/`: `causal/README.md` 참고 (`python3 causal/run.py <csv> <출력폴더>`)
- `sarimax_etc/`: 폴더 안의 `README.md` 참고. 루트의 `data/` 두 파일을 `sarimax_etc/data/raw/`에 복사한 뒤 `src/01_box_jenkins.py`, `src/02_normal_period.py` 순서로 실행

필요 패키지: `numpy`, `pandas`, `statsmodels`, `matplotlib`, `scikit-learn`, `scipy`, `torch` (`lstm/`·`timesfm_e45/`만), `timesfm` 3.0.2 (`timesfm_e45/`만)

## 팀

송주영, 최민서, 김준태, 문성민

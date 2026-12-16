# 혼인 증가의 원인: 경제 변수, 윤달, 인구, 정책 시점 (칼만필터 상태공간 모형 포함)

질문: 2024년 혼인 급증을 경제(금리·물가·실질 집값·고용), 윤달, 결혼 적령 인구로 설명할 수 있는가. 2024-01 계단은 일회성 수준 상승인가, 추세 전환인가.

## 자료 (`data/`)
| 파일 | 내용 | 출처 |
|---|---|---|
| `mortgage.csv` | 예금은행 주택담보대출 금리(신규취급액), 월별 | 한국은행 ECOS (`var/raw/mortgage_rate.csv`와 같음) |
| `emp.csv` | 성·연령별 고용률(25~29, 30~34세 평균 사용), 월별 | KOSIS 경제활동인구조사 (`var/raw/youth_employment.csv`와 같음) |
| `apt.csv` | 전국 아파트 매매가격지수, 월별 | 한국부동산원 (`feat/birth-order-split`의 `birth_order/data/`와 같음) |
| `cpi.csv` | 소비자물가지수(2020=100), 월별 | KOSIS (같음) |
- 월별 혼인: 루트 `data/월간_인구동향_출생_혼인.csv`, 25~34세 여성 인구: 루트 `data/성_및_연령별_추계인구_1세별_5세별_전국.csv`
- 윤달: `korean-lunar-calendar` 패키지로 각 달의 윤달 일수 비율을 계산

## 실행 (저장소 루트에서, Pretendard 폰트 폴더는 그림용)
```
python causal/marriage_econ/marr_econ.py data/월간_인구동향_출생_혼인.csv causal/marriage_econ/data <font_dir> causal/marriage_econ
python causal/marriage_econ/kalman.py   data/월간_인구동향_출생_혼인.csv causal/marriage_econ/data <font_dir> causal/marriage_econ
python causal/marriage_econ/tvp2.py     data/월간_인구동향_출생_혼인.csv causal/marriage_econ/tvp_beta.csv
python causal/marriage_econ/extra.py    data/월간_인구동향_출생_혼인.csv causal/marriage_econ/data data/성_및_연령별_추계인구_1세별_5세별_전국.csv <font_dir> causal/marriage_econ
```
추가 패키지: `korean-lunar-calendar`

## 결과 요약
1. **VIF** (`results.txt`): 수준값 금리 4.48, 물가 3.25, 고용 2.12, 실질 집값 1.90; 전년 대비 변화는 1.2~1.6. 다중공선성 문제 없음.
2. **경제로 혼인 증가율 예측** (2006~2019 적합, 경제 시차 0·6·12개월): 2024년 실제 +13.9%, 경제 예측 −3.7~−6.5%. R² 0.02~0.20.
3. **SARIMAX 계단 검정**: 2024-01 계단 +19.2%, 경제 통제 후 +20.1~21.8% (p<.001). 경제 계수는 모두 유의하지 않음.
4. **칼만 상태공간 모형** (`kalman_results.txt`, `fig5_kalman.png`): 로그 혼인 = local linear trend + 확률적 계절 + 코로나 + 경제(6개월 시차). 필터 추세 기울기는 2023-12 −7.1%/년 → 2024-12 +5.4%/년. 경제 계수 p .29~.80.
5. **윤달·인구·정책 추가** (`extra_results.txt`, `fig6_kalman_extra.png`)
   - 윤달: 한 달 전체가 윤달이면 혼인 −6.5% (p≈.01). 통제해도 2024-01 계단 +19.0%로 그대로.
   - 25~34세 여성 인구: 유의하지 않음 (p .78~.98).
   - 정책 계단: 2024-01 +19.6% (p<.001), 2025-01 +10.6% (p=.12), 2023-01·2024-07 유의하지 않음. AIC −524 → −538.
   - 계단을 넣으면 숨은 추세는 2024년 이후에도 연 −5%대 감소 → 반등은 추세 전환이 아니라 **일회성 수준 상승**으로 설명됨. 2026-07 기울기 −1.9%.
6. **시간가변 혼인→출생 탄력성** (`tvp2.py`): 설정에 따라 크게 달라져(구간 ±0.5~1.2) 결론에 쓰지 않음.

## 한계
- 전국 한 계열이라 2024-01에 일어난 다른 변화와 정책을 구분하지 못함 (계단은 "정책 시점과 일치"까지만 말할 수 있음).
- 정책 날짜는 보도 기준. 경제 변수는 최신 개정값.

## VIX (미국 변동성 지수, "공포지수") 추가 (`vix.py`, `vix_results.txt`)
- 자료: `data/vix_daily.csv` (CBOE VIX 일별 종가, GitHub datasets/finance-vix), 월평균 사용
- 실행: `python causal/marriage_econ/vix.py data/월간_인구동향_출생_혼인.csv causal/marriage_econ/data causal/marriage_econ/data/vix_daily.csv`
- VIX 단독으로는 혼인 증가율과 관계없음 (p .83~.92, R² ≈ 0). 경제 변수와 함께 넣으면 음(−)의 방향(공포↑ → 혼인↓)이 일부 시차에서 유의 (YoY 0개월 p=.008, 칼만 12개월 p=.039)지만 크기가 작음.
- 2022→2024 VIX가 25.6 → 15.5로 내려간 몫은 혼인 약 +2% 수준. 2024-01 계단은 VIX를 넣어도 +17.9~20.6% (p<.001)로 그대로.
- VIF: VIX 1.23 (다른 변수와 상관 |r| ≤ .35).

## 발표용 그림 (`deck_figs.py`)
- `extra.py`가 칼만 필터 추세 기울기를 `_fs_M0.csv`(계단 없음)~`_fs_M3.csv`(정책 계단 포함)로 저장하고, `deck_figs.py`가 이를 읽어 `causal/slides/fig2_exclude.png`, `fig3_national_kalman.png`를 만든다.
- 실행: `python causal/marriage_econ/deck_figs.py data/월간_인구동향_출생_혼인.csv causal/marriage_econ/data <font_dir> causal/marriage_econ` 후 그림을 `causal/slides/`로 옮긴다.
- 계단 포함 모형의 추세 기울기(반년 평균): 2024 상반기 −5.6% → 2025 상반기 −5.3% → 2026 상반기 −3.1% → 2026-07 −1.9%. 아직 0 아래라 "감소 폭이 줄고 있다"까지만 말할 수 있다.

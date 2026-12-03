# timesfm_e45: TimesFM 사전학습 모델 비교 (E45)

수많은 계열로 사전학습한 TimesFM이 SARIMA(X)보다 나은지, 혼인 9~32개월을 넣으면 나아지는지 공통 평가(`evaluation/`)로 봅니다.
폴더 이름을 `timesfm`으로 하지 않은 이유: repo root에서 실행할 때 설치된 `timesfm` 패키지를 가리기 때문입니다.

## 실행 (repo root에서)

```
python timesfm_e45/run_e45.py      # 약 1분, CPU. timesfm_e45/results/e45_*.csv 생성 후 표 출력
```

`--smoke`는 평시 기준점 1개(2015.12), 반등기 기준점 1개(2025.07)로 TimesFM 칸만 돌립니다.
`--device`의 기본값은 `cpu`입니다.
처음 실행할 때 Hugging Face에서 체크포인트 두 개(`google/timesfm-3.0-pytorch`, `google/timesfm-2.5-200m-pytorch`)를 받습니다.
가중치는 Hugging Face 캐시에 저장되고 repo에는 들어가지 않습니다.

## 설계 (결과를 보기 전에 고정, 탐색 없음)

- 교차 요인: TimesFM 3.0(주) × 공변량 {없음, 혼인 9~32개월 전 합계} × 문맥 시작 {2005.01(주), 1981.01(보조)}, TimesFM 2.5 공변량 없음 × 문맥 시작 2개
- 추가 학습 없음, 라이브러리 기본 설정, 점 예측(중앙값)만 사용
- 출생은 수준 값으로 넣고, 기준점 2개월 전까지를 문맥으로 14개월을 예측해 뒤 12개월을 씁니다
- 혼인 공변량은 과거·미래 공변량(`past_future_covariates`)으로 넣습니다. 미공표 혼인은 전년 같은 달로 채웁니다 (`extend_marr`)
- 1981.01 문맥에서는 처음 32개월에 혼인 창이 없어 첫 값으로 채웁니다
- TimesFM 2.5는 `max_context=1024`, `max_horizon=14`만 정하고 나머지는 `ForecastConfig` 기본값입니다. 2.5의 공변량 기능은 jax가 필요해서 돌리지 않습니다
- 기준선(SARIMA, 신혼부부 9~32, seasonal naive)을 같은 실행에서 돌리고 E10 재현을 assert로 확인
- 실행 전에 확인: 혼인 창이 harness의 `newlywed`와 같은지, 미공표 혼인을 바꿔도 공변량이 그대로인지, 같은 기준점을 두 번 예측하면 같은지

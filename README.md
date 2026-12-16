# 2026-timeseries-analysis

Time Series Data Analysis and Practice, Team 21: forecasting the rebound in Korea's monthly births using lagged marriages

## Final result

The final model is SARIMAX d=1 (0,1,1)(0,1,1)₁₂ + marriages over a 0–47 month window + women aged 30–34. Its rebound-period MAPE is 5.28% and its average over the six segments is 3.90%. It forecast the 2026-09 figure, published after training, with a −2.3% error (inside the 80% interval). Scores by model, the true test, model and scenario effects, and the presentation figures are in [the final results section of `analysis/README.md`](analysis/README.md#최종-결과-e86-2026-12-12).

## Folders

| Folder | Contents |
|---|---|
| `ols_ar2/` | Trend + seasonal dummy regression (OLS) and regression with AR(2) errors |
| `holt_winter/` | Holt-Winters (multiplicative, log + additive and other candidates; publication lag 0 and 2 months) |
| `var/` | VAR / VARX (joint forecast of births and marriages) |
| `sarimax_etc/` | SARIMA / SARIMAX and additional experiments |
| `newlywed_decomp/` | Divorce/remarriage adjustment for newlyweds, five-factor decomposition of births (midterm 2.1–2.4) |
| `lstm/` | LSTM comparison (E26, `lstm/README.md`) |
| `timesfm_e45/` | TimesFM pretrained model comparison (E45, `timesfm_e45/README.md`) |
| `birth_order/` | Birth-order split (first, second, third) with one SARIMAX each, and tests of outside variables: real housing price, policy cash (`birth_order/README.md`) |
| `analysis/` | Marriage-lag analysis E32–E86, the final model (marriages 0–47 + women 30–34) and presentation figures (`analysis/README.md`) |
| `global_e55/` | Ridge, LSTM and Transformer on many inputs (E55, national and province panel) |
| `causal/` | Cause analysis: Granger causality and IRF, interrupted time series (ITS), event study, COVID periods, causes of marriages (economy, VIX, policy) (`causal/README.md`, `causal/SUMMARY.md`) |
| `window_0_47months/` | Checks that choosing the marriage window from normal-period scores alone also gives 0–47 months |
| `official_compare/` | Main model vs the Statistics Korea population projection (Dec 2023), on July–June years |
| `evaluation/` | Shared evaluation code: every model is scored with the same origins, publication lag and metrics (`evaluation/README.md`) |
| `data/` | KOSIS raw data (monthly vital statistics: births and marriages; projected population by sex and age) |

## Common evaluation setup

- Training starts in 2005.01 (2026 values are preliminary)
- Model form and orders fixed using 2005–2015 data only
- Normal period (2016–2023): an origin every December, refit on an expanding window, 1–12 month ahead forecasts, 8 origins
- Rebound period (2024.01–2026.07): coefficients fixed at 2023.12, origins 2023.12–2025.07, 1–12 month ahead forecasts, 20 origins
- 2-month publication lag: at each origin, data is assumed observed only up to 2 months earlier
- Metrics: MAPE (main), RMSE (secondary)

## How to run

- `ols_ar2/`: inside the folder, `python ols_ar2_regression.py` (uses `출생아수_혼인건수_월별.csv` in the same folder)
- `holt_winter/`: run each script inside the folder (uses the raw data in `../data/`)
- `var/`: see the folder's `README.md` (`data/monthly.csv` included)
- `newlywed_decomp/`: see the folder's `README.md` (`data/` included)
- `window_0_47months/`: from the repo root, `python window_0_47months/select_window.py`
- `official_compare/`: from the repo root, `python official_compare/compare_official.py`
- `birth_order/`: from the repo root, `python birth_order/three_way.py grid` → `evaluate` → `housing_real` → `procedure` (monthly totals included; raw MDIS files not needed; details in `birth_order/README.md`)
- `analysis/`: from the repo root, `python analysis/build_comparison.py` (see `analysis/README.md`)
- `global_e55/`: from the repo root, `python -I global_e55/run_e55.py` (`--table` prints the table from saved results)
- `causal/`: see `causal/README.md` (`python3 causal/run.py <csv> <output folder>`)
- `sarimax_etc/`: see the folder's `README.md`. Copy the two files in the root `data/` to `sarimax_etc/data/raw/`, then run `src/01_box_jenkins.py` and `src/02_normal_period.py` in that order

Required packages: `numpy`, `pandas`, `statsmodels`, `matplotlib`, `scikit-learn`, `scipy`, `torch` (`lstm/` and `timesfm_e45/` only), `timesfm` 3.0.2 (`timesfm_e45/` only)

## Team

Song Jooyoung, Choi Minseo, Kim Juntae, Moon Seongmin

# Backtest results

Real-time forecasts of every model at every origin, one long CSV per group
(`economy, horizon, model, date` = forecast origin, then `forecast`, `rw` =
latest y/y rate, `actual` and diagnostics).  Written by
`python -m bondpredictor.inflation results pack`; `results unpack` turns
them back into `output/inflation/*.pkl` for `report` and `site`.

| file | contents |
|---|---|
| `backtest_US.csv.gz`, `_UK`, `_JP`, `_EA` | benchmarks and econometric ML models, origins 2000-01 on (euro area 2002/2003) |
| `backtest_pooled.csv.gz` | the five pooled four-economy models |
| `foundation.csv.gz` | Chronos and TimesFM, zero-shot |
| `deep.csv.gz` | N-HiTS, PatchTST, TiDE, LSTM (when present) |
| `pilot_US.csv.gz`, `_UK`, `_JP`, `_EA` | six fast models with the nowcast, survey-path and bottom-up variants (`model` is `set\|model`; `comp:<name>` are the component forecasts behind `bottom_up`); the combined forecast is built from these |
| `variants/backtest_JP_h24_noanchor.csv.gz` | Japan, 24 months ahead, without the core anchor (for comparison) |
| `variants/base_2000.csv.gz`, `variants/base_history.csv.gz` | 3- and 6-month backtests of the ML models forecasting relative to the base-effect path (29 November 2026); the series of the models and horizons in `backtest.BASE_HORIZONS` were copied into the backtest and history files above and below |
| `variants/cap_on_2019.csv.gz`, `variants/cap_off_2019.csv.gz` | UK, the 13 ML models at 3, 6 and 12 months from January 2019, with and without the announced energy price changes in the target offset (29 November 2026; the stochastic models were rerun without it on the same machine).  `caps` compares them (`docs/inflation_caps.md`); the 3-month series with it were copied into `backtest_UK.csv.gz` |
| `history/backtest_US.csv.gz`, `_UK`, `_JP` | the same benchmarks and models at origins 1972-01 to 1999-12 (29 November 2026, same code and data).  They are not unpacked: `regimes`, `report`, `site` and `forecast` read them from here to give the weighted combination a long record and the regime study the 1970s and 1980s |

Run on 27 November 2026 with data to October 2026: 24-month forecasts of the
ML models anchored on core inflation, US models with the underlying-inflation
measures, UK target CPI (the UK, pooled, deep, foundation and pilot files
were rerun after the switch from CPIH).  `results unpack` writes the pilot
files to
`output/inflation/pilot/pilot.pkl`.

Since 29 November 2026 the 3- and 6-month series of most ML models (see `backtest.BASE_HORIZONS`) forecast
the deviation from the known base-effect path, in the backtest files and in `history/`; the pilot files were
rerun the same way, with the euro-area nowcast built from the German, French, Italian and Spanish HICPs.

Since 29 November 2026 the UK 3-month series of the 13 ML models from January 2019 net the announced
energy price changes (Ofgem's cap, the Energy Price Guarantee) out of the target (`backtest.CAP_HORIZONS`,
`docs/inflation_caps.md`); nothing was announced before February 2019, so earlier origins are unchanged.

Since 30 November 2026 the backtest and history files also hold the seasonal ARIMA benchmark (`sarima`,
`sarima.py`), every economy and horizon from 1972-01 (euro area 2001-01).  It was run separately
(`python -m bondpredictor.inflation sarima`) and copied in; nothing else in the files changed.  It is shown as a
benchmark and is not in the weighted combination (`docs/inflation_sarima.md`).

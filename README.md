# Monthly temperature forecasting

An expanding-window comparison of seasonal persistence and SARIMA on Beijing monthly temperatures. The original RNN/LSTM/GRU notebook and its outputs remain unchanged; [the original study](docs/original-study.md) records historical results, not results from this refactor.

## Reproduce

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m forecasting.download
python -m forecasting.backtest data/monthly.csv --initial 240 --step 12 --horizon 7
python -m pytest -q
```

`reports/predictions.csv` records each forecast origin, target month and horizon. `metrics.json` and `comparison.png` are produced from those predictions. Each fold refits on strictly earlier observations; no random temporal splits or future scaling. SARIMA is fixed at (1,0,0)(1,1,0,12), not selected on the test period. Non-convergence fails explicitly.

## Architecture

```mermaid
flowchart LR
 A[Open-Meteo daily data] --> B[Monthly series and validation]
 B --> C[Expanding training windows]
 C --> D[Seasonal baseline / SARIMA]
 D --> E[Forecasts and observed holdout]
 E --> F[MAE, RMSE and chart]
```

Optional `forecasting.neural.recurrent` implements RNN, LSTM and GRU with train-only scaling. Install `requirements-neural.txt` to use it in `backtest(models=...)`; neural refits are deliberately not in the default quick run. The original notebook remains the source for the earlier network comparison.

## Interpretation and limitations

Overlapping horizons are correlated; the number of predictions is not the number of independent observations. Fixed SARIMA settings, one city and temperature-only inputs limit generalization. A synthetic test validates fold mechanics, not forecasting skill. Downloaded weather data can change with source revisions; retain provenance hashes. Do not interpret historical notebook scores as newly reproduced.

Weather data: [Open-Meteo](https://open-meteo.com/), CC BY 4.0. Original authorship and notebook outputs are preserved.

"""Expanding-window evaluation with strictly past-only fitting."""

import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def validate(series):
    if (
        len(series) < 36
        or series.index.has_duplicates
        or not series.index.is_monotonic_increasing
    ):
        raise ValueError("Need at least 36 unique sorted monthly observations")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Missing/non-finite temperature")
    expected = pd.date_range(series.index[0], periods=len(series), freq="MS")
    if not series.index.equals(expected):
        raise ValueError("Expected consecutive month-start dates")


def seasonal(train, horizon):
    if len(train) < 12:
        raise ValueError("Need 12 months")
    return np.resize(np.asarray(train)[-12:], horizon)


def sarima(train, horizon):
    fit = SARIMAX(
        train, order=(1, 0, 0), seasonal_order=(1, 1, 0, 12), enforce_stationarity=False
    ).fit(disp=False, maxiter=200)
    if not fit.mle_retvals.get("converged", True):
        raise RuntimeError("SARIMA did not converge")
    return np.asarray(fit.forecast(horizon))


def backtest(series, horizon=7, initial=240, step=12, models=None):
    validate(series)
    if horizon < 1 or step < 1 or initial < 24 or initial + horizon > len(series):
        raise ValueError("Invalid fold configuration")
    models = models or {"seasonal": seasonal, "sarima": sarima}
    rows = []
    for origin in range(initial, len(series) - horizon + 1, step):
        train = series.iloc[:origin]
        actual = series.iloc[origin : origin + horizon]
        for name, model in models.items():
            start = time.perf_counter()
            pred = np.asarray(model(train, horizon))
            elapsed = time.perf_counter() - start
            if pred.shape != (horizon,) or not np.isfinite(pred).all():
                raise ValueError("Invalid forecast")
            for k, (date, y, p) in enumerate(zip(actual.index, actual, pred), 1):
                rows.append(
                    {
                        "model": name,
                        "origin": str(train.index[-1].date()),
                        "date": str(date.date()),
                        "horizon": k,
                        "actual": float(y),
                        "predicted": float(p),
                        "fit_seconds": elapsed,
                    }
                )
    return pd.DataFrame(rows)


def summarize(rows):
    result = []
    for name, group in rows.groupby("model"):
        err = group.predicted - group.actual
        result.append(
            {
                "model": name,
                "mae": float(abs(err).mean()),
                "rmse": float(np.sqrt((err**2).mean())),
                "predictions": len(group),
                "folds": group.origin.nunique(),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--initial", type=int, default=240)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--step", type=int, default=12)
    parser.add_argument("--output", default="reports")
    parser.add_argument(
        "--neural",
        action="store_true",
        help="Also refit SimpleRNN, LSTM and GRU in each fold",
    )
    parser.add_argument("--epochs", type=int, default=30)
    a = parser.parse_args()
    data = pd.read_csv(a.csv, parse_dates=["date"]).set_index("date")["temperature"]
    models = {"seasonal": seasonal, "sarima": sarima}
    if a.neural:
        from functools import partial
        from .neural import recurrent

        models.update(
            {
                name: partial(recurrent, architecture=name, epochs=a.epochs)
                for name in ("SimpleRNN", "LSTM", "GRU")
            }
        )
    rows = backtest(data, a.horizon, a.initial, a.step, models=models)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "predictions.csv", index=False)
    metrics = summarize(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        [m["model"] for m in metrics],
        [m["mae"] for m in metrics],
        color=["#30638e", "#339989"],
    )
    ax.set(ylabel="MAE (degrees Celsius)", title="Expanding-window backtest")
    fig.tight_layout()
    fig.savefig(out / "comparison.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

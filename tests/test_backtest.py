import numpy as np, pandas as pd, pytest
from forecasting.backtest import backtest, seasonal, validate, summarize


def test_no_future_leakage():
    s = pd.Series(
        np.arange(72), index=pd.date_range("2000-01-01", periods=72, freq="MS")
    )
    seen = []

    def spy(train, horizon):
        seen.append(len(train))
        return np.repeat(train.iloc[-1], horizon)

    rows = backtest(s, 7, 36, 12, {"spy": spy})
    assert seen == [36, 48, 60]
    assert all(rows.origin < rows.date)
    assert summarize(rows)[0]["predictions"] == 21


def test_seasonal_repeats():
    assert seasonal(range(24), 14).tolist() == list(range(12, 24)) + [12, 13]


def test_missing_month_rejected():
    s = pd.Series(np.ones(40), index=pd.date_range("2000-01-01", periods=40, freq="MS"))
    s = s.drop(s.index[10])
    with pytest.raises(ValueError):
        validate(s)


def test_bad_horizon():
    s = pd.Series(np.ones(40), index=pd.date_range("2000-01-01", periods=40, freq="MS"))
    with pytest.raises(ValueError):
        backtest(s, 0, 24)

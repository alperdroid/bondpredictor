"""Seasonal ARIMA benchmark: level integration, the y/y target, and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from bondpredictor.inflation.sarima import AIRLINE, fit, path, sarima_backtest, yoy_forecasts  # noqa: E402


def _frame(n=240, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1990-01", periods=n, freq="M")
    season = np.tile([0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.1, 0.0, -0.1, -0.2], n // 12 + 1)[:n]
    m = 0.2 + season + 0.1 * rng.normal(size=n)
    logp = pd.Series(np.cumsum(m) + 400.0, index=idx)
    pi = logp - logp.shift(12)
    f = pd.DataFrame({"logp": logp, "pi": pi})
    for h in (3, 12, 24):
        f[f"tgt{h}"] = pi.shift(-h)
    return f


def test_path_integrates_regular_and_seasonal_differences():
    class Res:
        def forecast(self, steps):
            return np.zeros(steps)

    # With zero forecast for the double difference, each month repeats last year's change on top of last month.
    y = np.cumsum(np.tile(np.arange(12, dtype=float), 3))
    lev = path(y, Res(), 14)
    full = np.concatenate([y, lev])
    d1 = np.diff(full)
    assert np.allclose(d1[len(y) - 1 :], d1[len(y) - 13 : len(y) - 13 + len(lev)])


def test_yoy_uses_published_months_exactly():
    y = np.arange(30, dtype=float)
    lev = np.array([100.0, 101.0, 102.0])
    out = yoy_forecasts(y, lev, (1, 3))
    assert out[1] == pytest.approx(100.0 - y[-12])  # month after the last print against the same month a year before
    assert out[3] == pytest.approx(102.0 - y[-10])


def test_forecast_matches_target_definition_and_fits():
    f = _frame()
    r = sarima_backtest(f, (3, 12), start="2005-01", end="2005-03", orders=(AIRLINE,))
    assert list(r[3].index.astype(str)) == ["2005-01", "2005-02", "2005-03"]
    assert np.allclose(r[3]["rw"], f.loc[r[3].index, "pi"])
    assert np.allclose(r[3]["actual"], f.loc[r[3].index, "tgt3"])
    assert (r[3]["forecast"] - r[3]["actual"]).abs().max() < 1.0  # a regular seasonal series is easy to forecast


def test_no_look_ahead():
    f = _frame()
    k = pd.Period("2005-06", "M")
    base = sarima_backtest(f, (3, 24), start=str(k), end=str(k), orders=(AIRLINE,))
    g = f.copy()
    g.loc[g.index > k, "logp"] += np.linspace(0, 50, int((g.index > k).sum()))  # change everything after k
    moved = sarima_backtest(g, (3, 24), start=str(k), end=str(k), orders=(AIRLINE,))
    for h in (3, 24):
        assert base[h]["forecast"].iloc[0] == pytest.approx(moved[h]["forecast"].iloc[0])


def test_fit_runs_on_short_series():
    y = _frame(150)["logp"].to_numpy()
    res = fit(y, *AIRLINE)
    assert np.isfinite(res.aic)

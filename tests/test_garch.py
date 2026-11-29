"""Volatility-scaled forecast ranges."""

import numpy as np
import pandas as pd
import pytest

from bondpredictor.inflation.evaluation import conformal_intervals
from bondpredictor.inflation.garch import _months, scaled_intervals


def _series(n=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1995-01", periods=n, freq="M")
    f = pd.Series(rng.normal(2, 1, n), index=idx)
    a = f + rng.normal(0, 1, n) * np.where(np.arange(n) > 200, 3.0, 1.0)
    return pd.DataFrame({"forecast": f, "actual": a})


def test_constant_scale_reproduces_current_ranges():
    r = _series()
    for h in (3, 12):
        cur = conformal_intervals(r, h)
        new = scaled_intervals(r, pd.Series(1.0, index=r.index), h)
        assert np.allclose(cur["lo"], new["lo"], equal_nan=True) and np.allclose(cur["hi"], new["hi"], equal_nan=True)


def test_scale_widens_range_and_uses_only_known_errors():
    r = _series()
    s = pd.Series(1.0, index=r.index)
    s.iloc[-1] = 2.0  # volatility doubles at the last origin only
    a, b = scaled_intervals(r, pd.Series(1.0, index=r.index), 3), scaled_intervals(r, s, 3)
    w0, w1 = (a["hi"] - a["lo"]).iloc[-1], (b["hi"] - b["lo"]).iloc[-1]
    assert w1 == pytest.approx(2 * w0)
    # An error at the last origin (not yet known) does not move that origin's range.
    r2 = r.copy()
    r2.iloc[-1, r2.columns.get_loc("actual")] += 100
    c = scaled_intervals(r2, s, 3)
    assert c["lo"].iloc[-1] == pytest.approx(b["lo"].iloc[-1])


def test_unpublished_months_of_the_target():
    assert _months(3) == slice(0, 3)
    assert _months(12) == slice(0, 12)
    assert _months(24) == slice(12, 24)

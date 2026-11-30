"""Recalibrated forecast ranges: the current range at k = 1, no look-ahead, coverage of the online rule."""

import numpy as np
import pandas as pd
import pytest

from bondpredictor.inflation.calibration import live_bands, ranges
from bondpredictor.inflation.evaluation import conformal_intervals


def _series(n=400, h=3, scale_from=None, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1990-01", periods=n, freq="M")
    s = np.ones(n)
    if scale_from is not None:
        s[scale_from:] = 3.0  # errors three times larger from here on
    e = rng.normal(size=n) * s
    f = rng.normal(size=n)
    r = pd.DataFrame({"forecast": f, "actual": f + e, "rw": 0.0}, index=idx)
    r.loc[r.index[-h:], "actual"] = np.nan  # not yet realised
    return r


def test_current_is_the_published_range():
    r = _series()
    a = ranges(r, 3, "current")
    b = conformal_intervals(r, 3)
    ok = b["lo"].notna()
    assert np.allclose(a["lo"][ok], b["lo"][ok]) and np.allclose(a["hi"][ok], b["hi"][ok])
    assert (a["k"] == 1).all()


@pytest.mark.parametrize("method", ["tracking", "calibrated", "long"])
def test_no_look_ahead(method):
    r = _series(h=6)
    d = r.index[250]
    base = ranges(r, 6, method).loc[d]
    g = r.copy()
    later = g.index > d - 6  # outcomes not known at d
    g.loc[later, "actual"] += 25.0
    moved = ranges(g, 6, method).loc[d]
    assert base["lo"] == pytest.approx(moved["lo"]) and base["hi"] == pytest.approx(moved["hi"])


def test_tracking_restores_coverage_after_a_shift():
    r = _series(n=900, scale_from=300)
    late = r.index >= r.index[600]
    for method, lo_cov in (("current", None), ("tracking", 0.75)):
        b = ranges(r, 3, method)
        ok = late & r["actual"].notna().to_numpy() & b["lo"].notna().to_numpy()
        cov = np.mean((r["actual"][ok] >= b["lo"][ok]) & (r["actual"][ok] <= b["hi"][ok]))
        if lo_cov is not None:
            assert lo_cov < cov < 0.85
    k = ranges(r, 3, "tracking")["k"]
    assert k.iloc[300:420].max() > 1.2  # widens while the 120-error window still holds the calm years


def test_live_bands_are_ordered():
    r = _series()
    b = live_bands(r, 3, "calibrated")
    assert b["q10"] < b["q25"] < b["q75"] < b["q90"]

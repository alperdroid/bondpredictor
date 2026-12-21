"""Accumulated monthly forecasts: target alignment, the identity with the y/y rate, interpolated months, the tax calendar."""

import numpy as np
import pandas as pd

from bondpredictor.inflation.accumulated import (
    TAX,
    accumulate,
    decide,
    month_frame,
    tax_month,
)
from bondpredictor.inflation.config import TaxEvent


def _frame(n=120, seed=0):
    """A price level with a fixed seasonal pattern; ``sa1`` removes it exactly."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", periods=n, freq="M")
    season = np.tile(np.array([0.3, -0.1, 0.2, 0.0, -0.2, 0.1, -0.3, 0.05, 0.15, -0.05, 0.1, -0.25]), n // 12 + 1)[:n]
    sa = 0.2 + 0.1 * rng.standard_normal(n)
    logp = pd.Series(np.cumsum(sa + season), index=idx)
    m = logp.diff()
    f = pd.DataFrame({"pi": logp - logp.shift(12), "sa1": 12.0 * (m - pd.Series(season, index=idx)),
                      "x": rng.standard_normal(n), "drop_h3": 1.0, "mech_h12": 2.0, "tax_h12": 0.0}, index=idx)
    for h in (3, 6, 12):
        f[f"tgt{h}"] = f["pi"].shift(-h)
    return f, {"pi": "own", "sa1": "own", "x": "other", "drop_h3": "own", "mech_h12": "own", "tax_h12": "calendar"}


def test_month_frame_targets_the_seasonally_adjusted_change_j_months_on():
    f, g = _frame()
    before = f.copy()
    for j in (1, 3, 12):
        fj, gj = month_frame(f, g, j)
        y = fj[f"tgt{j}"] - fj["pi"]
        assert np.allclose(y.dropna(), (f["sa1"] / 12).shift(-j).dropna().reindex(y.dropna().index))
        assert not any(c.startswith(("drop_h", "mech_h", "tax_h")) for c in [*fj.columns, *gj])
        assert "x" in gj and "pi" in gj
    pd.testing.assert_frame_equal(f, before)  # the input is not modified


def test_perfect_monthly_forecasts_add_up_to_the_yoy_rate():
    f, _ = _frame()
    res = {("US", j, "x"): pd.DataFrame({"forecast": f["pi"] + (f["sa1"] / 12).shift(-j), "rw": f["pi"]}).dropna()
           for j in range(1, 13)}
    for h in (6, 12):
        a = accumulate(res, f, "US", h, "x").dropna()
        assert len(a) > 50
        assert np.allclose(a["forecast"], f[f"tgt{h}"].reindex(a.index))
        assert np.allclose(a["actual"], f[f"tgt{h}"].reindex(a.index))
        # one bad monthly forecast moves the sum by exactly that much
        bad = dict(res)
        bad[("US", 1, "x")] = res[("US", 1, "x")].assign(forecast=lambda d: d["forecast"] + 0.5)
        b = accumulate(bad, f, "US", h, "x").dropna()
        assert np.allclose(b["forecast"] - a["forecast"].reindex(b.index), 0.5)


def test_interpolated_months_are_not_monthly_targets():
    f, g = _frame()
    r = pd.Period("2005-06", "M")  # its y/y rate, and the one a year on, are not targets
    for h in (3, 6, 12):
        f.loc[f.index.isin([r - h, r + 12 - h]), f"tgt{h}"] = np.nan
    for j in (1, 4):
        fj, _ = month_frame(f, g, j)
        y = fj[f"tgt{j}"] - fj["pi"]
        assert y[[r - j, r + 1 - j]].isna().all()  # the interpolated month's change and the next month's
        assert y.drop([r - j, r + 1 - j]).iloc[24:-24].notna().all()


def test_tax_month_counts_announced_changes_in_the_month_they_take_effect():
    idx = pd.period_range("2009-01", "2010-12", freq="M")
    early = TaxEvent(effective="2010-01", change=1.0, announced="2009-06")
    late = TaxEvent(effective="2010-01", change=1.0, announced="2009-12")
    s = tax_month(idx, [early], 3)  # latest print is the month before the origin
    assert s.name == TAX and s[pd.Period("2009-11", "M")] == 1.0 and s.drop(pd.Period("2009-11", "M")).eq(0).all()
    assert tax_month(idx, [late], 3).eq(0).all()  # not yet announced at the 2009-11 origin
    assert tax_month(idx, [late], 1)[pd.Period("2010-01", "M")] == 1.0


def test_decide_needs_every_window():
    rows = []
    for c in ("US", "UK", "JP", "EA"):
        for w in ("2000-2026", "to 2012", "from 2013"):
            rows += [{"economy": c, "horizon": 12, "window": w, "design": "direct", "model": "median", "rel_rmse": 0.8},
                     {"economy": c, "horizon": 12, "window": w, "design": "accumulated", "model": "median",
                      "rel_rmse": 0.85 if w == "to 2012" else 0.7}]
    t = pd.DataFrame(rows)
    assert not decide(t)["passes"]
    t.loc[t["design"] == "accumulated", "rel_rmse"] = 0.7
    assert decide(t)["passes"]


def test_the_us_headline_at_12_months_is_the_sum_of_monthly_forecasts():
    from bondpredictor.inflation.accumulated import KEY
    from bondpredictor.inflation.combined import KEY as COMBINED
    from bondpredictor.inflation.combined import headline_model
    from bondpredictor.inflation.regimes import WEIGHTED

    assert headline_model("US", None, 12) == KEY
    assert headline_model("US", [COMBINED, WEIGHTED], 12) == COMBINED  # not forecast: the combination stays
    assert headline_model("US", None, 6) == COMBINED and headline_model("US") == COMBINED
    assert headline_model("UK", [WEIGHTED, KEY], 12) == WEIGHTED  # adopted in the US only


def test_backtest_series_is_the_median_of_the_accumulated_forecasts():
    from bondpredictor.inflation.accumulated import KEY, backtest_series
    from bondpredictor.inflation.scenario import MODELS

    f, _ = _frame()
    res = {("US", j, m): pd.DataFrame({"forecast": f["pi"] + (f["sa1"] / 12).shift(-j) + k * 0.1, "rw": f["pi"]}).dropna()
           for j in range(1, 13) for k, m in enumerate(MODELS)}
    out = backtest_series(res, {"frames": {"US": (f, {})}}, {"US": (12,)})
    r = out[("US", 12, KEY)]
    middle = 12 * 0.1 * (len(MODELS) - 1) / 2  # each model is off by 12 x 0.1 k; the median is the middle one
    assert np.allclose(r["forecast"] - f["tgt12"].reindex(r.index), middle)
    assert np.allclose(r["rw"], f["pi"].reindex(r.index))


def test_the_site_describes_a_mixed_headline():
    from bondpredictor.inflation.site import headline_info

    info = headline_info("US", {3: "ens:combined", 6: "ens:combined", 12: "ens:accumulated", 24: "ens:combined"})
    assert info["acc"] == [12] and info["byH"]["12"] == "ens:accumulated" and info["short"] == "Headline model"
    assert "added up" in info["what"] and info["parts"]

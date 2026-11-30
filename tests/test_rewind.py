"""Edited price histories for the past-prices dashboard: the edits, the weights, the presets and the summary."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bondpredictor.inflation import rewind as RW
from bondpredictor.inflation.data import CountryData

IDX = pd.period_range("2015-01", "2026-11", freq="M")


def _data(seed=0):
    rng = np.random.default_rng(seed)
    n = len(IDX)
    lvl = lambda drift, sd: pd.Series(100 * np.exp(np.cumsum(drift + sd * rng.normal(size=n)) / 100), index=IDX)
    energy, food, core = lvl(0.2, 2.0), lvl(0.25, 0.3), lvl(0.22, 0.1)
    d = lambda s: 100 * np.log(s).diff().fillna(0)
    cpi = pd.Series(100 * np.exp(np.cumsum(0.08 * d(energy) + 0.14 * d(food) + 0.78 * d(core)) / 100), index=IDX)
    oil = lvl(0.0, 8.0)
    cd = CountryData("US", cpi, core, {"energy": energy, "food": food, "services": core * 1.01, "goods": core * 0.99},
                     oil, {})
    return SimpleNamespace(countries={"US": cd})


def test_weights_recover_the_shares():
    w = RW.weights(_data().countries["US"])
    assert w["energy"] == pytest.approx(0.08, abs=0.01)
    assert w["core"] == pytest.approx(0.78, abs=0.03)


def test_edit_is_a_level_shift_from_the_month_on():
    data = _data()
    w = {"core": 0.8, "energy": 0.1, "food": 0.1}
    m = pd.Period("2026-05", "M")  # reference month; known at June (CPI lag 1)
    out = RW.edited(data, "US", {("core", m): 0.5}, w).countries["US"]
    cd = data.countries["US"]
    up = lambda new, old: 100 * np.log(new / old)
    k = m + 1
    assert up(out.core[k], cd.core[k]) == pytest.approx(0.5) and up(out.core.iloc[-1], cd.core.iloc[-1]) == pytest.approx(0.5)
    assert up(out.core[k - 1], cd.core[k - 1]) == pytest.approx(0.0)
    assert up(out.cpi[k], cd.cpi[k]) == pytest.approx(0.4)  # headline by core's weight
    assert up(out.components["services"][k], cd.components["services"][k]) == pytest.approx(0.5)
    assert out.oil.equals(cd.oil) and out.components["energy"].equals(cd.components["energy"])
    assert data.countries["US"] is cd and cd.core.equals(_data().countries["US"].core)  # the original is untouched


def test_oil_edit_moves_no_consumer_price():
    data = _data()
    m = pd.Period("2026-11", "M")  # oil is known in its own month
    out = RW.edited(data, "US", {("oil", m): -20.0}, {"core": 0.8, "energy": 0.1}).countries["US"]
    cd = data.countries["US"]
    assert 100 * np.log(out.oil[m] / cd.oil[m]) == pytest.approx(-20.0)
    assert out.oil[m - 1] == cd.oil[m - 1] and out.cpi.equals(cd.cpi)


def test_window_and_energy_flat_preset():
    data = _data()
    win = RW.window(data, "US")
    assert win["core"][-1] == pd.Period("2026-10", "M") and win["oil"][-1] == pd.Period("2026-11", "M")
    assert len(win["energy"]) == RW.MONTHS
    pre = {p.key: e for p, e in RW.presets(data, "US")}
    act = RW.actual_changes(data, "US")
    flat = pre["energy_flat"]
    # Each month from March 2026 is moved by minus its seasonally adjusted change; February is left alone.
    for key in ("energy", "oil"):
        for m, a in zip(win[key], act[key]):
            if m >= pd.Period("2026-03", "M"):
                assert flat[(key, m)] == pytest.approx(-a)
            else:
                assert (key, m) not in flat
    sa = RW.actual_changes(RW.edited(data, "US", flat, RW.weights(data.countries["US"])), "US")["energy"]
    assert max(abs(v) for m, v in zip(win["energy"], sa) if m >= pd.Period("2026-03", "M")) < 0.5  # about flat


def test_summarise_maps_curves_and_checks_additivity():
    win = {"core": list(pd.period_range("2025-11", "2026-10", freq="M"))}
    labels = [("core", i, v) for i in range(RW.MONTHS) for v in RW.SERIES_BY_KEY["core"].grid if v]
    preset = (RW.Preset("p", "P", "b"), {("core", win["core"][-1]): 0.3, ("core", win["core"][-2]): 0.3})
    # A linear model: each 0.1 of shift in month i adds 0.1 * (i + 1) / 12 to the forecast.
    f = [2.0] + [2.0 + v * (i + 1) / 12 for _, i, v in labels] + [2.0 + 0.3 * 12 / 12 + 0.3 * 11 / 12]
    result = {"meta": {"US": {"labels": labels, "presets": [preset], "window": win}},
              "forecasts": {("US", 12, "ridge"): np.array(f)}}
    s = RW.summarise(result)["US"]
    r = s["models"][12]["ridge"]
    assert r["base"] == 2.0 and r["curves"]["core"][-1][-1] == pytest.approx(0.6)  # the last month, shifted by 0.6
    ck = s["check"][0]
    assert ck["joint"] == pytest.approx(ck["additive"])

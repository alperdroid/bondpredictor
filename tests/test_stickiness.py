"""Stickiness by regime: the gaps, the regime regressions, no look-ahead in the real-time forecast."""

import numpy as np
import pandas as pd
import pytest

from bondpredictor.inflation.regimes import Regimes
from bondpredictor.inflation.stickiness import fit_states, persistence, sticky_backtest

IDX = pd.period_range("1960-01", "2020-12", freq="M")


def _world(seed=0, keep=(0.3, 0.9), h=12):
    """Core inflation whose gap to 2% persists ``keep[s]`` over ``h`` months in regime ``s``; headline = core + an
    energy gap that is gone ``h`` months later.  Regime: elevated in alternating 10-year spells."""
    rng = np.random.default_rng(seed)
    n = len(IDX)
    s = ((np.arange(n) // 120) % 2).astype(int)
    core = np.full(n, 2.0)
    for t in range(h, n):
        core[t] = 2.0 + keep[s[t - h]] * (core[t - h] - 2.0) + rng.normal(scale=1.0)
    energy = rng.normal(scale=1.0, size=n)
    pi = core + energy
    f = pd.DataFrame({"pi": pi, "core": core}, index=IDX)
    f[f"tgt{h}"] = f["pi"].shift(-h)
    regs = Regimes(pd.DataFrame(np.eye(3)[np.where(s == 1, 1, 0)], index=IDX, columns=range(3)))
    return f, regs, s


def test_fit_states_recovers_regime_persistence():
    f, _, s = _world()
    from bondpredictor.inflation.stickiness import design, gaps

    g = gaps(f, 12).dropna()
    X, y = design(g)
    p = (pd.Series(s, index=IDX).reindex(g.index) == 1).astype(float).to_numpy()
    B, b_all = fit_states(X, y, p, shrink=0.0)
    assert 1 + B[0, 2] == pytest.approx(0.3, abs=0.2)  # normal: little of the core gap left (noisy: low variance)
    assert 1 + B[1, 2] == pytest.approx(0.9, abs=0.15)  # elevated: most of it left
    assert B[1, 2] - B[0, 2] > 0.25
    assert 1 + B[0, 1] == pytest.approx(0.0, abs=0.15)  # the energy gap is gone in both
    Bs, _ = fit_states(X, y, p, shrink=1e9)
    assert np.allclose(Bs[0], b_all) and np.allclose(Bs[1], b_all)  # full shrinkage: the all-regime fit


def test_no_look_ahead():
    f, regs, _ = _world()
    k = pd.Period("2005-06", "M")
    base = sticky_backtest(f, regs, 12, method="hmm", start=str(k), end=str(k))
    g = f.copy()
    g.loc[g.index > k - 12, "tgt12"] += 30.0  # outcomes not yet published at k
    g.loc[g.index > k, ["pi", "core"]] += 30.0  # data after k
    moved = sticky_backtest(g, regs, 12, method="hmm", start=str(k), end=str(k))
    assert base["forecast"].iloc[0] == pytest.approx(moved["forecast"].iloc[0])


def test_pooled_ignores_regimes_and_regime_model_uses_them():
    f, regs, _ = _world()
    a = sticky_backtest(f, regs, 12, start="2000-01", end="2000-12", pooled=True)
    assert (a["p_elev"] == 0).all() and np.allclose(a["keep_C_normal"], a["keep_C_elevated"])
    b = sticky_backtest(f, regs, 12, start="2000-01", end="2000-12")
    assert (b["keep_C_elevated"] - b["keep_C_normal"]).mean() > 0.3


def test_persistence_table_and_bootstrap():
    f, regs, _ = _world()
    t = persistence({"X": f}, {"X": regs}, h=12, n_boot=50, first="1961-01")
    d = t[(t.measure == "core gap kept") & (t.regime == "elevated - normal")].iloc[0]
    assert d["estimate"] > 0.3 and d["lo"] > 0
    e = t[(t.measure == "energy gap kept") & (t.regime == "all")].iloc[0]
    assert abs(e["estimate"]) < 0.15

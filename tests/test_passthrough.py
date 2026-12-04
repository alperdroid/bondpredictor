"""The pass-through predictor: its definition, its group, no change to the original frame."""

import numpy as np
import pandas as pd

from bondpredictor.inflation.passthrough import CORE, REGIME, add_feature
from bondpredictor.inflation.regimes import Regimes


def _frame():
    idx = pd.period_range("2000-01", periods=24, freq="M")
    f = pd.DataFrame({"pi": np.linspace(2, 5, 24), "core": np.linspace(2, 3, 24), "core_sa6": np.linspace(1, 4, 24)}, index=idx)
    return f, {"pi": "own", "core": "own", "core_sa6": "own"}


def test_core_feature():
    f, g = _frame()
    f2, g2 = add_feature(f, g, "core")
    assert np.allclose(f2[CORE], (f["pi"] - f["core"]) * (f["core_sa6"] - 2.0))
    assert g2[CORE] == "own" and CORE not in g and CORE not in f  # the inputs are not modified


def test_regime_feature_uses_the_elevated_probability():
    f, g = _frame()
    now = pd.DataFrame(0.0, index=f.index, columns=range(3))
    now.iloc[12:, 1] = 1.0  # elevated (hidden Markov state 1) from month 13
    now.iloc[:12, 0] = 1.0
    f2, g2 = add_feature(f, g, "regime", Regimes(now))
    gap = f["pi"] - f["core"]
    assert np.allclose(f2[REGIME].iloc[:12], 0.0) and np.allclose(f2[REGIME].iloc[12:], gap.iloc[12:])
    assert g2[REGIME] == "own"

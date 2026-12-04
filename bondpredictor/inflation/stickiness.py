"""How sticky inflation is in each regime, and a forecast whose stickiness switches with the regime.

Stickiness is measured on three gaps at each forecast origin ``t`` (the latest print, as published by then):

* the core gap ``C = core - 2``: how far core inflation is from 2%;
* the energy gap ``E = headline - core``: food, energy and other non-core prices;
* the change ``h`` months later, ``y = headline(t + h) - headline(t)`` (the forecast target minus no change).

The regression ``y = a + b E + c C`` gives, per regime, the share of the energy gap still there ``h`` months later
(``1 + b``), the share of the core gap still there (``1 + c``) and a drift (``a``).  A second regression,
``core(t + h) - core(t) = a' + p E + c' C``, gives the pass-through of the energy gap into core (``p``) and the core
gap's own persistence (``1 + c'``).

Regimes are the real-time ones of ``regimes.py`` (each month classified with data up to that month), merged into
two: normal and elevated inflation.  The hidden Markov model is the primary method (states 1 and 2, centred near
5% and 10%, are "elevated"); the level thresholds (above 4% is "elevated") and the jump model are checks.

``sticky_backtest``: a forecast from the same regression, estimated in real time (rows whose outcome is published
by the origin, from 1972), each regime's coefficients shrunk towards the all-regime ones with ``SHRINK`` months
of weight, and the two regimes weighted by the probability of each at the origin.  ``pooled`` is the same model
without regimes.

Rules fixed before any of it was run (4 December 2026):

1. Stickiness differs by regime if, at 12 months, the share of the core gap still there is higher in the elevated
   regime than in the normal one, with the 90% block-bootstrap interval of the difference above zero, in the US and
   in the four economies pooled (hidden Markov regimes; origins 1972 to the last with a known outcome).
2. Regimes help forecasting if the regime model's RMSE relative to no change, averaged over the 16 economy-horizon
   cells since 2000, is lower than the pooled model's overall and in each half (target months to 2012 and from
   2013), and averaged over the 12 cells since 1980 (US, UK, Japan).
3. The regime model joins the pool of the weighted combination (``regimes.BENCHMARKS``) if, with it, the
   combination's RMSE relative to no change, averaged over the 16 cells since 2000, is lower overall and in each
   half, and averaged over the 12 cells since 1980.  Otherwise it is reported, not used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = 2.0
FIRST = "1972-01"  # regimes start here (regimes.REGIME_FIRST)
SHRINK = 24.0  # months of weight on the all-regime coefficients (as in regimes.SHRINK)
MIN_ROWS = 60
ELEVATED = {"hmm": (1, 2), "jump": (1, 2), "levels": (2,)}  # states that make up the elevated regime
NAMES = ("normal", "elevated")


def gaps(frame: pd.DataFrame, h: int) -> pd.DataFrame:
    """Per origin: energy gap ``E``, core gap ``C``, the target change ``y`` and core's change ``yc`` ``h`` months on.
    ``h`` months on means the same month as the forecast target (``tgt{h}``)."""
    pi, core = frame["pi"], frame["core"]
    return pd.DataFrame({"pi": pi, "core": core, "E": pi - core, "C": core - TARGET,
                         "y": frame[f"tgt{h}"] - pi, "yc": core.shift(-h) - core}, index=frame.index)


def elevated_prob(regimes, method: str, index: pd.PeriodIndex) -> pd.Series:
    """Probability of the elevated regime at each origin, as judged at the time (NaN before regimes exist)."""
    now = regimes.now.reindex(index)
    return now[list(ELEVATED[method])].sum(axis=1, min_count=1).clip(0.0, 1.0)


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def fit_states(X: np.ndarray, y: np.ndarray, p: np.ndarray, shrink: float = SHRINK) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of the normal and elevated regimes (rows of the result) and the all-regime ones.

    Each regime's least squares weights each month by the probability of that regime; its coefficients are then
    shrunk towards the all-regime ones: ``(n b_regime + shrink b_all) / (n + shrink)``, ``n`` the months of weight.
    """
    b_all = np.linalg.lstsq(X, y, rcond=None)[0]
    out = []
    for w in (1.0 - p, p):
        n = float(w.sum())
        if n < X.shape[1] + 2:
            out.append(b_all)
            continue
        b = _wls(X, y, w)
        out.append((n * b + shrink * b_all) / (n + shrink))
    return np.array(out), b_all


def design(g: pd.DataFrame, target: str = "y") -> tuple[np.ndarray, np.ndarray]:
    return np.column_stack([np.ones(len(g)), g["E"], g["C"]]), g[target].to_numpy(float)


def sticky_backtest(frame: pd.DataFrame, regimes, h: int, method: str = "hmm", start: str = "1972-01",
                    end: str | None = None, first: str = FIRST, pooled: bool = False, shrink: float = SHRINK,
                    min_rows: int = MIN_ROWS) -> pd.DataFrame:
    """Real-time forecasts: ``forecast``, ``rw``, ``actual``, the elevated-regime probability ``p_elev`` and, per
    regime, the shares of the energy and core gaps expected to remain (``keep_E_<regime>``, ``keep_C_<regime>``)."""
    g = gaps(frame, h)
    idx = frame.index
    p = elevated_prob(regimes, method, idx).to_numpy(float) if regimes is not None else np.zeros(len(idx))
    if pooled:
        p = np.where(np.isfinite(p), 0.0, np.nan)
    X, y = design(g)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(p) & (idx >= pd.Period(first, "M"))
    known = ok & np.isfinite(y)
    lo = idx.searchsorted(pd.Period(start, "M"))
    hi = len(idx) - 1 if end is None else idx.searchsorted(pd.Period(end, "M"), side="right") - 1
    rows = []
    for k in range(lo, hi + 1):
        if not ok[k]:
            continue
        train = known.copy()
        train[k - h + 1:] = False  # outcomes of origins after k - h are not published at k
        if train.sum() < min_rows:
            continue
        B, _ = fit_states(X[train], y[train], p[train], shrink)
        pk = 0.0 if pooled else p[k]
        change = (1.0 - pk) * float(X[k] @ B[0]) + pk * float(X[k] @ B[1])
        rows.append({"date": idx[k], "forecast": g["pi"].iloc[k] + change, "rw": g["pi"].iloc[k],
                     "actual": frame[f"tgt{h}"].iloc[k], "p_elev": pk,
                     **{f"keep_E_{n}": 1.0 + B[s, 1] for s, n in enumerate(NAMES)},
                     **{f"keep_C_{n}": 1.0 + B[s, 2] for s, n in enumerate(NAMES)}})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def persistence(frames: dict[str, pd.DataFrame], regimes: dict, method: str = "hmm", h: int = 12, codes=None,
                n_boot: int = 1000, block: int = 24, seed: int = 0, first: str = FIRST,
                last: str | None = None) -> pd.DataFrame:
    """Full-sample stickiness by regime: shares of the core and energy gaps still there ``h`` months on, the drift,
    energy pass-through into core, and core's own persistence, with 90% block-bootstrap intervals and the difference
    elevated minus normal.  Each regime's regression weights months by the probability of that regime (no
    shrinkage).  ``codes`` pooled together; the bootstrap resamples blocks of ``block`` months within each economy."""
    codes = list(codes or frames)
    parts = []
    for c in codes:
        g = gaps(frames[c], h)
        g["p"] = elevated_prob(regimes[c], method, g.index)
        g = g.loc[pd.Period(first, "M"):] if last is None else g.loc[pd.Period(first, "M"):pd.Period(last, "M")]
        g = g.dropna(subset=["E", "C", "y", "yc", "p"])
        g["code"] = c
        parts.append(g)
    D = pd.concat(parts)

    def stats(d: pd.DataFrame) -> dict:
        X, y = design(d)
        _, yc = design(d, "yc")
        out = {}
        for name, w in (("normal", 1.0 - d["p"].to_numpy()), ("elevated", d["p"].to_numpy()), ("all", np.ones(len(d)))):
            b, bc = _wls(X, y, w), _wls(X, yc, w)
            out[name] = {"energy gap kept": 1 + b[1], "core gap kept": 1 + b[2], "drift": b[0],
                         "energy into core": bc[1], "core gap kept (core)": 1 + bc[2], "months": float(w.sum())}
        return out

    base = stats(D)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in D.groupby("code", sort=False)]
    draws = []
    for _ in range(n_boot):
        sample = []
        for g in groups:
            n = len(g)
            starts = rng.integers(0, max(1, n - block + 1), size=int(np.ceil(n / block)))
            take = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
            sample.append(g.iloc[take])
        draws.append(stats(pd.concat(sample)))
    rows = []
    for key in ("core gap kept", "energy gap kept", "drift", "energy into core", "core gap kept (core)"):
        for name in ("normal", "elevated", "all"):
            v = np.array([d[name][key] for d in draws])
            rows.append({"measure": key, "regime": name, "estimate": base[name][key],
                         "lo": np.quantile(v, 0.05), "hi": np.quantile(v, 0.95), "months": base[name]["months"]})
        dv = np.array([d["elevated"][key] - d["normal"][key] for d in draws])
        rows.append({"measure": key, "regime": "elevated - normal", "estimate": base["elevated"][key] - base["normal"][key],
                     "lo": np.quantile(dv, 0.05), "hi": np.quantile(dv, 0.95), "months": np.nan})
    return pd.DataFrame(rows)

"""Forecast ranges that cover what they claim: real-time recalibration of the 80% (and 50%) ranges.

Current range (``site._bands``, ``evaluation.conformal_intervals``): the forecast plus the 10th and 90th
percentiles of the last 120 errors known at the origin.  Over 2003-2026 it held 68% of the outcomes, not 80%
(``docs/inflation_ranges.md``).  Every candidate below keeps the forecast and the median error and stretches or
shrinks the two halves of the current range (median to 10th percentile, median to 90th) by a multiplier ``k``;
``k = 1`` is the current range.  Each uses only outcomes known at the origin: the error of an origin ``s`` is known
from ``s + h``.

* ``tracking``: conformal quantile tracking (Angelopoulos, Candes and Tibshirani 2023).  ``k`` starts at 1 and,
  each time the outcome of an earlier range becomes known, rises by 0.05 x 0.8 if the outcome fell outside it and
  falls by 0.05 x 0.2 if inside (never below 0).  Over time 20% of outcomes fall outside, whatever the data do.
* ``calibrated``: split-conformal calibration of the current range.  ``k`` is the (n+1)-corrected 80th
  percentile of the stretch each known outcome would have needed to fall inside its range (n = all known
  outcomes; ``k = 1`` until 24 are known).
* ``long``: the 10th, 50th and 90th percentiles of all known errors, not the last 120 (``k = 1``).

The 50% range (25th to 75th percentile) is recalibrated the same way to 50%.

Rule fixed before the comparison (30 November 2026), for the headline series in the 16 economy-horizon cells,
origins where the current range exists (from 2003): a candidate qualifies if its 80% range's coverage, averaged
over the cells, is between 77.5% and 82.5% over the whole period and in each half (target months to 2012 and from
2013).  Of the qualifying candidates the one with the lowest interval score (80%, averaged over the cells, whole
period) is adopted for the 80% and the 50% range.  If none qualifies, the candidate whose coverage is closest to
80% in its worst window is adopted, and the shortfall is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import interval_scores

WINDOW, MIN_ERRORS, MIN_KNOWN = 120, 36, 24
STEP = 0.05
METHODS = ("current", "tracking", "calibrated", "long")
LEVELS = {0.8: (0.1, 0.9), 0.5: (0.25, 0.75)}


def offsets(r: pd.DataFrame, h: int, q=(0.1, 0.5, 0.9), window: int | None = WINDOW,
            min_errors: int = MIN_ERRORS) -> np.ndarray:
    """Percentiles of the errors known at each origin (rows: origins; columns: ``q``); NaN before enough are known.
    ``window=None``: all known errors."""
    err = (r["actual"] - r["forecast"]).to_numpy(float)
    pos = np.array([p.ordinal for p in r.index])
    out = np.full((len(r), len(q)), np.nan)
    for i, d in enumerate(r.index):
        j = np.searchsorted(pos, (d - h).ordinal, side="right")  # origins up to d - h
        e = err[: j] if window is None else err[max(0, j - window) : j]
        e = e[np.isfinite(e)]
        if len(e) >= min_errors:
            out[i] = np.quantile(e, q)
    return out


def stretch(err: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Multiplier of the two halves (median to lower, median to upper) needed for the error to fall inside."""
    lo, mid, hi = off[:, 0], off[:, 1], off[:, 2]
    up = (err - mid) / np.maximum(hi - mid, 1e-9)
    down = (mid - err) / np.maximum(mid - lo, 1e-9)
    return np.where(err >= mid, up, down)


def multipliers(r: pd.DataFrame, h: int, off: np.ndarray, method: str, coverage: float) -> np.ndarray:
    """``k`` at each origin from the outcomes known by then."""
    n = len(r)
    if method in ("current", "long"):
        return np.ones(n)
    err = (r["actual"] - r["forecast"]).to_numpy(float)
    need = stretch(err, off)
    pos = np.array([p.ordinal for p in r.index])
    k = np.full(n, np.nan)
    if method == "calibrated":
        for i, d in enumerate(r.index):
            j = np.searchsorted(pos, (d - h).ordinal, side="right")
            m = need[:j]
            m = m[np.isfinite(m)]
            if len(m) < MIN_KNOWN:
                k[i] = 1.0
            else:
                level = min(1.0, np.ceil((len(m) + 1) * coverage) / len(m))
                k[i] = float(np.quantile(m, level, method="higher"))
        return k
    if method == "tracking":
        alpha = 1.0 - coverage
        total, known = 0.0, 0  # outcomes of origins [0, known) are already counted
        for i, d in enumerate(r.index):
            j = np.searchsorted(pos, (d - h).ordinal, side="right")
            for s in range(known, j):
                if np.isfinite(need[s]) and np.isfinite(k[s]):
                    total += float(need[s] > k[s]) - alpha
            known = max(known, j)
            k[i] = max(0.0, 1.0 + STEP * total)
        return k
    raise ValueError(method)


def ranges(r: pd.DataFrame, h: int, method: str, coverage: float = 0.8) -> pd.DataFrame:
    """``lo``/``hi`` of the range at each origin (absolute, like the forecast) and the multiplier ``k``."""
    qlo, qhi = LEVELS[coverage]
    off = offsets(r, h, (qlo, 0.5, qhi), window=None if method == "long" else WINDOW)
    k = multipliers(r, h, off, method, coverage)
    f = r["forecast"].to_numpy(float)
    lo = f + off[:, 1] - k * (off[:, 1] - off[:, 0])
    hi = f + off[:, 1] + k * (off[:, 2] - off[:, 1])
    return pd.DataFrame({"lo": lo, "hi": hi, "k": k}, index=r.index)


def live_bands(r: pd.DataFrame, h: int, method: str) -> dict:
    """Offsets from the latest forecast (keys ``q10``, ``q25``, ``q75``, ``q90``) at the last origin of a backtest,
    for the page.  The last origin's own outcome is not known, so it is not used."""
    out = {}
    for cov, (qlo, qhi) in LEVELS.items():
        b = ranges(r, h, method, cov).iloc[-1]
        f = float(r["forecast"].iloc[-1])
        out[f"q{int(qlo * 100)}"], out[f"q{int(qhi * 100)}"] = float(b["lo"]) - f, float(b["hi"]) - f
    return out


WINDOWS = (("all", None, None), ("to 2012", None, "2012-12"), ("from 2013", "2013-01", None))


def compare(series: dict) -> pd.DataFrame:
    """Coverage, width and interval score of every method per (economy, horizon), level and window, on the origins
    where the current range exists.  ``series``: (economy, h) -> backtest frame of the headline."""
    rows = []
    for (c, h), r in series.items():
        for cov in LEVELS:
            bands = {m: ranges(r, h, m, cov) for m in METHODS}
            ok = bands["current"]["lo"].notna().to_numpy() & r["actual"].notna().to_numpy()
            t = r.index + (h - 1)
            for win, a, b in WINDOWS:
                m = ok.copy()
                if a:
                    m &= t >= pd.Period(a, "M")
                if b:
                    m &= t <= pd.Period(b, "M")
                for name, bd in bands.items():
                    sc = interval_scores(r["actual"][m], bd["lo"][m], bd["hi"][m], alpha=1 - cov)
                    rows.append({"economy": c, "horizon": h, "level": cov, "window": win, "method": name,
                                 "k_last": float(bd["k"].iloc[-1]), **sc})
    return pd.DataFrame(rows)


def decide(table: pd.DataFrame) -> dict:
    """The rule in the module docstring, on the 80% ranges."""
    t = table[table["level"] == 0.8]
    avg = t.groupby(["window", "method"])[["coverage", "width", "interval_score"]].mean()
    gap = {m: max(abs(avg.loc[(w, m), "coverage"] - 0.8) for w, _, _ in WINDOWS) for m in METHODS}
    ok = [m for m in METHODS if gap[m] <= 0.025]
    if ok:
        chosen = min(ok, key=lambda m: avg.loc[("all", m), "interval_score"])
    else:
        chosen = min(METHODS, key=lambda m: gap[m])
    return {"chosen": chosen, "qualifying": ok, "gap": gap, "avg": avg}

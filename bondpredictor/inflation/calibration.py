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

Outcome (30 November 2026, ``docs/inflation_calibration.md``): none qualified.  The fallback, ``calibrated``,
held 81% of outcomes on average but 71% to 2012 and 85% from 2013, had a worse interval score, and stretched the
latest 12- and 24-month ranges to implausible widths.  Instead the published ranges use ``wide``: the 5th and
95th percentiles of the last 120 known errors for the 80% range, the 20th and 80th for the 50% range.  It was
tried after the comparison, not fixed before it, and chosen by the user over the fallback.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import PUBLISHED_Q80, interval_scores

WINDOW, MIN_ERRORS, MIN_KNOWN = 120, 36, 24
STEP = 0.05
PRESET = ("current", "tracking", "calibrated", "long")  # the candidates the rule chose among
METHODS = PRESET + ("wide",)
LEVELS = {0.8: (0.1, 0.9), 0.5: (0.25, 0.75)}
WIDE = {0.8: PUBLISHED_Q80, 0.5: (0.2, 0.8)}  # the published ranges since 30 November 2026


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
    if method in ("current", "long", "wide"):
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
    qlo, qhi = (WIDE if method == "wide" else LEVELS)[coverage]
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
    gap = {m: max(abs(avg.loc[(w, m), "coverage"] - 0.8) for w, _, _ in WINDOWS) for m in PRESET}
    ok = [m for m in PRESET if gap[m] <= 0.025]
    if ok:
        chosen = min(ok, key=lambda m: avg.loc[("all", m), "interval_score"])
    else:
        chosen = min(PRESET, key=lambda m: gap[m])
    return {"chosen": chosen, "qualifying": ok, "gap": gap, "avg": avg}


def history_stretch(weighted: dict, end: str = "1999-12", horizons=(3, 6, 12, 24)) -> dict[int, float]:
    """The stretch of the current 80% range that would have held 80% of outcomes known by ``end``, pooled over the
    economies: ``weighted`` = (economy, h, model) -> backtest of the weighted combination from 1972."""
    out = {}
    for h in horizons:
        need = []
        for (c, hh, _), r in weighted.items():
            if hh != h:
                continue
            r = r[r.index <= pd.Period(end, "M")]
            m = stretch((r["actual"] - r["forecast"]).to_numpy(float), offsets(r, h, (0.1, 0.5, 0.9)))
            need.append(m[np.isfinite(m) & (r.index <= pd.Period(end, "M") - h)])
        if need:
            out[h] = float(np.quantile(np.concatenate(need), 0.8))
    return out


NAMES = {"current": "Until November 2026 (10th-90th)", "tracking": "Tracking (pre-set)",
         "calibrated": "Calibrated (pre-set)", "long": "All known errors (pre-set)",
         "wide": "Published since 30 November 2026 (5th-95th)"}
PLACES = {"US": "US", "UK": "UK", "JP": "Japan", "EA": "Euro area"}


def render(table: pd.DataFrame, verdict: dict, series: dict, hist: dict | None = None) -> str:
    avg = verdict["avg"]
    a50 = table[table["level"] == 0.5].groupby(["window", "method"])[["coverage", "width", "interval_score"]].mean()
    v = lambda w, m, col="coverage", A=avg: A.loc[(w, m), col]
    pc = lambda x: f"{100 * x:.0f}%"
    L = ["<!-- Generated by `python -m bondpredictor.inflation calibrate`. -->", "",
         "# Forecast ranges that cover 80%", "",
         "The published 80% range is now the forecast plus the 5th and 95th percentiles of its last 120 known errors, "
         "not the 10th and 90th; the 50% range uses the 20th and 80th, not the 25th and 75th.  Over 2003-2026 the old "
         f"80% range held {pc(v('all', 'current'))} of outcomes and the new one {pc(v('all', 'wide'))} "
         f"({pc(v('to 2012', 'wide'))} to 2012, {pc(v('from 2013', 'wide'))} from 2013), with a lower interval "
         f"score in both halves.  The 50% range now holds {pc(v('all', 'wide', A=a50))} "
         f"(was {pc(v('all', 'current', A=a50))}).", "",
         "## How it was chosen", ""]
    cal = "calibrated"
    big = max(((c, h, live_bands(r, h, cal)) for (c, h), r in series.items()), key=lambda x: x[2]["q90"] - x[2]["q10"])
    L += ["* **A rule fixed before the comparison** (`calibration.py`, committed first): three real-time candidates "
          "qualify if their coverage, averaged over the 16 economy-horizon cells, is within 77.5-82.5% over the whole "
          "period and in each half; the lowest interval score among them wins.  Tracking raises a multiplier on the "
          "range after each known miss and lowers it after each hit; calibrated sets the multiplier so that past "
          "ranges would have held 80%; the third uses all known errors, not the last 120.",
          f"* **None qualified.**  The fallback in the rule picked the calibrated range: {pc(v('all', cal))} on "
          f"average, but {pc(v('to 2012', cal))} to 2012 and {pc(v('from 2013', cal))} from 2013, an interval score "
          f"of {v('all', cal, 'interval_score'):.2f} against {v('all', 'current', 'interval_score'):.2f}, and very "
          f"wide ranges now (widest: {PLACES[big[0]]}, {big[1]} months ahead, from {-big[2]['q10']:.1f} points below "
          f"to {big[2]['q90']:.1f} points above the forecast).  The last 120 errors already include "
          "the 2021-23 surge, and the multiplier, learned from earlier ranges that missed it, stretches them again.",
          f"* **The published range was tried after the comparison.**  Taking the 5th and 95th percentiles of the same "
          f"errors holds {pc(v('all', 'wide'))} with an interval score of {v('all', 'wide', 'interval_score'):.2f} "
          f"(to 2012: {v('to 2012', 'wide', 'interval_score'):.2f} against "
          f"{v('to 2012', 'current', 'interval_score'):.2f}; from 2013: {v('from 2013', 'wide', 'interval_score'):.2f} "
          f"against {v('from 2013', 'current', 'interval_score'):.2f}).  It was chosen over the fallback on 30 "
          "November 2026; it is not a pre-registered result."]
    cw = table[(table["level"] == 0.8) & (table["window"] == "all") & (table["method"] == "wide")].set_index(["economy", "horizon"])["coverage"]
    low = [f"{PLACES[c]} at {h} months ({pc(x)})" for (c, h), x in cw.items() if x < 0.75]
    high = [f"{PLACES[c]} at {h} months ({pc(x)})" for (c, h), x in cw.items() if round(100 * x) > 85]
    if low or high:
        L.append("* **Uneven by cell.**  " + (f"Still short of 80%: {'; '.join(low)}.  " if low else "")
                 + (f"Above 85%: {'; '.join(high)}." if high else ""))
    if hist:
        vals = [f"{hist[h]:.2f}" for h in sorted(hist)]
        ks = ", ".join(vals[:-1]) + " and " + vals[-1]
        L.append(f"* **No range built from past errors covers 80% in every period.**  Over 1972-1999 (US, UK, Japan) "
                 f"the old range would have needed a stretch of {ks} at 3, 6, 12 and 24 months to hold 80%: below 1, "
                 "because volatility was falling and past errors were larger than later ones.  Since 2000 it held too "
                 "few.  Whether a range built from the past covers depends on whether volatility rises or falls next.")
    L += ["", "## Averages over the 16 cells", "", "| Window | Range | 80%: coverage | width (pp) | interval score | "
          "50%: coverage | width (pp) | interval score |", "|---|---|---|---|---|---|---|---|"]
    for w, _, _ in WINDOWS:
        for m in METHODS:
            L.append(f"| {w} | {NAMES[m]} | {pc(v(w, m))} | {v(w, m, 'width'):.2f} | {v(w, m, 'interval_score'):.2f} | "
                     f"{pc(v(w, m, A=a50))} | {v(w, m, 'width', a50):.2f} | {v(w, m, 'interval_score', a50):.2f} |")
    t = table[(table["level"] == 0.8) & (table["window"] == "all")].pivot_table(
        index=["economy", "horizon"], columns="method", values=["coverage", "interval_score"])
    L += ["", "## By economy and horizon (80% range, whole period)", "",
          "| Economy | Horizon | Coverage, until Nov 2026 | Coverage, published | Score, until Nov 2026 | Score, published | "
          "Latest 80% range, until Nov 2026 (pp around the forecast) | Latest 80% range, published |",
          "|---|---|---|---|---|---|---|---|"]
    for (c, h), row in t.iterrows():
        r = series[(c, h)]
        a, b = live_bands(r, h, "current"), live_bands(r, h, "wide")
        L.append(f"| {PLACES[c]} | {h} | {pc(row[('coverage', 'current')])} | {pc(row[('coverage', 'wide')])} | "
                 f"{row[('interval_score', 'current')]:.2f} | {row[('interval_score', 'wide')]:.2f} | "
                 f"{a['q10']:+.1f} to {a['q90']:+.1f} | {b['q10']:+.1f} to {b['q90']:+.1f} |")
    L += ["", "Headline series of each cell (the headline combination or the weighted combination), origins from 2003 "
          "(36 known errors needed first; later in the euro area); halves by the month forecast.  Interval score: "
          "Gneiting and Raftery, width plus a penalty for misses, lower is better."]
    return "\n".join(L) + "\n"

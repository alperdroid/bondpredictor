"""Forecast ranges that widen with volatility: GARCH-scaled errors against the plain empirical ones.

Current 80% range (site and report): the forecast plus the 10th and 90th percentiles of the last 120 errors known at
the origin (``evaluation.conformal_intervals``, ``site._bands``).  GARCH-scaled range: the same, except that each
past error is first divided by the volatility expected at its own origin, and the two percentiles are multiplied
back by the volatility expected now (filtered historical simulation).  The window, the percentiles and the
forecasts are unchanged; only the scaling is new.

Volatility: a GARCH(1,1) on the monthly innovations of inflation, the residuals of an AR(12) on the seasonally
adjusted monthly change in log CPI (``sa1``, one-sided, as the models see it), fitted on the data published by
the origin, refitted every 12 months and filtered every month in between.  The scale for horizon ``h`` is the
square root of the summed variance forecasts of the months that enter the target y/y rate and are not yet
published: months 1 to min(h, 12) after the latest print, and months h-11 to h for h above 12.

Rule fixed before the comparison (30 November 2026): the GARCH-scaled range replaces the current one if, for the
headline series in the 16 economy-horizon cells since 2000, its interval score (Gneiting and Raftery, 80%)
averaged over the cells is lower over the whole period and in each half (target months to 2012 and from 2013),
and its average coverage is no further from 80% than the current range's.  Ranges scaled by an exponentially
weighted average of squared innovations (RiskMetrics, lambda 0.97 a month, nothing estimated) are shown as a check.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .evaluation import interval_scores

WINDOW, MIN_ERRORS, Q = 120, 36, (0.1, 0.9)
AR_LAGS = 12
LAMBDA = 0.97
HMAX = 24


def _months(h: int) -> slice:
    """Positions (0 = first month after the latest print) of the unpublished months in the target y/y rate."""
    return slice(0, min(h, 12)) if h <= 12 else slice(h - 12, h)


def garch_scales(frame: pd.DataFrame, horizons, start: str = "1972-01", train_start: str = "1960-01",
                 min_train: int = 120, refit_every: int = 12, kind: str = "garch") -> pd.DataFrame:
    """Expected error scale at each origin and horizon (columns ``s{h}``), from data published by the origin."""
    from arch import arch_model

    x = frame["sa1"].to_numpy(float)
    idx = frame.index
    first = idx.searchsorted(pd.Period(start, "M"))
    t0 = max(idx.searchsorted(pd.Period(train_start, "M")), int(np.flatnonzero(np.isfinite(x))[0]))
    out = {h: np.full(len(idx), np.nan) for h in horizons}
    params, fitted_at = None, -10**9
    for k in range(first, len(idx)):
        y = x[t0 : k + 1]
        if len(y) < min_train or not np.all(np.isfinite(y)):
            continue
        if kind == "ewma":
            # AR(12) residuals by OLS on the data so far, then the exponentially weighted variance.
            X = np.column_stack([np.ones(len(y) - AR_LAGS)] + [y[AR_LAGS - j - 1 : len(y) - j - 1] for j in range(AR_LAGS)])
            b = np.linalg.lstsq(X, y[AR_LAGS:], rcond=None)[0]
            u = y[AR_LAGS:] - X @ b
            w = LAMBDA ** np.arange(len(u))[::-1]
            var = np.full(HMAX, np.sum(w * u**2) / np.sum(w))
        else:
            am = arch_model(y, mean="AR", lags=AR_LAGS, vol="GARCH", p=1, q=1, dist="normal", rescale=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if params is None or k - fitted_at >= refit_every:
                    res = am.fit(disp="off", starting_values=params)
                    params, fitted_at = res.params, k
                else:
                    res = am.fix(params)
                var = np.asarray(res.forecast(horizon=HMAX, reindex=False).variance)[-1]
        for h in horizons:
            out[h][k] = float(np.sqrt(np.sum(var[_months(h)])))
    return pd.DataFrame({f"s{h}": v for h, v in out.items()}, index=idx)


def scaled_intervals(r: pd.DataFrame, scale: pd.Series, h: int, window: int = WINDOW, min_errors: int = MIN_ERRORS,
                     q=Q) -> pd.DataFrame:
    """Like ``conformal_intervals``, with each error divided by the scale at its origin and the percentiles
    multiplied by the scale now.  Errors of origins up to ``d - h`` are known at ``d``."""
    s = scale.reindex(r.index).to_numpy(float)
    z = ((r["actual"] - r["forecast"]).to_numpy(float)) / s
    f = r["forecast"].to_numpy(float)
    lo, hi = np.full(len(r), np.nan), np.full(len(r), np.nan)
    pos = np.array([p.ordinal for p in r.index])
    for i, d in enumerate(r.index):
        j = np.searchsorted(pos, (d - h).ordinal, side="right")
        e = z[max(0, j - window) : j]
        e = e[np.isfinite(e)]
        if len(e) >= min_errors and np.isfinite(s[i]):
            lo[i], hi[i] = f[i] + s[i] * np.quantile(e, q[0]), f[i] + s[i] * np.quantile(e, q[1])
    return pd.DataFrame({"lo": lo, "hi": hi}, index=r.index)


def compare(series: dict, scales: dict, start: str = "2000-01") -> pd.DataFrame:
    """Coverage, width and interval score of the three ranges per (economy, horizon) and window, on the
    origins where all three exist.  ``series``: (economy, h) -> forecast frame; ``scales``: kind -> economy -> frame."""
    rows = []
    for (c, h), r in series.items():
        ones = pd.Series(1.0, index=r.index)
        bands = {"current": scaled_intervals(r, ones, h)}
        for kind, by in scales.items():
            bands[kind] = scaled_intervals(r, by[c][f"s{h}"], h)
        ok = np.ones(len(r), bool) & (r.index >= pd.Period(start, "M")) & r["actual"].notna().to_numpy()
        for b in bands.values():
            ok &= b["lo"].notna().to_numpy()
        t = r.index + (h - 1)
        for win, m in (("all", ok), ("to 2012", ok & (t <= pd.Period("2012-12", "M"))),
                       ("from 2013", ok & (t >= pd.Period("2013-01", "M")))):
            for name, b in bands.items():
                sc = interval_scores(r["actual"][m], b["lo"][m], b["hi"][m])
                rows.append({"economy": c, "horizon": h, "window": win, "range": name, **sc})
    return pd.DataFrame(rows)


def decide(table: pd.DataFrame) -> dict:
    """The rule: lower average interval score overall and in each half, coverage no further from 80%."""
    avg = table.groupby(["window", "range"])[["coverage", "width", "interval_score"]].mean()
    score_ok = all(avg.loc[(w, "garch"), "interval_score"] < avg.loc[(w, "current"), "interval_score"]
                   for w in ("all", "to 2012", "from 2013"))
    cov_ok = abs(avg.loc[("all", "garch"), "coverage"] - 0.8) <= abs(avg.loc[("all", "current"), "coverage"] - 0.8)
    return {"adopt": bool(score_ok and cov_ok), "score_ok": bool(score_ok), "coverage_ok": bool(cov_ok), "avg": avg}


def headline_series(results: dict, codes=("US", "UK", "JP", "EA"), horizons=(3, 6, 12, 24)) -> dict:
    """The backtest of each economy's headline at each horizon (``combined.headline_model``)."""
    from .combined import headline_model
    from .report import collect

    out = {}
    for c in codes:
        for h in horizons:
            res = collect(results, c, h)
            head = headline_model(c, list(res), h)
            if head in res:
                out[(c, h)] = res[head].assign(head=head)
    return out


HEADS = {"ens:combined": "Headline combination", "ens:weighted": "Weighted combination",
         "ens:accumulated": "Sum of monthly forecasts"}


def _cells(keys) -> str:
    by = {}
    for c, h in keys:
        by.setdefault(c, []).append(str(h))
    parts = [f"{c} at " + (", ".join(v[:-1]) + " and " + v[-1] if len(v) > 1 else v[0]) + " months" for c, v in by.items()]
    return "; ".join(parts)


def render(table: pd.DataFrame, verdict: dict, heads: dict) -> str:
    avg = verdict["avg"]
    names = {"current": "Current (last 120 errors)", "garch": "GARCH-scaled", "ewma": "EWMA-scaled (check)"}
    L = ["<!-- Generated by `python -m bondpredictor.inflation ranges`. -->", "",
         "# Forecast ranges that widen with volatility", "",
         "The published 80% range was, until 30 November 2026, the headline forecast plus the 10th and 90th "
         "percentiles of its last 120 known errors (it now uses the 5th and 95th: `docs/inflation_calibration.md`).  "
         "It widens only as large errors accumulate.  The GARCH-scaled "
         "range divides each past error by the volatility a GARCH(1,1) expected at that error's origin and "
         "multiplies the percentiles by the volatility expected now (`garch.py`).  Everything else is the same.", ""]
    g, c, e = avg.loc[("all", "garch")], avg.loc[("all", "current")], avg.loc[("all", "ewma")]
    whole = table[table["window"] == "all"].pivot_table(index=["economy", "horizon"], columns="range", values="interval_score")
    cells = list(whole.index)
    wins = [k for k in cells if whole.loc[k, "garch"] < whole.loc[k, "current"]]
    L += [f"* **Interval score** (width plus a penalty for misses; lower is better), averaged over the 16 cells: "
          f"{g['interval_score']:.2f} GARCH-scaled against {c['interval_score']:.2f} current "
          f"(to 2012: {avg.loc[('to 2012', 'garch'), 'interval_score']:.2f} against "
          f"{avg.loc[('to 2012', 'current'), 'interval_score']:.2f}; from 2013: "
          f"{avg.loc[('from 2013', 'garch'), 'interval_score']:.2f} against "
          f"{avg.loc[('from 2013', 'current'), 'interval_score']:.2f}).",
          f"* **Coverage** (share of outcomes inside the 80% range): {100 * g['coverage']:.0f}% GARCH-scaled, "
          f"{100 * c['coverage']:.0f}% current; average width {g['width']:.2f} and {c['width']:.2f} points.",
          f"* **By cell**: the GARCH-scaled score is lower in {len(wins)} of the {len(cells)} cells"
          + (f" ({_cells(wins)})" if wins else "") + ".",
          f"* **EWMA-scaled check**: interval score {e['interval_score']:.3f} against {c['interval_score']:.3f} current "
          f"(to 2012: {avg.loc[('to 2012', 'ewma'), 'interval_score']:.2f} against "
          f"{avg.loc[('to 2012', 'current'), 'interval_score']:.2f}; from 2013: "
          f"{avg.loc[('from 2013', 'ewma'), 'interval_score']:.2f} against "
          f"{avg.loc[('from 2013', 'current'), 'interval_score']:.2f}), coverage {100 * e['coverage']:.0f}%.",
          "* **Decision** (rule fixed before the comparison, `garch.py`): "
          + ("the GARCH-scaled range replaces the current one." if verdict["adopt"] else
             "the current range stays" + ("" if verdict["score_ok"] else ": the interval score is not lower in every window")
             + ("" if verdict["coverage_ok"] else ("; " if not verdict["score_ok"] else ": ") + "coverage moves further from 80%")
             + "."), ""]
    L += ["## Averages over the 16 cells", "", "| Window | Range | Coverage | Width (pp) | Interval score |",
          "|---|---|---|---|---|"]
    for (w, r), v in avg.iterrows():
        L.append(f"| {w} | {names[r]} | {100 * v['coverage']:.0f}% | {v['width']:.2f} | {v['interval_score']:.2f} |")
    t = table[table["window"] == "all"].pivot_table(index=["economy", "horizon"], columns="range",
                                                     values=["coverage", "interval_score"])
    L += ["", "## By economy and horizon (whole period)", "",
          "| Economy | Horizon | Headline | Coverage, current | GARCH | EWMA | Score, current | GARCH | EWMA |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (e, h), v in t.iterrows():
        L.append(f"| {e} | {h} | {HEADS.get(heads[(e, h)], heads[(e, h)])} | {100 * v[('coverage', 'current')]:.0f}% | "
                 f"{100 * v[('coverage', 'garch')]:.0f}% | {100 * v[('coverage', 'ewma')]:.0f}% | "
                 f"{v[('interval_score', 'current')]:.2f} | {v[('interval_score', 'garch')]:.2f} | "
                 f"{v[('interval_score', 'ewma')]:.2f} |")
    L += ["", "Evaluated on the origins where all three ranges exist: 36 known errors are needed first, so from 2003 "
          "at 3 months to 2005 at 24 months (later in the euro area); halves by the month forecast."]
    return "\n".join(L) + "\n"

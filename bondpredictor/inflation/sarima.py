"""Seasonal ARIMA (Box-Jenkins) benchmark for the y/y inflation target.

The price level is modelled as ARIMA(p,1,q)(P,1,Q)_12 on 100 x log CPI, not seasonally adjusted: an ARMA, without
constant, for the regular and seasonal difference of the price level.  The orders, p and q in 0-2 and P and Q in
0-1, are chosen by AIC every 12 months; the coefficients are re-estimated every month on an expanding window from
1960 (where the data start later, from the start), like the other models.  Forecasts are iterated month by month
and turned into the y/y rate ``h`` months after the latest print, so the published months and the months leaving
the 12-month window (the base effect) enter exactly.

Each origin uses only the prices published by then (the known-at grid of ``frame["logp"]``).  Nothing else is
used: no predictors, no tax events.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

ORDERS = tuple(((p, 1, q), (P, 1, Q, 12)) for p in range(3) for q in range(3) for P in range(2) for Q in range(2))
AIRLINE = ((0, 1, 1), (0, 1, 1, 12))
TRAIN_START = "1960-01"


def _model(y: np.ndarray, order, seasonal):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    # simple_differencing: the ARMA is fitted to the differenced series directly (about twice as fast); the
    # forecasts are integrated back to levels in ``path``.
    return SARIMAX(y, order=order, seasonal_order=seasonal, simple_differencing=True, concentrate_scale=True)


def fit(y: np.ndarray, order, seasonal, start_params=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _model(y, order, seasonal).fit(disp=False, start_params=start_params, maxiter=200)


def select(y: np.ndarray, orders=ORDERS):
    """The orders with the lowest AIC (all have the same differencing, so the AICs are comparable)."""
    best, best_aic = AIRLINE, np.inf
    for order, seasonal in orders:
        try:
            r = fit(y, order, seasonal)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(r.aic) and r.aic < best_aic:
            best, best_aic = (order, seasonal), r.aic
    return best


def path(y: np.ndarray, res, steps: int) -> np.ndarray:
    """Levels of the next ``steps`` months: forecasts of the regular and seasonal difference, integrated."""
    z = np.asarray(res.forecast(steps), dtype=float)
    ext = list(y[-13:])
    for v in z:
        ext.append(v + ext[-1] + ext[-12] - ext[-13])
    return np.array(ext[13:])


def yoy_forecasts(y: np.ndarray, levels: np.ndarray, horizons) -> dict[int, float]:
    """y/y rate (100 x log change) ``h`` months after the last observation of ``y``."""
    ext = np.concatenate([y, levels])
    n = len(y) - 1
    return {h: float(ext[n + h] - ext[n + h - 12]) for h in horizons}


def sarima_backtest(frame: pd.DataFrame, horizons, start: str = "2000-01", end: str | None = None,
                    train_start: str = TRAIN_START, min_train: int = 120, reselect_every: int = 12,
                    orders=ORDERS, progress=None) -> dict[int, pd.DataFrame]:
    """One frame per horizon, one row per origin: ``forecast``, ``rw``, ``actual`` and the orders used (``ar_p``, ``ma_q``,
    seasonal ``sar_p``, ``sma_q``).

    The orders are chosen at the first origin and every ``reselect_every`` months after it; between those the
    coefficients are re-estimated each month, starting from the previous month's.
    """
    horizons = tuple(horizons)
    logp, pi = frame["logp"].to_numpy(float), frame["pi"].to_numpy(float)
    idx = frame.index
    first = idx.searchsorted(pd.Period(start, "M"))
    last = len(idx) - 1 if end is None else idx.searchsorted(pd.Period(end, "M"), side="right") - 1
    t0 = max(idx.searchsorted(pd.Period(train_start, "M")), int(np.flatnonzero(np.isfinite(logp))[0]))
    H = max(horizons)
    rows = {h: [] for h in horizons}
    spec, params, chosen_at = None, None, -10**9
    for k in range(first, last + 1):
        if not np.isfinite(pi[k]):
            continue
        y = logp[t0 : k + 1]
        if not np.all(np.isfinite(y)) or len(y) < min_train:
            continue
        reselect = spec is None or k - chosen_at >= reselect_every
        if reselect:
            spec, params, chosen_at = (select(y, orders) if len(orders) > 1 else orders[0]), None, k
        try:
            res = fit(y, *spec, start_params=params)
        except (ValueError, np.linalg.LinAlgError):
            res = fit(y, *spec)
        params = res.params
        fc = yoy_forecasts(y, path(y, res, H), horizons)
        orders_used = {"ar_p": spec[0][0], "ma_q": spec[0][2], "sar_p": spec[1][0], "sma_q": spec[1][2]}
        for h in horizons:
            tgt = frame[f"tgt{h}"].iloc[k]
            rows[h].append({"date": idx[k], "forecast": fc[h], "rw": pi[k], "actual": tgt, "n_train": len(y),
                            "n_features": 0, "refit": reselect, **orders_used})
        if progress:
            progress(idx[k])
    return {h: pd.DataFrame(r).set_index("date") if r else pd.DataFrame() for h, r in rows.items()}


# Rule fixed before the backtest was run (29 November 2026): the seasonal ARIMA joins the pool of the weighted
# combination (regimes.BENCHMARKS) if, with it, the weighted combination's RMSE relative to no change, averaged
# over the 16 economy-horizon cells since 2000, is lower overall and in each half (target months to 2012 and from
# 2013), and lower averaged over the 12 cells since 1980 (US, UK, Japan).  Otherwise it is shown as a benchmark.

_FRAMES: dict = {}


def _job(args):
    code, horizons, start, end, orders = args
    import threadpoolctl

    with threadpoolctl.threadpool_limits(1):
        return code, sarima_backtest(_FRAMES[code], horizons, start, end, orders=orders)


def run_all(frames: dict, horizons=(3, 6, 12, 24), starts: dict | None = None, end: str | None = None,
            n_jobs: int = 4, log=print, orders=ORDERS, name: str = "sarima") -> dict:
    """``{(economy, horizon, name): frame}``, one process per economy (each origin's fit warm-starts the next)."""
    global _FRAMES
    _FRAMES = {c: (f[0] if isinstance(f, tuple) else f) for c, f in frames.items()}
    starts = starts or {}
    jobs = [(c, tuple(horizons), starts.get(c, "1972-01"), end, orders) for c in _FRAMES]
    out = {}
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork")) as pool:
        for fut in as_completed([pool.submit(_job, j) for j in jobs]):
            code, res = fut.result()
            for h, r in res.items():
                out[(code, h, name)] = r
            log(f"{code}: {len(res[horizons[0]])} origins")
    return out

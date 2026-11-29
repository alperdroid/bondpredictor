"""Real-time expanding-window backtest of the inflation models.

At each forecast origin ``k`` (end of month ``k``):

1. training rows are the months ``j`` whose target has been published by
   ``k`` (``j + h <= k``) and that start no earlier than ``train_start``;
2. at refit dates the model keeps the predictors observed at ``k`` with at
   least ``min_hist`` training observations, and is fitted on those rows;
3. between refits (``refit_every`` months, 12 for the ML models) the frozen
   model is applied to each new month's predictors, refitting early if a
   predictor it uses goes missing;
4. the forecast of y/y inflation is the latest rate plus the forecast
   change.

The random walk forecasts no change; UCSV uses its filtered trend (see
``ucsv.py``) for the months not yet observed.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .features import ANCHOR_HORIZONS, generic_name, horizon_columns

log = logging.getLogger(__name__)

# Own-inflation terms for the AR-type benchmark.
AR_FEATURES = ("pi", "pi_d3", "pi_d12", "sa3", "sa6", "mech", "drop", "tax")


def make_model(name: str, horizon: int, **kw):
    from . import bart, econ, hnn, mrf

    registry = {
        "ols": econ.OLS, "ridge": econ.Ridge, "adalasso": econ.AdaptiveLasso, "enet": econ.ElasticNet,
        "di": econ.DiffusionIndex, "3prf": econ.ThreePassFilter, "csr": econ.SubsetRegression,
        "krr": econ.KernelRidge, "rf": econ.RandomForest, "lgbm": econ.Boosting,
        "mrf": mrf.MacroRandomForest, "bart": bart.BART, "hnn": hnn.HemisphereNN, "mlp": hnn.MLP,
    }
    return registry[name](horizon=horizon, **kw)


# Benchmarks: univariate, no predictors, no target offsets, outside the medians of the ML models.
BENCHMARK_MODELS = ("rw", "ucsv", "ar", "sarima")


@dataclass
class Spec:
    name: str
    model: str  # "rw", "ucsv" or a key of make_model
    kw: dict = field(default_factory=dict)
    features: tuple[str, ...] | None = None  # generic feature names; None = all
    refit_every: int = 12
    window: int | None = None  # rolling window in months (None = expanding)
    train_start: str = "1960-01"
    tier: int = 1  # 1 = econometric ML and benchmarks, 2 = generic deep learning
    offset: str | None = None  # forecast the target minus this predictor (e.g. "mech"; "-name" subtracts minus it), then add it back
    anchor_horizons: tuple[int, ...] = ()  # at these horizons, unless ``offset`` is set, use the frame's anchor_h{h}
    base_horizons: tuple[int, ...] = ()  # at these horizons forecast the deviation from the mechanical base-effect path
    cap_horizons: tuple[int, ...] = ()  # at these horizons also net out announced energy price changes (cap_h{h}, UK)


def design(frame: pd.DataFrame, groups: dict[str, str], h: int):
    """Predictors with horizon-free names, their groups, the latest inflation rate and the target."""
    cols = horizon_columns(frame, groups, h)
    gen = [generic_name(c, h) for c in cols]
    X = frame[cols].copy()
    X.columns = gen
    g = {generic_name(c, h): groups[c] for c in cols}
    return X, g, frame["pi"], frame[f"tgt{h}"]


def _benchmark_change(spec: Spec, X: pd.DataFrame, frame: pd.DataFrame, pi: pd.Series, h: int) -> pd.Series:
    if spec.model == "rw":
        return pd.Series(0.0, index=frame.index)
    tau = frame["ucsv_tau"]
    if h < 12:
        return (h / 12.0) * (tau - X["drop"])
    return tau - pi


def fit_at(Xv: np.ndarray, names: list[str], g: dict[str, str], y: np.ndarray, piv: np.ndarray, k: int, h: int,
           spec: Spec, t0: int, min_train: int = 120, min_hist: int = 60):
    """Fit ``spec`` at origin ``k`` on the rows whose target is published by then.

    Keeps the predictors observed at ``k`` that have at least ``min_hist`` training observations.
    Returns ``(model, cols, n_train)``, or None when there is too little data.
    """
    lo = t0 if spec.window is None else max(t0, k - h - spec.window + 1)
    train = np.arange(lo, k - h + 1)
    train = train[np.isfinite(y[train]) & np.isfinite(piv[train])]
    if len(train) < min_train:
        return None
    ok_now = np.isfinite(Xv[k])
    hist = np.isfinite(Xv[train]).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing columns
        sd = np.nanstd(Xv[train], axis=0)
    cols = [i for i in range(Xv.shape[1]) if ok_now[i] and hist[i] >= min_hist and sd[i] > 1e-12]
    if not cols:
        return None
    feats = [names[i] for i in cols]
    model = make_model(spec.model, h, **spec.kw)
    model.fit(Xv[np.ix_(train, cols)], y[train], feats, [g[f] for f in feats])
    return model, cols, len(train)


def target_offset(spec: Spec, X: pd.DataFrame, frame: pd.DataFrame, h: int) -> np.ndarray:
    """The part of the change in inflation a model does not forecast: it forecasts the target minus this.

    ``spec.offset`` names a column (``-name``: minus it).  Otherwise, at ``spec.base_horizons`` the
    mechanical base-effect path ``mech`` (the change in the y/y rate if the next ``h`` months ran at
    the last six months' pace, given the months that leave the 12-month window), and at
    ``spec.anchor_horizons`` the move of headline towards core.  Zero elsewhere.  At ``spec.cap_horizons``,
    plus the contribution of announced energy price changes not yet in the CPI (``cap_h{h}``, see caps.py).
    """
    if spec.offset:
        sign, col = (-1.0, spec.offset[1:]) if spec.offset.startswith("-") else (1.0, spec.offset)
        off = sign * (X[col] if col in X.columns else frame[col]).to_numpy(dtype=float)  # may be a non-feature column
    elif h in spec.base_horizons and "mech" in X.columns:
        off = X["mech"].to_numpy(dtype=float)
    elif h in spec.anchor_horizons and f"anchor_h{h}" in frame:
        off = frame[f"anchor_h{h}"].to_numpy(dtype=float)
    else:
        off = np.zeros(len(X))
    if h in spec.cap_horizons and f"cap_h{h}" in frame:
        off = off + np.nan_to_num(frame[f"cap_h{h}"].to_numpy(dtype=float))
    return off


def run_backtest(frame: pd.DataFrame, groups: dict[str, str], h: int, spec: Spec, start: str = "2000-01",
                 end: str | None = None, min_train: int = 120, min_hist: int = 60,
                 explain: bool = False) -> pd.DataFrame:
    """One row per origin: ``forecast``, ``rw``, ``actual`` (NaN until realised) and diagnostics."""
    if spec.model == "sarima":  # fitted on the price level, not on the predictors (sarima.py)
        from .sarima import sarima_backtest

        return sarima_backtest(frame, (h,), start, end, train_start=spec.train_start, min_train=min_train)[h]
    X, g, pi, tgt = design(frame, groups, h)
    if spec.features is not None:
        X = X[[c for c in spec.features if c in X]]
    y = (tgt - pi).to_numpy()
    off = target_offset(spec, X, frame, h)
    y = y - off
    idx = frame.index
    first = idx.searchsorted(pd.Period(start, "M"))
    last = len(idx) - 1 if end is None else idx.searchsorted(pd.Period(end, "M"), side="right") - 1
    t0 = max(idx.searchsorted(pd.Period(spec.train_start, "M")), 0)
    Xv = X.to_numpy(dtype=float)
    piv = pi.to_numpy(dtype=float)
    bench = _benchmark_change(spec, X, frame, pi, h).to_numpy() if spec.model in ("rw", "ucsv") else None
    rows = []
    model, feats, cols, fitted_at, n_train = None, [], [], -10**9, 0
    for k in range(first, last + 1):
        if not np.isfinite(piv[k]):
            continue
        extra = {}
        if bench is not None:
            change = bench[k]
            if not np.isfinite(change):
                continue
        else:
            due = model is None or k - fitted_at >= spec.refit_every or not np.all(np.isfinite(Xv[k, cols]))
            if due:
                fit = fit_at(Xv, list(X.columns), g, y, piv, k, h, spec, t0, min_train, min_hist)
                if fit is None:
                    continue
                model, cols, n_train = fit
                fitted_at = k
            row = Xv[k, cols][None, :]
            if not np.isfinite(off[k]):
                continue
            change = float(model.predict(row)[0]) + off[k]
            if hasattr(model, "predict_quantiles"):
                q = model.predict_quantiles(row, (0.1, 0.5, 0.9))[0]
                extra.update({"q10": piv[k] + off[k] + q[0], "q50": piv[k] + off[k] + q[1], "q90": piv[k] + off[k] + q[2]})
            if explain and hasattr(model, "contributions"):
                labels, parts = model.contributions(row)
                extra.update({f"c_{lab}": float(v) for lab, v in zip(labels, parts[0])})
            if explain and hasattr(model, "gtvp"):
                names, b = model.gtvp(row)
                extra.update({f"b_{n}": float(v) for n, v in zip(names, b[0])})
        rows.append({
            "date": idx[k],
            "forecast": piv[k] + change,
            "rw": piv[k],
            "actual": tgt.iloc[k],
            "n_train": n_train if bench is None else 0,
            "n_features": len(cols) if bench is None else 0,
            "refit": bench is None and fitted_at == k,
            **extra,
        })
    out = pd.DataFrame(rows)
    return out.set_index("date") if not out.empty else out


# ------------------------------------------------------------------ zoo

# Horizons at which a model forecasts the deviation from the mechanical base-effect path (``mech``)
# rather than the change from today's rate.  Chosen by a rule fixed before the slow models' results:
# the base-effect version lowers the model's RMSE, averaged over the four economies, over 2000-2026
# and in each half (target months to 2012 and from 2013); see docs/inflation_regimes.md.
BASE_HORIZONS: dict[str, tuple[int, ...]] = {
    "ridge": (3, 6), "enet": (3, 6), "di": (3,), "3prf": (3, 6), "krr": (3, 6), "rf": (3, 6), "lgbm": (3, 6),
    "mrf": (3, 6), "bart": (3, 6), "hnn": (3,), "mlp": (3, 6),  # not the adaptive lasso or subset regression
}


# Horizons at which the ML models net announced energy price changes (the UK price cap, caps.py) out of their
# target.  The rule set before the backtest (lower RMSE of the UK weighted combination at 3 and 6 months, over
# target months 2019-2026 and in each half) passed at 3 months and failed at 6 (worse in 2023-26, from the
# cap and guarantee announcements of 2022-23 that were overturned), so 3 months only; see docs/inflation_caps.md.
CAP_HORIZONS: tuple[int, ...] = (3,)


def model_zoo(tier: int = 1) -> list[Spec]:
    """Tier 1: benchmarks and econometric ML (run first, full robustness).  Tier 2 lives in ``deep.py``."""
    specs = [
        Spec("rw", "rw", refit_every=1),
        Spec("ucsv", "ucsv", refit_every=1),
        Spec("ar", "ols", features=AR_FEATURES, refit_every=1),
        Spec("sarima", "sarima", refit_every=1),
        Spec("ridge", "ridge", refit_every=1),
        Spec("adalasso", "adalasso", refit_every=12),
        Spec("enet", "enet", refit_every=12),
        Spec("di", "di", refit_every=1),
        Spec("3prf", "3prf", refit_every=1),
        Spec("csr", "csr", refit_every=12),
        Spec("krr", "krr", refit_every=12),
        Spec("rf", "rf", refit_every=12),
        Spec("lgbm", "lgbm", refit_every=12),
        Spec("mrf", "mrf", refit_every=12),
        Spec("bart", "bart", refit_every=12),
        Spec("hnn", "hnn", refit_every=12),
        Spec("mlp", "mlp", refit_every=12),
    ]
    # The ML models forecast two years ahead relative to headline moved towards core; benchmarks stay as they are.
    specs = [s if s.name in BENCHMARK_MODELS else replace(s, anchor_horizons=ANCHOR_HORIZONS) for s in specs]
    specs = [replace(s, base_horizons=BASE_HORIZONS.get(s.name, ()),
                     cap_horizons=() if s.name in BENCHMARK_MODELS else CAP_HORIZONS) for s in specs]
    return [s for s in specs if s.tier <= tier]


# ------------------------------------------------------------- running

_FRAMES: dict = {}


def _run_job(job):
    key, spec, kw = job
    country, h = key[0], key[1]
    frame, groups = _FRAMES[country]
    import threadpoolctl

    with threadpoolctl.threadpool_limits(limits=1):
        try:
            return key, run_backtest(frame, groups, h, spec, **kw)
        except Exception as err:  # keep the other jobs running
            log.exception("job %s failed", key)
            return key, err


def run_jobs(frames: dict, jobs: list, n_jobs: int = 1, progress=None) -> dict:
    """Run ``(key, spec, kwargs)`` jobs; ``key`` = (country, horizon, label).  ``frames``: country -> (frame, groups)."""
    global _FRAMES
    _FRAMES = frames
    cost = {"hnn": 6, "mlp": 3, "bart": 5, "mrf": 3, "krr": 2, "rf": 2, "lgbm": 2, "adalasso": 1, "csr": 1}
    jobs = sorted(jobs, key=lambda j: -cost.get(j[1].model, 0))
    out = {}
    if n_jobs <= 1:
        for job in jobs:
            k, r = _run_job(job)
            out[k] = r
            if progress:
                progress(k, r)
        return out
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork")) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for f in as_completed(futs):
            k, r = f.result()
            out[k] = r
            if progress:
                progress(k, r)
    return out

"""Accumulated monthly forecasts: forecast each of the next 12 months, then add them up.

The forecasts elsewhere in the project are direct: one model per horizon forecasts the change in the y/y rate over
the next h months in one step.  Medeiros, Vasconcelos, Veiga and Zilberman (2021) instead forecast the monthly
inflation rate of each of the next 12 months with a separate model, and add the 12 forecasts up.  Their random
forest scores 0.74 of the no-change error at 12 months on US targets over 2001-2015; our median of 13 models
scores 0.80 (docs/inflation_literature.md).  This test asks whether their design closes the gap.

Design.  The y/y rate is a 12-month log change, so for an origin k (the latest print is month k-1) and horizon h

    pi[k+h] = pi[k] + sum_{j=1..h} m[k+j] - sum_{j=1..h} m[k+j-12]

where ``m`` is the monthly log change.  With m = sa + s (seasonally adjusted change plus seasonal factor) and the
seasonal factors repeating from a year earlier, the forecast is

    pi[k] + sum_{j=1..h} forecast of sa[k+j] - sum_{j=1..h} sa[k+j-12]

the latest rate, plus the forecast seasonally adjusted changes of the next h months, minus those of the same months
a year earlier (known, they leave the 12-month window).  ``sa`` is the one-sided seasonally adjusted change the
models already use as a predictor (``sa1``/12, past data only).  For each month ahead j = 1..12 the 13 models are
backtested with the target sa[k+j] (direct monthly forecasts, as in Medeiros et al.), with the same predictors as
the direct models except the ones built for a y/y horizon (base effects ``drop_h``/``mech_h`` and the y/y tax
calendar ``tax_h``).  Where tax changes are legislated (UK, Japan, euro area) the monthly models get instead the
announced change taking effect in month j (``tax_m``).  No target offsets.  Months whose CPI level was
interpolated (the US, October 2025) are not monthly targets.  The direct forecasts to compare with are the "base"
backtests of the pass-through test (``output/inflation/passthrough.pkl``): same data (built 2 December 2026), same
13 models, same origins (2000 on).

Rule fixed before the run (21 December 2026): the accumulated design goes forward if, at 12 months, the median of
the 13 models built this way has a lower RMSE relative to no change than the median of the 13 direct models,
averaged over the four economies, over target months 2000-2026 and in each half (to 2012, from 2013), on the
origins where both have a forecast.  Going forward means the full backtest (all horizons, histories from 1972) is
rerun with it and the weighted combination compared under the rule used for the earlier changes, before anything
goes live.  Reported as checks: each model built both ways; the US on Medeiros et al.'s window (origins
2001-2015); 6 months (the first six monthly forecasts added up); the latest US 12-month forecast both ways.

Outcome (21 December 2026): the rule fails (0.850 against 0.873 over 2000-2026 and 0.835 against 0.873 from 2013, but
0.918 against 0.908 to 2012, lost in the UK).  In the US the design beats the direct median in both halves, and the
headline combination over 2000-2026 (0.811 against 0.821 of the no-change error) and from 2013 (0.837 against 0.878),
though not to 2012 (0.783 against 0.758).  On the project owner's decision, not by the rule, the median of the 13
models built this way is the US headline at 12 months (``HEADLINE``); every other cell keeps its headline.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .passthrough import PLACES, WINDOWS

MONTHS = 12
HORIZONS = (6, 12)
CODES = ("US", "UK", "JP", "EA")
TAX = "tax_m"
YOY_COLUMNS = ("drop_h", "mech_h", "tax_h")
MEDEIROS = ("2001-01", "2015-12")  # their out-of-sample window (origins)
KEY = "ens:accumulated"  # the median of the 13 models' accumulated forecasts
PREFIX = "acc:"  # each model's accumulated forecast in the latest-forecast table
# Where the median of the accumulated forecasts is the headline (economy -> horizons): adopted on 21 December 2026
# by the project owner's decision although the rule failed (see the module docstring).
HEADLINE: dict[str, tuple[int, ...]] = {"US": (12,)}


def adopted(code: str, h: int | None) -> bool:
    """Whether the accumulated forecast is the headline of economy ``code`` at horizon ``h``."""
    return h is not None and int(h) in HEADLINE.get(code, ())


def monthly_change(frame: pd.DataFrame) -> pd.Series:
    """The one-sided seasonally adjusted monthly log change (%) of the month printed at each row."""
    return frame["sa1"] / 12.0


def interpolated_rows(frame: pd.DataFrame) -> list:
    """Rows whose latest print is an interpolated CPI month (its y/y rate is not a target, nor the rate a year on)."""
    if "tgt3" not in frame:
        return []
    out_of_target = frame["pi"].notna() & frame["tgt3"].shift(3).isna()
    out_of_target.iloc[:3] = False
    rows = set(frame.index[out_of_target])
    return sorted(r for r in rows if r - 12 not in rows)


def tax_month(index: pd.PeriodIndex, events, j: int, cpi_lag: int = 1) -> pd.Series:
    """The announced tax change (pp) taking effect in the j-th month after the latest print, known at each origin."""
    T = np.array([(p - cpi_lag).ordinal for p in index])
    k = np.array([p.ordinal for p in index])
    out = np.zeros(len(index))
    for e in events:
        E = pd.Period(e.effective, "M").ordinal
        A = pd.Period(e.announced, "M").ordinal
        out += e.change * ((E == T + j) & (A <= k))
    return pd.Series(out, index=index, name=TAX)


def month_frame(frame: pd.DataFrame, groups: dict[str, str], j: int, code: str | None = None) -> tuple[pd.DataFrame, dict]:
    """The frame for the j-th month ahead: target ``tgt{j}`` = pi + sa[k+j], so the engine's target is sa[k+j]."""
    drop = [c for c in frame.columns if c.startswith(YOY_COLUMNS)]
    f = frame.drop(columns=drop)
    g = {c: v for c, v in groups.items() if not c.startswith(YOY_COLUMNS)}
    m = monthly_change(frame).copy()
    for r in interpolated_rows(frame):  # the interpolated month's change, and the next month's
        m[m.index.isin([r, r + 1])] = np.nan
    f[f"tgt{j}"] = frame["pi"] + m.shift(-j)
    if code is not None:
        from . import config as cfg

        c = cfg.COUNTRIES[code]
        if c.tax_events:
            f[TAX] = tax_month(f.index, c.tax_events, j, c.cpi[0].lag)
            g[TAX] = "calendar"
    return f, g


def specs():
    """The 13 models with no target offsets (the y/y offsets have no monthly counterpart)."""
    from .backtest import model_zoo
    from .scenario import MODELS

    return [replace(s, base_horizons=(), anchor_horizons=(), cap_horizons=(), offset=None)
            for s in model_zoo(1) if s.name in MODELS]


def run(store: dict, codes=CODES, months: int = MONTHS, start: str = "2000-01", end: str | None = None,
        n_jobs: int = 4, log=print, done: dict | None = None, save=None) -> dict:
    """``{(economy, j, model): backtest}`` of the monthly target j months ahead.  ``done``: results to keep."""
    from .backtest import run_jobs

    end = end or str(store["last_month"])
    out = dict(done or {})
    frames, jobs = {}, []
    for c in codes:
        frame, groups = store["frames"][c]
        for j in range(1, months + 1):
            frames[f"{c}|m{j}"] = month_frame(frame, groups, j, c)
            jobs += [((f"{c}|m{j}", j, s.name), s, {"start": start, "end": end}) for s in specs()
                     if (c, j, s.name) not in out]
    t0, n = time.time(), [0]

    def progress(key, r):
        n[0] += 1
        c = key[0].split("|")[0]
        if isinstance(r, pd.DataFrame):
            out[(c, key[1], key[2])] = r
        log(f"[{time.time() - t0:6.0f}s] {n[0]}/{len(jobs)} {key}: {'FAILED' if isinstance(r, Exception) else len(r)}")
        if save is not None and n[0] % 24 == 0:
            save(out)

    run_jobs(frames, jobs, n_jobs, progress=progress)
    return out


def accumulate(res: dict, frame: pd.DataFrame, c: str, h: int, model: str) -> pd.DataFrame:
    """The y/y forecast h months on from the first h monthly forecasts of ``model``, per origin."""
    parts = [res.get((c, j, model)) for j in range(1, h + 1)]
    if any(p is None or p.empty for p in parts):
        return pd.DataFrame(columns=["forecast", "actual", "rw"])
    steps = pd.concat([p["forecast"] - p["rw"] for p in parts], axis=1, join="inner").sum(axis=1)
    sa = monthly_change(frame)
    leaving = sa.rolling(h).sum().shift(12 - h)  # sa[k+j-12], j = 1..h
    pi = frame["pi"].reindex(steps.index)
    return pd.DataFrame({"forecast": pi + steps - leaving.reindex(steps.index), "actual": frame[f"tgt{h}"].reindex(steps.index),
                         "rw": pi})


def direct(base: dict, c: str, h: int) -> dict[str, pd.DataFrame]:
    """The direct backtests of the pass-through test ("base"), per model."""
    return {m: r for (cc, hh, v, m), r in base.items() if (cc, hh, v) == (c, h, "base")}


def collect(res: dict, base: dict, store: dict, codes=CODES, horizons=HORIZONS) -> dict:
    """``{(economy, h, design): {model: forecasts}}`` for designs "direct" and "accumulated"."""
    from .scenario import MODELS

    out = {}
    for c in codes:
        frame = store["frames"][c][0]
        for h in horizons:
            out[(c, h, "direct")] = direct(base, c, h)
            out[(c, h, "accumulated")] = {m: accumulate(res, frame, c, h, m) for m in MODELS}
    return out


def _median(fc: dict) -> pd.Series:
    F = pd.DataFrame({m: r["forecast"] for m, r in fc.items() if not r.empty})
    return F.median(axis=1).where(F.notna().all(axis=1))


def compare(fc: dict, store: dict, start: str = "2000-01") -> pd.DataFrame:
    """RMSE relative to no change, per economy, horizon, window, design and model ("median": the median of 13)."""
    rows = []
    for c, h in sorted({(c, h) for (c, h, _) in fc}):
        frame = store["frames"][c][0]
        D, A = fc[(c, h, "direct")], fc[(c, h, "accumulated")]
        series = {("direct", "median"): _median(D), ("accumulated", "median"): _median(A)}
        series.update({("direct", m): r["forecast"] for m, r in D.items()})
        series.update({("accumulated", m): r["forecast"] for m, r in A.items() if not r.empty})
        idx = series[("direct", "median")].index.union(series[("accumulated", "median")].index)
        idx = idx[idx >= pd.Period(start, "M")]
        y = frame[f"tgt{h}"].reindex(idx)
        rw = frame["pi"].reindex(idx)
        ok = y.notna() & rw.notna()
        for k in (("direct", "median"), ("accumulated", "median")):
            ok &= series[k].reindex(idx).notna()
        t = idx + (h - 1)
        wins = [*WINDOWS, ("Medeiros 2001-2015", None, None)]
        for win, lo, hi in wins:
            m = ok.to_numpy().copy()
            if win.startswith("Medeiros"):
                m &= (idx >= pd.Period(MEDEIROS[0], "M")) & (idx <= pd.Period(MEDEIROS[1], "M"))
            if lo:
                m &= t >= pd.Period(lo, "M")
            if hi:
                m &= t <= pd.Period(hi, "M")
            e_rw = np.sqrt(np.mean((rw[m] - y[m]) ** 2))
            for (design, model), f in series.items():
                f = f.reindex(idx)[m]
                if f.isna().any():
                    continue
                rows.append({"economy": c, "horizon": h, "window": win, "design": design, "model": model,
                             "rel_rmse": float(np.sqrt(np.mean((f - y[m]) ** 2)) / e_rw), "n": int(m.sum())})
    return pd.DataFrame(rows)


def decide(table: pd.DataFrame, h: int = 12) -> dict:
    """The rule: at 12 months the accumulated median beats the direct one, averaged over the four economies, in every window."""
    t = table[(table["horizon"] == h) & (table["model"] == "median") & table["window"].isin([w for w, _, _ in WINDOWS])]
    avg = t.groupby(["window", "design"])["rel_rmse"].mean().unstack()
    ok = all(avg.loc[w, "accumulated"] < avg.loc[w, "direct"] for w, _, _ in WINDOWS)
    return {"passes": bool(ok), "avg": avg}


def latest(fc: dict, c: str = "US", h: int = 12) -> dict:
    """The median of each design at its last origin."""
    out = {}
    for d in ("direct", "accumulated"):
        s = _median(fc[(c, h, d)]).dropna()
        if not s.empty:
            out[d] = (str(s.index[-1]), float(s.iloc[-1]))
    return out


DESIGNS = {"direct": "Direct (one step)", "accumulated": "Accumulated (12 monthly forecasts)"}


def render(table: pd.DataFrame, verdict: dict, fc: dict) -> str:
    avg = verdict["avg"]
    w = "2000-2026"
    L = ["<!-- Generated by `python -m bondpredictor.inflation accumulated`. -->", "",
         "# Accumulated monthly forecasts against direct forecasts", "",
         ("Medeiros et al. (2021) forecast each of the next 12 months' inflation with a separate model and add the 12 "
          "forecasts up.  Here the same 13 models are built that way and compared with the direct forecasts the "
          "project uses (one model forecasts the change in the y/y rate over the horizon in one step), on the same data "
          "and origins from 2000, in the four economies (`accumulated.py`, where the design and the rule are set out)."), "",
         "* **Decision** (rule fixed before the run): "
         + ("the accumulated design goes forward to a full rerun." if verdict["passes"] else "the rule fails, so the design is not adopted across the board.")
         + f"  At 12 months the median of the 13 models scores {avg.loc[w, 'accumulated']:.3f} of the no-change error "
         f"built from monthly forecasts against {avg.loc[w, 'direct']:.3f} direct (to 2012: "
         f"{avg.loc['to 2012', 'accumulated']:.3f} against {avg.loc['to 2012', 'direct']:.3f}; from 2013: "
         f"{avg.loc['from 2013', 'accumulated']:.3f} against {avg.loc['from 2013', 'direct']:.3f}), averaged over the four economies."]
    if HEADLINE:
        cells = "; ".join(f"{PLACES[c]} at {', '.join(str(h) for h in hs)} months" for c, hs in HEADLINE.items())
        L.append(f"* **Adopted anyway where it was better: {cells}.**  On the project owner's decision (21 December 2026), "
                 "not by the rule, the median of the 13 models built this way is the headline there; every other "
                 "economy and horizon keeps its headline.")
    us = table[(table["economy"] == "US") & (table["horizon"] == 12) & (table["window"] == "Medeiros 2001-2015")]
    if not us.empty:
        v = us.set_index(["design", "model"])["rel_rmse"]
        L.append(f"* **US on Medeiros et al.'s window** (origins 2001-2015, 12 months; their random forest 0.74): median "
                 f"{v.get(('accumulated', 'median'), np.nan):.3f} accumulated against {v.get(('direct', 'median'), np.nan):.3f} "
                 f"direct; random forest {v.get(('accumulated', 'rf'), np.nan):.3f} against {v.get(('direct', 'rf'), np.nan):.3f}.")
    six = decide(table, 6)["avg"] if (table["horizon"] == 6).any() else None
    if six is not None:
        L.append(f"* **Check, 6 months** (the first six monthly forecasts added up): {six.loc[w, 'accumulated']:.3f} against "
                 f"{six.loc[w, 'direct']:.3f} direct (to 2012: {six.loc['to 2012', 'accumulated']:.3f} against "
                 f"{six.loc['to 2012', 'direct']:.3f}; from 2013: {six.loc['from 2013', 'accumulated']:.3f} against "
                 f"{six.loc['from 2013', 'direct']:.3f}).")
    now = latest(fc)
    if len(now) == 2:
        L.append(f"* **US, 12 months, latest origin ({now['direct'][0]})**: median {now['accumulated'][1]:.2f}% accumulated, "
                 f"{now['direct'][1]:.2f}% direct.")
    order = {x: i for i, x in enumerate([*[w for w, _, _ in WINDOWS], "Medeiros 2001-2015"])}
    L += ["", "## Median of the 13 models, by economy (RMSE relative to no change)", "",
          "| Economy | Horizon | Window | Direct | Accumulated | Origins |", "|---|---|---|---|---|---|"]
    med = table[table["model"] == "median"]
    piv = med.pivot_table(index=["economy", "horizon", "window"], columns="design", values="rel_rmse")
    n = med.groupby(["economy", "horizon", "window"])["n"].first()
    for (c, h, win), r in sorted(piv.iterrows(), key=lambda x: (CODES.index(x[0][0]), x[0][1], order[x[0][2]])):
        L.append(f"| {PLACES[c]} | {h} | {win} | {r.get('direct', np.nan):.3f} | {r.get('accumulated', np.nan):.3f} | {n[(c, h, win)]} |")
    L += ["", "## Each model, 12 months, averaged over the four economies (2000-2026)", "",
          "| Model | Direct | Accumulated |", "|---|---|---|"]
    t = table[(table["horizon"] == 12) & (table["window"] == w)]
    pm = t.groupby(["model", "design"])["rel_rmse"].mean().unstack()
    for m in ["median", *sorted(x for x in pm.index if x != "median")]:
        L.append(f"| {m} | {pm.loc[m].get('direct', np.nan):.3f} | {pm.loc[m].get('accumulated', np.nan):.3f} |")
    L += ["", ("Common origins: those where both medians have a forecast and the outcome is known.  Halves by the month "
               "forecast.  The Medeiros window selects origins 2001-2015, as in their paper.")]
    return "\n".join(L) + "\n"


def backtest_series(res: dict, store: dict, cells: dict | None = None) -> dict:
    """``{(economy, h, KEY): frame}`` with ``forecast``, ``rw`` and ``actual`` per origin, for the adopted cells.

    The forecast is the median of the 13 models' accumulated forecasts, at the origins where all 13 have one.
    """
    from .scenario import MODELS

    out = {}
    for c, hs in (HEADLINE if cells is None else cells).items():
        frame = store["frames"][c][0]
        for h in hs:
            med = _median({m: accumulate(res, frame, c, h, m) for m in MODELS}).dropna()
            if med.empty:
                continue
            out[(c, h, KEY)] = pd.DataFrame({"forecast": med, "rw": frame["pi"].reindex(med.index),
                                             "actual": frame[f"tgt{h}"].reindex(med.index)})
    return out


def latest_accumulated(store: dict, cells: dict | None = None, n_jobs: int = 4) -> pd.DataFrame:
    """The accumulated forecasts at each economy's latest print, every model refitted on all realised data.

    Rows like those of ``forecast.latest_forecasts``: ``acc:<model>`` for each model and ``ens:accumulated`` for
    their median (only when all 13 have a forecast).
    """
    from .backtest import run_jobs
    from .forecast import latest_origin
    from .scenario import MODELS

    cells = HEADLINE if cells is None else cells
    frames, jobs = {}, []
    for c, hs in cells.items():
        frame, groups = store["frames"][c]
        k = str(latest_origin(frame))
        for j in range(1, max(hs) + 1):
            frames[f"{c}|m{j}"] = month_frame(frame, groups, j, c)
            jobs += [((f"{c}|m{j}", j, s.name), s, {"start": k, "end": k}) for s in specs()]
    raw = run_jobs(frames, jobs, n_jobs)
    res = {(key.split("|")[0], j, m): r for (key, j, m), r in raw.items() if isinstance(r, pd.DataFrame) and not r.empty}
    rows = []
    for c, hs in cells.items():
        frame = store["frames"][c][0]
        k = latest_origin(frame)
        for h in hs:
            base = {"country": c, "horizon": h, "latest_print": str(k - 1), "target_month": str(k - 1 + h),
                    "latest_yoy": float(frame["pi"].loc[k])}
            vals = {}
            for m in MODELS:
                a = accumulate(res, frame, c, h, m)
                if k in a.index and pd.notna(a.loc[k, "forecast"]):
                    vals[m] = float(a.loc[k, "forecast"])
                    rows.append({**base, "model": PREFIX + m, "forecast": vals[m]})
            if len(vals) == len(MODELS):
                rows.append({**base, "model": KEY, "forecast": float(np.median(list(vals.values())))})
    return pd.DataFrame(rows)

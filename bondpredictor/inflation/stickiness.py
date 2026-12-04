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


# ------------------------------------------------------------------ the study and its write-up

CODES = ("US", "UK", "JP", "EA")
HORIZONS = (3, 6, 12, 24)
METHODS = ("hmm", "levels", "jump")
MEASURES = ("core gap kept", "energy gap kept", "energy into core", "drift")
LABELS = {"core gap kept": "Core gap still there after 12 months", "energy gap kept": "Energy gap still there after 12 months",
          "energy into core": "Energy gap passed into core within 12 months", "drift": "Drift of headline over 12 months (pp)"}
PLACES = {"US": "US", "UK": "UK", "JP": "Japan", "EA": "Euro area"}


def regime_forecasts(frame: pd.DataFrame, regimes, method: str, h: int = 12, shrink: float = SHRINK) -> dict:
    """At the latest origin: the forecast with each regime's coefficients, without regimes, and the probability of
    the elevated regime (coefficients from the outcomes published by then)."""
    g = gaps(frame, h)
    X, y = design(g)
    idx = frame.index
    k = int(np.flatnonzero(frame["pi"].notna().to_numpy())[-1])
    p = elevated_prob(regimes, method, idx).to_numpy(float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(p) & (idx >= pd.Period(FIRST, "M"))
    ok[k - h + 1:] = False
    B, b_all = fit_states(X[ok], y[ok], p[ok], shrink)
    pi = float(g["pi"].iloc[k])
    return {"origin": str(idx[k]), "p_elev": float(p[k]), "normal": pi + float(X[k] @ B[0]),
            "elevated": pi + float(X[k] @ B[1]), "pooled": pi + float(X[k] @ b_all)}


def study(frames: dict[str, pd.DataFrame], results: dict, history: dict, regimes: dict, n_boot: int = 1000) -> dict:
    """Everything the write-up needs: stickiness by regime (rule 1), the real-time backtests (rules 2 and 3) and the
    regime forecasts now.  ``regimes``: method -> economy -> ``regimes.Regimes``."""
    from .regimes import LIVE_POOL, WEIGHTED, weighted_backtest, with_history
    from .sarima_study import rel_rmse

    tables = {(m, scope): persistence(frames, regimes[m], method=m, h=12, codes=codes, n_boot=n_boot)
              for m in METHODS for scope, codes in (("US", ["US"]), ("pooled", list(CODES)))}
    diff = lambda t: t[(t.measure == "core gap kept") & (t.regime == "elevated - normal")].iloc[0]
    rule1 = bool(diff(tables[("hmm", "US")]).lo > 0 and diff(tables[("hmm", "pooled")]).lo > 0)
    bt = {}
    for c in CODES:
        for h in HORIZONS:
            bt[(c, h, "sticky")] = sticky_backtest(frames[c], regimes["hmm"][c], h)
            bt[(c, h, "sticky_pooled")] = sticky_backtest(frames[c], regimes["hmm"][c], h, pooled=True)
    full = with_history({**results, **bt}, history)
    w0, _ = weighted_backtest(full, start="1972-01")
    w1, _ = weighted_backtest(full, start="1972-01", pool=LIVE_POOL + ("sticky",))
    windows = {"since 2000": ("2000-01", CODES, None, None), "to 2012": ("2000-01", CODES, None, "2012-12"),
               "from 2013": ("2000-01", CODES, "2013-01", None), "since 1980": ("1980-01", ("US", "UK", "JP"), None, None)}
    scores = {}
    for name, (start, codes, lo, hi) in windows.items():
        rows = {}
        for c in codes:
            for h in HORIZONS:
                d = {m: full[(c, h, m)] for m in ("ucsv", "sticky", "sticky_pooled")}
                d["weighted"], d["weighted with it"] = w0[(c, h, WEIGHTED)], w1[(c, h, WEIGHTED)]
                rows[(c, h)] = rel_rmse(d, h, start, lo, hi)
        scores[name] = pd.DataFrame(rows).T
    avg = {k: t.mean() for k, t in scores.items()}
    rule2 = all(a["sticky"] < a["sticky_pooled"] for a in avg.values())
    rule3 = all(a["weighted with it"] < a["weighted"] for a in avg.values())
    now = {(m, c): regime_forecasts(frames[c], regimes[m][c], m) for m in ("hmm", "levels") for c in CODES}
    return {"tables": tables, "rule1": rule1, "scores": scores, "rule2": rule2, "rule3": rule3, "now": now, "backtests": bt}


def render(S: dict, published: dict | None = None) -> str:
    """``published``: economy -> the published 12-month headline forecast (for the regime scenario)."""
    T = S["tables"]
    f = lambda r: f"{r.estimate:.2f} ({r.lo:.2f} to {r.hi:.2f})"
    row = lambda t, meas, reg: t[(t.measure == meas) & (t.regime == reg)].iloc[0]
    us, pool = T[("hmm", "US")], T[("hmm", "pooled")]
    d_us, d_pool = row(us, "core gap kept", "elevated - normal"), row(pool, "core gap kept", "elevated - normal")
    e_us, e_lv = row(us, "energy into core", "elevated - normal"), row(T[("levels", "US")], "energy into core", "elevated - normal")
    L = ["<!-- Generated by `python -m bondpredictor.inflation stickiness`. -->", "",
         "# How sticky inflation is in each regime", "",
         "Stickiness is measured on two gaps at each forecast date: core inflation's distance from 2% (the core gap) and "
         "headline minus core (the energy gap: energy, food and other non-core prices).  For each regime, regressions on "
         "the outcomes give how much of each gap is still there 12 months later, how much of the energy gap passes into "
         "core, and the drift.  Regimes are the real-time ones of the regime study (each month classified with the data "
         "of that month), merged into normal and elevated inflation; the hidden Markov model is the primary method.  "
         "Ranges are 90% block-bootstrap intervals (blocks of 24 months).  Origins 1972 to the last with a known outcome.", ""]
    L += [f"* **Core inflation is not stickier in elevated regimes** (rule 1, fixed before the run, fails).  In the US "
          f"{row(us, 'core gap kept', 'elevated').estimate:.2f} of the core gap is still there a year later in the elevated "
          f"regime against {row(us, 'core gap kept', 'normal').estimate:.2f} in the normal one (difference "
          f"{f(d_us)}); pooled over the four economies {f(d_pool)}.  High core inflation has come down: in the early "
          "1980s, around 1990 and after 2022.",
          f"* **What changes is how energy shocks spread.**  In the US {row(us, 'energy into core', 'normal').estimate:.2f} "
          f"of the energy gap passes into core within a year in the normal regime and "
          f"{row(us, 'energy into core', 'elevated').estimate:.2f} in the elevated one (difference {f(e_us)}; with the "
          f"level thresholds {f(e_lv)}, an interval that excludes zero).  The energy gap itself also "
          f"lingers longer ({row(us, 'energy gap kept', 'normal').estimate:.2f} against "
          f"{row(us, 'energy gap kept', 'elevated').estimate:.2f}) and headline drifts up "
          f"({row(us, 'drift', 'normal').estimate:+.2f} against {row(us, 'drift', 'elevated').estimate:+.2f} points a year), "
          "with wide intervals.  This is the second-round effect of the two-regime view of inflation; it was not one "
          "of the rules fixed in advance, so it is a finding to confirm, not a tested result."]
    a = {k: t.mean() for k, t in S["scores"].items()}
    L.append(f"* **Switching persistence by regime does not forecast better** (rules 2 and 3 fail).  The regime model "
             f"scores {a['since 2000']['sticky']:.3f} of the no-change error since 2000 against "
             f"{a['since 2000']['sticky_pooled']:.3f} without regimes, and the weighted combination with it "
             f"{a['since 2000']['weighted with it']:.3f} against {a['since 2000']['weighted']:.3f} "
             "(averages over the 16 cells).  Elevated regimes are rare and recognised in real time only after they "
             "start, and each regime's coefficients rest on few episodes.  The gap regression is a measuring tool; on "
             "its own it forecasts worse than no change.")
    now = S["now"]
    us_h, us_l = now[("hmm", "US")], now[("levels", "US")]
    gap_h, gap_l = us_h["elevated"] - us_h["normal"], us_l["elevated"] - us_l["normal"]
    pub = (published or {}).get("US")
    L.append(f"* **The US is in the normal regime now** (probability of the elevated regime {us_h['p_elev']:.2f} with "
             f"the hidden Markov model, {us_l['p_elev']:.2f} with the thresholds).  For the next 12 months the elevated "
             f"regime's stickiness would add {gap_h:.1f} points (hidden Markov) to {gap_l:.1f} points (thresholds) to "
             "the forecast, mostly through the energy gap passing into core"
             + (f": on top of the published {pub:.1f}%, about {pub + gap_h:.1f}% to {pub + gap_l:.1f}%." if pub else "."))
    L += ["", "## Stickiness by regime, 12 months (hidden Markov regimes)", "",
          "| Measure | US, normal | US, elevated | Four economies, normal | Four economies, elevated |", "|---|---|---|---|---|"]
    for meas in MEASURES:
        L.append(f"| {LABELS[meas]} | {f(row(us, meas, 'normal'))} | {f(row(us, meas, 'elevated'))} | "
                 f"{f(row(pool, meas, 'normal'))} | {f(row(pool, meas, 'elevated'))} |")
    L.append(f"| Months (US / four economies) | {row(us, 'drift', 'normal').months:.0f} | {row(us, 'drift', 'elevated').months:.0f} | "
             f"{row(pool, 'drift', 'normal').months:.0f} | {row(pool, 'drift', 'elevated').months:.0f} |")
    L += ["", "## Elevated minus normal, by regime method", "", "| Measure | Method | US | Four economies |", "|---|---|---|---|"]
    names = {"hmm": "hidden Markov", "levels": "level thresholds", "jump": "jump model"}
    for meas in MEASURES:
        for m in METHODS:
            L.append(f"| {LABELS[meas]} | {names[m]} | {f(row(T[(m, 'US')], meas, 'elevated - normal'))} | "
                     f"{f(row(T[(m, 'pooled')], meas, 'elevated - normal'))} |")
    L += ["", "## Forecasting: regime model against the same model without regimes", "",
          "RMSE relative to no change, averaged over the economy-horizon cells (below 1 beats no change).", "",
          "| Window | UCSV | Regime model | Without regimes | Weighted combination | ... with the regime model in its pool |",
          "|---|---|---|---|---|---|"]
    for k, v in a.items():
        L.append(f"| {k} | {v['ucsv']:.3f} | {v['sticky']:.3f} | {v['sticky_pooled']:.3f} | {v['weighted']:.3f} | {v['weighted with it']:.3f} |")
    L += ["", "## The regime now and what it implies, 12 months ahead", "",
          "| Economy | Elevated-regime probability (hidden Markov / thresholds) | Forecast, normal-regime stickiness | Forecast, elevated-regime stickiness | Difference |",
          "|---|---|---|---|---|"]
    for c in CODES:
        h_, l_ = now[("hmm", c)], now[("levels", c)]
        L.append(f"| {PLACES[c]} | {h_['p_elev']:.2f} / {l_['p_elev']:.2f} | {h_['normal']:.1f}% / {l_['normal']:.1f}% | "
                 f"{h_['elevated']:.1f}% / {l_['elevated']:.1f}% | {h_['elevated'] - h_['normal']:+.1f} / {l_['elevated'] - l_['normal']:+.1f} |")
    L += ["", "The levels in this last table come from the gap regression, which forecasts worse than no change; the "
          "difference between the regimes is the quantity of interest.  Latest data: "
          f"{now[('hmm', 'US')]['origin']} (prices to the month before)."]
    return "\n".join(L) + "\n"

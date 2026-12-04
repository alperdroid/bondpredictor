"""Energy pass-through as a predictor: does telling the models how hot core is make them read energy shocks better?

The stickiness study (``stickiness.py``) found that energy shocks pass into core far more when inflation is already
elevated (US: 0.27 of the energy gap within a year in the normal regime, 0.88 in the elevated one).  The tree models
can find such an interaction on their own; the linear ones cannot.  This test gives all 13 models one extra
predictor, known at each origin:

    energy_x_core = (headline - core) x (core's 6-month annualised seasonally adjusted pace - 2)

the energy gap scaled by how far core's recent pace is above 2%.  A check gives them instead the energy gap times the
real-time probability of the elevated regime (``energy_x_regime``, hidden Markov model).

Both versions of the 13 models (with and without the predictor) are backtested on the same data, origins from 2000,
at 6 and 12 months, where pass-through acts, in all four economies.

Rule fixed before the run (4 December 2026): the predictor goes forward if the median of the 13 models with it has
a lower RMSE relative to no change than the median without it, averaged over the eight cells (four economies, 6 and
12 months), over target months 2000-2026 and in each half (to 2012, from 2013).  Going forward means the full
backtest (all horizons, histories from 1972) is rerun with it and the weighted combination compared under the rule
used for the earlier changes, before anything goes live.  The regime version is reported as a check, at 12 months.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .stickiness import TARGET, elevated_prob

CORE = "energy_x_core"
REGIME = "energy_x_regime"
HORIZONS = (6, 12)
CODES = ("US", "UK", "JP", "EA")


def add_feature(frame: pd.DataFrame, groups: dict[str, str], kind: str = "core", regimes=None) -> tuple[pd.DataFrame, dict]:
    """The frame with the pass-through predictor (``kind`` "core" or "regime"), and the groups with it ("own")."""
    f, g = frame.copy(), dict(groups)
    gap = f["pi"] - f["core"]
    if kind == "core":
        f[CORE] = gap * (f["core_sa6"] - TARGET)
        g[CORE] = "own"
    elif kind == "regime":
        f[REGIME] = gap * elevated_prob(regimes, "hmm", f.index).fillna(0.0)
        g[REGIME] = "own"
    else:
        raise ValueError(kind)
    return f, g


def run(store: dict, regimes: dict | None = None, codes=CODES, horizons=HORIZONS, start: str = "2000-01",
        end: str | None = None, n_jobs: int = 4, log=print) -> dict:
    """``{(economy, h, version, model): backtest}`` for versions "base", "core" and (at 12 months) "regime"."""
    from .backtest import model_zoo, run_jobs
    from .scenario import MODELS

    end = end or str(store["last_month"])
    frames, jobs = {}, []
    specs = [s for s in model_zoo(1) if s.name in MODELS]
    for c in codes:
        frame, groups = store["frames"][c]
        versions = {"base": (frame, groups), "core": add_feature(frame, groups, "core")}
        if regimes is not None:
            versions["regime"] = add_feature(frame, groups, "regime", regimes[c])
        for v, fg in versions.items():
            frames[f"{c}|{v}"] = fg
            for h in horizons:
                if v == "regime" and h != 12:
                    continue
                jobs += [((f"{c}|{v}", h, s.name), s, {"start": start, "end": end}) for s in specs]
    t0 = time.time()
    raw = run_jobs(frames, jobs, n_jobs, progress=lambda k, r: log(f"[{time.time() - t0:6.0f}s] {k}: "
                                                                      f"{'FAILED' if isinstance(r, Exception) else len(r)}"))
    out = {}
    for (key, h, m), r in raw.items():
        c, v = key.split("|")
        if isinstance(r, pd.DataFrame):
            out[(c, h, v, m)] = r
    return out


WINDOWS = (("2000-2026", None, None), ("to 2012", None, "2012-12"), ("from 2013", "2013-01", None))


def medians(res: dict, c: str, h: int, v: str) -> pd.DataFrame:
    F = pd.DataFrame({m: r["forecast"] for (cc, hh, vv, m), r in res.items() if (cc, hh, vv) == (c, h, v)})
    ref = next(r for (cc, hh, vv, _), r in res.items() if (cc, hh, vv) == (c, h, "base"))
    return pd.DataFrame({"forecast": F.median(axis=1).where(F.notna().all(axis=1)), "actual": ref["actual"], "rw": ref["rw"]})


def compare(res: dict, start: str = "2000-01") -> pd.DataFrame:
    """RMSE relative to no change of the median, per economy, horizon, version and window (common origins)."""
    rows = []
    for c, h in sorted({(c, h) for (c, h, v, m) in res}):
        versions = sorted({v for (cc, hh, v, m) in res if (cc, hh) == (c, h)})
        M = {v: medians(res, c, h, v) for v in versions}
        ok = np.ones(len(M["base"]), bool)
        idx = M["base"].index
        for v in versions:
            ok &= M[v]["forecast"].reindex(idx).notna().to_numpy()
        ok &= M["base"]["actual"].notna().to_numpy() & (idx >= pd.Period(start, "M"))
        t = idx + (h - 1)
        for win, lo, hi in WINDOWS:
            m = ok.copy()
            if lo:
                m &= t >= pd.Period(lo, "M")
            if hi:
                m &= t <= pd.Period(hi, "M")
            y, rw = M["base"]["actual"][m], M["base"]["rw"][m]
            e_rw = np.sqrt(np.mean((rw - y) ** 2))
            for v in versions:
                f = M[v]["forecast"].reindex(idx)[m]
                rows.append({"economy": c, "horizon": h, "window": win, "version": v,
                             "rel_rmse": float(np.sqrt(np.mean((f - y) ** 2)) / e_rw), "n": int(m.sum())})
    return pd.DataFrame(rows)


def decide(table: pd.DataFrame) -> dict:
    """The rule: the median with the predictor beats the one without, averaged over the eight cells, in every window."""
    t = table[table["version"].isin(["base", "core"])]
    avg = t.groupby(["window", "version"])["rel_rmse"].mean().unstack()
    ok = all(avg.loc[w, "core"] < avg.loc[w, "base"] for w, _, _ in WINDOWS)
    return {"passes": bool(ok), "avg": avg}


PLACES = {"US": "US", "UK": "UK", "JP": "Japan", "EA": "Euro area"}
NAMES = {"base": "Without the predictor", "core": "With energy x core pace", "regime": "With energy x regime (check)"}


def latest(res: dict, c: str, h: int) -> dict:
    """The median of each version at the last origin (the live forecast, if the backtest runs to the latest data)."""
    out = {}
    for v in ("base", "core", "regime"):
        if any(k[:3] == (c, h, v) for k in res):
            M = medians(res, c, h, v)
            out[v] = (str(M.index[-1]), float(M["forecast"].iloc[-1]))
    return out


def render(table: pd.DataFrame, verdict: dict, res: dict) -> str:
    avg = verdict["avg"]
    reg = table[(table["horizon"] == 12) & table["version"].isin(["base", "regime"])]
    ravg = reg.groupby(["window", "version"])["rel_rmse"].mean().unstack() if not reg.empty else None
    L = ["<!-- Generated by `python -m bondpredictor.inflation passthrough`. -->", "",
         "# Energy pass-through as a predictor", "",
         "The stickiness study found that energy shocks pass into core far more when inflation is already elevated.  "
         "Here all 13 models get one more predictor, known at each origin: the energy gap (headline minus core) times "
         "how far core's 6-month annualised pace is above 2%.  Both versions are backtested on the same data, origins "
         "from 2000, at 6 and 12 months, in the four economies (`passthrough.py`).", ""]
    w = "2000-2026"
    L += ["* **Decision** (rule fixed before the run): "
          + ("the predictor goes forward to a full rerun." if verdict["passes"] else "the predictor is not used.")
          + f"  The median of the 13 models scores {avg.loc[w, 'core']:.3f} of the no-change error with it against "
          f"{avg.loc[w, 'base']:.3f} without (to 2012: {avg.loc['to 2012', 'core']:.3f} against {avg.loc['to 2012', 'base']:.3f}; "
          f"from 2013: {avg.loc['from 2013', 'core']:.3f} against {avg.loc['from 2013', 'base']:.3f}), averaged over the eight cells."]
    if ravg is not None and "regime" in ravg:
        L.append(f"* **Check, energy gap times the elevated-regime probability** (12 months): {ravg.loc[w, 'regime']:.3f} "
                 f"against {ravg.loc[w, 'base']:.3f} without (to 2012: {ravg.loc['to 2012', 'regime']:.3f} against "
                 f"{ravg.loc['to 2012', 'base']:.3f}; from 2013: {ravg.loc['from 2013', 'regime']:.3f} against "
                 f"{ravg.loc['from 2013', 'base']:.3f}).")
    now = latest(res, "US", 12)
    if "base" in now and "core" in now:
        L.append(f"* **US, 12 months, latest origin ({now['base'][0]})**: median {now['core'][1]:.2f}% with the predictor, "
                 f"{now['base'][1]:.2f}% without" + (f", {now['regime'][1]:.2f}% with the regime version." if "regime" in now else "."))
    L += ["", "## By economy and horizon (RMSE relative to no change, origins from 2000)", "",
          "| Economy | Horizon | Window | " + " | ".join(NAMES[v] for v in ("base", "core", "regime")) + " |",
          "|---|---|---|---|---|---|"]
    piv = table.pivot_table(index=["economy", "horizon", "window"], columns="version", values="rel_rmse")
    order = {w: i for i, (w, _, _) in enumerate(WINDOWS)}
    for (c, h, win), r in sorted(piv.iterrows(), key=lambda x: (x[0][0], x[0][1], order[x[0][2]])):
        cells = [f"{r[v]:.3f}" if v in r and pd.notna(r[v]) else "" for v in ("base", "core", "regime")]
        L.append(f"| {PLACES[c]} | {h} | {win} | " + " | ".join(cells) + " |")
    L += ["", "## Averages over the eight cells", "", "| Window | Without | With energy x core pace |", "|---|---|---|"]
    for win, _, _ in WINDOWS:
        L.append(f"| {win} | {avg.loc[win, 'base']:.3f} | {avg.loc[win, 'core']:.3f} |")
    L += ["", "Median of the 13 models on the origins where every model has a forecast; halves by the month forecast."]
    return "\n".join(L) + "\n"

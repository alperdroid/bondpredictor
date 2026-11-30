"""What if the prices already published had been different: the latest forecasts from an edited price history.

The page lets a person change the monthly change of core CPI, energy CPI or the oil price in any of the last 12
months, and shows how the latest forecasts would have come out (ex ante: what the same models would forecast today
from that history).

* An edit to month ``m`` is a level shift of that index from ``m`` on (100 x log points, like the monthly changes
  shown, which for the consumer price indices are seasonally adjusted the way the models see them).  Headline CPI moves with it by the index's weight in headline, estimated by regressing the monthly
  change of headline on those of energy, food and core over the last 60 months (``weights``).  A core edit also
  moves the core sub-indices (goods, services, shelter) by the same amount; an oil edit moves no consumer price.
* The economy's features are rebuilt from the edited history (``features.build_frame``), so every transform
  (12-month rates, recent pace, seasonal adjustment, base effects, the core anchor) follows the edit.
* Each tier-1 model is fitted on the actual data, exactly as for the latest forecast, and forecasts from the
  edited latest row; its response is the change in its forecast.  The models are not re-estimated, and nothing
  else moves: other economies' data, surveys, producer prices, the policy rate.
* Responses are computed per series, month and grid value; the page interpolates on the grid and adds them up
  across months and series.  The presets are also solved jointly to measure that shortcut.

These are reduced-form what-ifs, like the scenarios (``scenario.py``): the models learned correlations.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import design, fit_at, model_zoo, target_offset
from .features import build_frame, sa_onesided
from .scenario import MODELS

MONTHS = 12
CORE_PARTS = ("goods", "services", "shelter")


@dataclass(frozen=True)
class PriceSeries:
    key: str
    label: str
    grid: tuple[float, ...]  # shifts of one month's change, 100 x log points
    note: str


SERIES = (
    PriceSeries("core", "Core CPI", (-0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6),
                "Consumer prices excluding food and energy; headline moves by core's weight in it."),
    PriceSeries("energy", "Energy CPI", (-12.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0),
                "Household energy in the CPI (fuel, electricity, gas); headline moves by energy's weight in it."),
    PriceSeries("oil", "Oil price", (-40.0, -20.0, -10.0, 0.0, 10.0, 20.0, 40.0),
                "Brent crude in the local currency, monthly average; no consumer price moves with it."),
)
SERIES_BY_KEY = {s.key: s for s in SERIES}


def _index(cd, key: str) -> pd.Series:
    return {"core": cd.core, "energy": cd.components.get("energy"), "oil": cd.oil}[key]


def lag_of(code: str, key: str) -> int:
    from . import config as cfg

    c = cfg.COUNTRIES[code]
    return c.oil_local[0].lag if key == "oil" else c.cpi[0].lag


def weights(cd, months: int = 60) -> dict[str, float]:
    """Weights of energy, food and core in headline CPI: OLS of monthly log changes, no intercept."""
    d = lambda s: 100.0 * np.log(s).diff()
    Z = pd.concat([d(cd.cpi).rename("y"), d(cd.components["energy"]).rename("energy"),
                   d(cd.components["food"]).rename("food"), d(cd.core).rename("core")], axis=1).dropna().iloc[-months:]
    b = np.linalg.lstsq(Z[["energy", "food", "core"]].to_numpy(), Z["y"].to_numpy(), rcond=None)[0]
    return {"energy": float(b[0]), "food": float(b[1]), "core": float(b[2])}


def window(data, code: str) -> dict[str, list[pd.Period]]:
    """The editable reference months of each series: the last ``MONTHS`` with data."""
    cd = data.countries[code]
    out = {}
    for s in SERIES:
        x = _index(cd, s.key)
        if x is None:
            continue
        last = x.dropna().index.max() - lag_of(code, s.key)
        out[s.key] = list(pd.period_range(last - (MONTHS - 1), last, freq="M"))
    return out


def actual_changes(data, code: str) -> dict[str, list[float]]:
    """Monthly changes (100 x log) of each series in its editable months: seasonally adjusted for the consumer
    price indices (one-sided, as the models see them, ``features.sa_onesided``), as they are for oil."""
    cd = data.countries[code]
    out = {}
    for key, months in window(data, code).items():
        x = _index(cd, key)
        ch = 100.0 * np.log(x).diff()
        if key != "oil":
            ch = sa_onesided(ch)
        lag = lag_of(code, key)
        out[key] = [float(ch.get(m + lag, np.nan)) for m in months]
    return out


def oil_levels(data, code: str) -> list[float]:
    """The oil price (local currency, monthly average) in each editable month, for display."""
    cd = data.countries[code]
    if cd.oil is None:
        return []
    return [float(cd.oil.get(m + lag_of(code, "oil"), np.nan)) for m in window(data, code)["oil"]]


def edited(data, code: str, edits: dict, w: dict[str, float]):
    """A copy of ``data`` with ``edits`` = {(series, reference month): shift} applied to economy ``code``."""
    moves = []  # (target index, first known-at month, shift)
    for (key, month), v in edits.items():
        if not v:
            continue
        k = month + lag_of(code, key)
        moves.append((key, k, v))
        if key in ("core", "energy"):
            moves.append(("cpi", k, w[key] * v))
        if key == "core":
            moves += [(p, k, v) for p in CORE_PARTS]

    def moved(s: pd.Series | None, target: str) -> pd.Series | None:
        mine = [(k, v) for t, k, v in moves if t == target]
        if s is None or not mine:
            return s
        total = sum(np.where(s.index >= k, v, 0.0) for k, v in mine)
        return s * np.exp(total / 100.0)

    cd = copy.copy(data.countries[code])
    cd.cpi, cd.core, cd.oil = moved(cd.cpi, "cpi"), moved(cd.core, "core"), moved(cd.oil, "oil")
    cd.components = {name: moved(x, name) for name, x in cd.components.items()}
    out = copy.copy(data)
    out.countries = {**data.countries, code: cd}
    return out


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    blurb: str


def presets(data, code: str) -> list[tuple[Preset, dict]]:
    """Joint edits that the page offers as buttons: (preset, {(series, month): shift})."""
    win, act = window(data, code), actual_changes(data, code)
    out = []
    # Energy flat since the oil shock of March 2026, or over the last eight months.
    start = pd.Period("2026-03", "M")
    if not any(start in v for v in win.values()):
        start = win["energy"][-8]
    e = {(k, m): -a for k in ("energy", "oil") if k in win for m, a in zip(win[k], act[k]) if m >= start and np.isfinite(a)}
    out.append((Preset("energy_flat", f"Energy flat since {start.strftime('%b %Y')}",
                       f"Energy CPI (seasonally adjusted) and the oil price unchanged every month from "
                       f"{start.strftime('%B %Y')}."), e))
    if "oil" in win:
        m, a = win["oil"][-1], act["oil"][-1]
        out.append((Preset("oil_held", f"Oil unchanged in {m.strftime('%b %Y')}",
                           f"Oil at the previous month's price in {m.strftime('%B %Y')} (actual change {a:+.0f}%)."),
                    {("oil", m): -a}))
    if "core" in win:
        hot = 100.0 * np.log(1.036) / 12.0
        out.append((Preset("core_hot", "Core at 3.6% a year for 6 months",
                           f"Core prices up 0.30% every month (seasonally adjusted) from "
                           f"{win['core'][-6].strftime('%B %Y')}."),
                    {("core", m): hot - a for m, a in zip(win["core"][-6:], act["core"][-6:])}))
        tgt = 100.0 * np.log(1.02) / 12.0
        out.append((Preset("core_target", "Core at 2% a year for 12 months",
                           "Core prices up 0.17% every month (seasonally adjusted) for the past year."),
                    {("core", m): tgt - a for m, a in zip(win["core"], act["core"])}))
    return out


def scenario_list(data, code: str) -> tuple[list[dict], list[tuple], list[tuple]]:
    """All edits to evaluate: [base, one per (series, month, grid value) ..., one per preset].  Also the
    (series, month index, grid value) of each single edit and the presets."""
    win = window(data, code)
    single, labels = [], []
    for s in SERIES:
        if s.key not in win:
            continue
        for i, m in enumerate(win[s.key]):
            for v in s.grid:
                if v:
                    single.append({(s.key, m): v})
                    labels.append((s.key, i, v))
    pre = presets(data, code)
    return [{}] + single + [e for _, e in pre], labels, pre


def latest_rows(data, code: str, scenarios: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The actual frame, the last row of each edited frame (one row per scenario), and the feature groups."""
    w = weights(data.countries[code])
    frame, groups = build_frame(data, code)
    k = frame["pi"].last_valid_index()
    rows = []
    for e in scenarios:
        f, _ = build_frame(edited(data, code, e, w), code) if e else (frame, groups)
        rows.append(f.loc[[k]])
    alt = pd.concat(rows, ignore_index=True)
    return frame, alt, groups


def model_forecasts(frame: pd.DataFrame, alt: pd.DataFrame, groups: dict, h: int, spec, min_train: int = 120,
                    min_hist: int = 60) -> np.ndarray | None:
    """One model fitted on the actual data at the latest origin; its forecast from each row of ``alt``."""
    X, g, pi, tgt = design(frame, groups, h)
    names = list(X.columns)
    piv = pi.to_numpy(dtype=float)
    y = (tgt - pi).to_numpy() - target_offset(spec, X, frame, h)
    k = int(np.flatnonzero(np.isfinite(piv))[-1])
    t0 = max(frame.index.searchsorted(pd.Period(spec.train_start, "M")), 0)
    fit = fit_at(X.to_numpy(dtype=float), names, g, y, piv, k, h, spec, t0, min_train, min_hist)
    if fit is None:
        return None
    model, cols, _ = fit
    Xa, _, pia, _ = design(alt, groups, h)
    Xa = Xa[names]
    pred = np.asarray(model.predict(Xa.to_numpy(dtype=float)[:, cols]), dtype=float)
    return pia.to_numpy(dtype=float) + target_offset(spec, Xa, alt, h) + pred


_STATE: dict = {}


def _job(job):
    code, h, spec = job
    import threadpoolctl

    frame, alt, groups = _STATE[code]
    with threadpoolctl.threadpool_limits(limits=1):
        try:
            return (code, h, spec.name), model_forecasts(frame, alt, groups, h, spec)
        except Exception as err:  # noqa: BLE001  keep the other jobs running
            return (code, h, spec.name), err


def run(data, codes=("US", "UK", "JP", "EA"), horizons=(3, 6, 12, 24), n_jobs: int = 4, log=print) -> dict:
    """Everything the page needs, per economy: months, actual changes, weights, presets and the forecasts of every
    model under every scenario."""
    meta = {}
    for c in codes:
        scen, labels, pre = scenario_list(data, c)
        frame, alt, groups = latest_rows(data, c, scen)
        _STATE[c] = (frame, alt, groups)
        meta[c] = {"labels": labels, "presets": pre, "n": len(scen), "window": window(data, c),
                   "actual": actual_changes(data, c), "oil_level": oil_levels(data, c),
                   "weights": weights(data.countries[c]),
                   "origin": str(frame["pi"].last_valid_index()), "pi": float(alt["pi"].iloc[0]),
                   "pi_alt": alt["pi"].to_numpy(dtype=float)}
        log(f"{c}: {len(scen)} edited histories")
    specs = [s for s in model_zoo(1) if s.name in MODELS]
    jobs = [(c, h, s) for c in codes for h in horizons for s in specs]
    cost = {"hnn": 6, "mlp": 3, "bart": 5, "mrf": 3, "krr": 2, "rf": 2, "lgbm": 2}
    jobs.sort(key=lambda j: -cost.get(j[2].model, 0))
    fc = {}
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork")) as pool:
        for f in as_completed([pool.submit(_job, j) for j in jobs]):
            key, r = f.result()
            if isinstance(r, Exception):
                log(f"{key}: FAILED {r!r}"[:200])
                continue
            if r is not None:
                fc[key] = r
            log(f"{key}: done")
    return {"meta": meta, "forecasts": fc}


def interpolate(grid, curve, v: float) -> float:
    """Response at shift ``v`` from a curve on ``grid`` (which contains 0 with response 0), clamped at the ends."""
    return float(np.interp(v, grid, curve))


def summarise(result: dict) -> dict:
    """Per economy and horizon: each model's base forecast and response curves (series -> month -> grid), and per
    preset the median-of-models change solved jointly and by adding up the single edits."""
    out = {}
    for c, meta in result["meta"].items():
        labels, pre = meta["labels"], meta["presets"]
        idx = {lab: 1 + i for i, lab in enumerate(labels)}
        first_preset = 1 + len(labels)
        econ = {}
        for (cc, h, m), f in result["forecasts"].items():
            if cc != c:
                continue
            base = float(f[0])
            curves = {}
            for s in SERIES:
                if s.key not in meta["window"]:
                    continue
                curves[s.key] = [[0.0 if v == 0 else float(f[idx[(s.key, i, v)]] - base) for v in s.grid]
                                 for i in range(len(meta["window"][s.key]))]
            joint = {p.key: float(f[first_preset + j] - base) for j, (p, _) in enumerate(pre)}
            econ.setdefault(h, {})[m] = {"base": base, "curves": curves, "joint": joint}
        checks = []
        for h, models in econ.items():
            for j, (p, edits) in enumerate(pre):
                add, jnt, bases = [], [], []
                for r in models.values():
                    a = 0.0
                    for (key, month), v in edits.items():
                        i = meta["window"][key].index(month)
                        a += interpolate(SERIES_BY_KEY[key].grid, r["curves"][key][i], v)
                    add.append(r["base"] + a)
                    jnt.append(r["base"] + r["joint"][p.key])
                    bases.append(r["base"])
                b = float(np.median(bases))
                checks.append({"h": h, "preset": p.key, "joint": float(np.median(jnt)) - b,
                               "additive": float(np.median(add)) - b})
        out[c] = {"models": econ, "check": checks}
    return out

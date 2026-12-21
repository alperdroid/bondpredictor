"""The combined forecast: the headline where it beat the median of the models in the backtest.

It averages up to three forecasts, each the median of six fast models (ridge,
adaptive lasso, elastic net, kernel ridge, random forest, gradient boosting;
see ``pilot.py`` for how each is built):

* ``nowcast``: the direct models, with the nowcast of the month that is not
  yet published among their predictors (from this month's pump prices in the
  US, from the four largest economies' flash HICPs in the euro area);
* ``bottom_up``: energy, food, core goods and services inflation forecast
  separately and added up;
* ``nowcast+survey_anchor``: the nowcast models forecasting the deviation
  from the professional forecasters' expected path.

``PARTS`` lists the parts used in each economy.  An economy is listed only if
a combination passed the rule in ``pilot.adoption``: better than the same six
models without the new information over the full backtest and in both halves
at three or more of the four horizons, and better than the headline it
replaces, the weighted combination of the main models, on average
(``docs/inflation_pilot.md``); or, at 3 or 6 months alone, the rule in
``pilot.adoption_by_horizon``.  Since the rerun of 29 November 2026 with the
base-effect models: the US with all three parts at every horizon; the euro
area, fed by the national flash estimates, with all three at 3 months and the
nowcast models at 6.  Japan's bottom-up model no longer passes, so Japan, the
UK, and the euro area beyond 6 months have the weighted combination of the
models (``regimes.weighted_combination``).  At an origin where a part has no
forecast yet (too little history), the parts that exist are averaged.
"""

from __future__ import annotations

import pandas as pd

from .pilot import medians, run_pilot
from .regimes import WEIGHTED

KEY = "ens:combined"
MEDIAN = "ens:median"
# An economy's parts: one tuple for every horizon, or {horizon: tuple} where they differ by horizon.
PARTS: dict[str, tuple[str, ...] | dict[int, tuple[str, ...]]] = {
    "US": ("nowcast", "bottom_up", "nowcast+survey_anchor"),
    "EA": {3: ("nowcast", "bottom_up", "nowcast+survey_anchor"), 6: ("nowcast",)},
}
# Economies whose nowcast needs data entered by hand: without it at the latest origin, the parts that use
# the nowcast are not forecast live and the headline falls back to the weighted combination.
FLASH = ("EA",)


def parts_for(code: str, h: int | None = None, parts: dict | None = None) -> tuple[str, ...]:
    """The parts of an economy's combination at horizon ``h`` (empty where it has none).

    ``h=None``: the parts used at any horizon.
    """
    ps = (PARTS if parts is None else parts).get(code, ())
    if isinstance(ps, dict):
        if h is None:
            return tuple(dict.fromkeys(p for v in ps.values() for p in v))
        return tuple(ps.get(h, ()))
    return tuple(ps)


def headline_model(code: str, available=None, h: int | None = None) -> str:
    """The model whose forecast is an economy's headline (at horizon ``h``; None: at any horizon).

    The sum of monthly forecasts where it was adopted (``accumulated.HEADLINE``: the US at 12 months); the
    combination built on fresh information where it was adopted; elsewhere the weighted combination of the
    models (``regimes``); the plain median where neither is available.
    """
    from .accumulated import KEY as ACCUMULATED
    from .accumulated import adopted

    if adopted(code, h) and (available is None or ACCUMULATED in available):
        return ACCUMULATED
    if parts_for(code, h) and (available is None or KEY in available):
        return KEY
    return WEIGHTED if available is None or WEIGHTED in available else MEDIAN


def combine(F: pd.DataFrame, parts) -> pd.Series:
    """Average of the parts' forecasts that exist at each origin."""
    return F[[p for p in parts if p in F]].mean(axis=1).dropna()


def combined_backtest(pilot: dict, parts: dict | None = None) -> dict:
    """``{(economy, horizon, "ens:combined"): frame}`` with ``forecast``, ``rw`` and ``actual`` per origin."""
    parts = PARTS if parts is None else parts
    out = {}
    for c in parts:
        for h in sorted({hh for (cc, hh, s, _) in pilot if cc == c and s in parts_for(c, None, parts)}):
            ps = parts_for(c, h, parts)
            if not ps:
                continue
            F = medians(pilot, c, h)
            f = combine(F, ps)
            if f.empty:
                continue
            ref = pd.concat([r[["rw", "actual"]] for (cc, hh, s, _), r in pilot.items()
                             if (cc, hh) == (c, h) and s in ps and isinstance(r, pd.DataFrame) and not r.empty])
            ref = ref[~ref.index.duplicated()].reindex(f.index)
            out[(c, h, KEY)] = pd.DataFrame({"forecast": f, "rw": ref["rw"], "actual": ref["actual"]})
    return out


def has_nowcast_signal(dl, code: str, index: pd.PeriodIndex, k: pd.Period) -> bool:
    """Whether the economy's nowcast signal exists at origin ``k`` (for the euro area: every flash is in)."""
    from .pilot import extra_columns, nowcast_signal

    sig = nowcast_signal(extra_columns(dl, code, index)[0], code)
    return sig is not None and k in sig.index and bool(pd.notna(sig.loc[k]))


def latest_combined(store: dict, dl, horizons, parts: dict | None = None, n_jobs: int = 1) -> pd.DataFrame:
    """The combination and its parts, every model refitted on all realised data at each economy's latest print.

    Rows like those of ``forecast.latest_forecasts``: models ``ens:combined`` and ``part:<name>``.
    """
    from .forecast import latest_origin

    parts = PARTS if parts is None else parts
    rows = []
    for c in parts:
        every = parts_for(c, None, parts)
        hs = tuple(h for h in horizons if parts_for(c, h, parts))
        if not hs:
            continue
        frame = store["frames"][c][0]
        k = latest_origin(frame)
        if c in FLASH and not has_nowcast_signal(dl, c, frame.index, k):
            print(f"{c}: no flash estimates for {k} in data/manual/ea_flash.csv; its combination is skipped")
            hs = tuple(h for h in hs if not any(p.startswith("nowcast") for p in parts_for(c, h, parts)))
            every = tuple(dict.fromkeys(p for h in hs for p in parts_for(c, h, parts)))
            if not hs:
                continue
        direct = [p for p in every if p != "bottom_up"]
        res = run_pilot(store, dl, [c], hs, start=str(k), end=str(k), n_jobs=n_jobs,
                        bottomup="bottom_up" in every, sets=direct)
        for h in hs:
            ps = parts_for(c, h, parts)
            F = medians(res, c, h)
            if F.empty or k not in F.index:
                continue
            base = {"country": c, "horizon": h, "latest_print": str(k - 1), "target_month": str(k - 1 + h),
                    "latest_yoy": float(frame["pi"].loc[k])}
            for p in ps:
                if p in F and pd.notna(F.loc[k, p]):
                    rows.append({**base, "model": f"part:{p}", "forecast": float(F.loc[k, p])})
            f = combine(F.loc[[k]], ps)
            if not f.empty:
                rows.append({**base, "model": KEY, "forecast": float(f.iloc[0])})
    return pd.DataFrame(rows)

"""Data for the interactive site (``docs/site``).

``site_data`` gathers everything the page shows into one JSON-ready dict:
inflation history, the latest headline forecasts with 80% bands, the backtest paths,
the accuracy league table, sub-period scores, driver coefficients and the
scenario responses.  ``render`` drops it into the page template.

A refresh after new data needs no new backtest: given ``previous`` (the data
of the last built page, see ``previous_data``) and no backtest results, the
backtest paths and sub-period scores are kept, and the 80% bands keep their
widths around the new median forecasts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import combined
from .accumulated import KEY as ACCUMULATED
from .combined import headline_model
from .evaluation import SUBPERIODS, common_sample, subperiod_table, target_month
from .report import LABELS, NAMES, ORDER, collect

ECONOMIES = ("US", "UK", "JP", "EA")
HORIZONS = (3, 6, 12, 24)
INDEX = {"US": "CPI", "UK": "CPI", "JP": "CPI", "EA": "HICP"}

SHORT = {
    "rw": "No change", "ucsv": "UCSV trend", "ar": "AR benchmark", "sarima": "Seasonal ARIMA", "ridge": "Ridge", "adalasso": "Adaptive lasso",
    "enet": "Elastic net", "di": "Factor model (PCA)", "3prf": "Three-pass filter", "csr": "Subset regression",
    "krr": "Kernel ridge", "rf": "Random forest", "lgbm": "Gradient boosting", "mrf": "Macro random forest",
    "bart": "BART", "hnn": "Hemisphere net", "mlp": "Neural net (MLP)", "panel:ridge": "Pooled ridge",
    "panel:lgbm": "Pooled boosting", "panel:mrf": "Pooled MRF", "panel:bart": "Pooled BART",
    "panel:hnn": "Pooled hemisphere net", "ens:ml": "Mean of ML", "ens:ml+ucsv": "Half ML, half UCSV",
    "ens:median": "Median of models", "ens:weighted": "Weighted combination", "ens:combined": "Headline combination", "ens:accumulated": "Sum of monthly forecasts", "fm:chronos_bolt": "Chronos-Bolt", "fm:chronos2": "Chronos-2",
    "fm:chronos2_cov": "Chronos-2 + macro", "fm:timesfm25": "TimesFM 2.5", "fm:timesfm3": "TimesFM 3.0",
    "fm:timesfm3_cov": "TimesFM 3.0 + macro", "deep:nhits": "N-HiTS", "deep:patchtst": "PatchTST", "deep:tide": "TiDE",
    "deep:lstm": "LSTM",
}


def family(m: str) -> str:
    if m in ("rw", "ucsv", "ar", "sarima"):
        return "benchmark"
    if m in ("ridge", "adalasso", "enet", "di", "3prf", "csr", "panel:ridge"):
        return "linear"
    if m.startswith("ens:"):
        return "ensemble"
    if m.startswith("fm:"):
        return "foundation"
    if m.startswith("deep:"):
        return "deep"
    return "nonlinear"


# Models whose backtest paths the page can replay.
PATH_MODELS = ("ucsv", "ridge", "adalasso", "csr", "krr", "rf", "lgbm", "mrf", "bart", "hnn", "mlp", "panel:ridge",
               "ens:median", "ens:weighted", "ens:combined", "ens:accumulated", "ens:ml+ucsv", "fm:timesfm3_cov", "fm:chronos2_cov",
               "deep:tide")
# Models listed beside the median in the latest-forecast table.
LATEST_MODELS = ("ucsv", "ridge", "csr", "krr", "lgbm", "mrf", "hnn", "mlp", "ens:ml+ucsv", "ens:median", "ens:weighted",
                 "ens:combined", "ens:accumulated")
PART_WORDS = {"nowcast": "nowcast", "bottom_up": "bottom-up", "nowcast+survey_anchor": "survey-anchored"}


def headline_info(code: str, model) -> dict:
    """How an economy's headline forecast is described on the page.

    ``model``: the headline model, or {horizon: model} where it differs by horizon.
    """
    if isinstance(model, dict):
        heads = {int(h): m for h, m in model.items()}
        if len(set(heads.values())) == 1:
            return headline_info(code, next(iter(heads.values())))
        acc = sorted(h for h, m in heads.items() if m == ACCUMULATED)
        if acc:  # the sum of monthly forecasts at some horizons (the US at 12 months), the rest as described
            rest = {h: m for h, m in heads.items() if m != ACCUMULATED}
            info = dict(headline_info(code, rest)) if rest else {"model": ACCUMULATED, "parts": [], "what": ""}
            at = " and ".join(str(h) for h in acc)
            sums = f"the 13 models' forecasts of each of the next {at} months added up"
            info.update({"short": "Headline model", "byH": {str(h): m for h, m in heads.items()}, "acc": acc,
                         "what": f"{info['what']} (at {at} months, {sums})" if rest else sums})
            return info
        short = sorted(h for h, m in heads.items() if m == combined.KEY)
        rest = headline_info(code, next(m for m in heads.values() if m != combined.KEY))
        first = headline_info(code, combined.KEY)
        return {"model": combined.KEY, "short": "Headline model", "parts": first["parts"], "byH": {str(h): m for h, m in heads.items()},
                "upTo": max(short), "what": f"{first['what']} up to {max(short)} months and {rest['what']} beyond"}
    if model == combined.WEIGHTED:
        return {"model": model, "short": "Weighted model", "parts": [],
                "what": "an accuracy-weighted combination of 13 econometric ML models and three benchmarks"}
    if model != combined.KEY:
        return {"model": model, "short": "Median model", "what": "the median of 13 econometric ML models", "parts": []}
    parts = list(combined.parts_for(code))
    words = [PART_WORDS[p] for p in parts]
    what = (f"a combination of {', '.join(words[:-1])} and {words[-1]} models" if len(words) > 1
            else f"the {words[0]} model{'' if parts[0] == 'bottom_up' else 's'}")
    return {"model": model, "short": "Combined model" if len(parts) > 1 else f"{words[0].capitalize()} model", "what": what,
            "parts": parts}


def _r(x, nd: int = 2):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _series(s: pd.Series, nd: int = 2) -> dict:
    """A monthly series as its first month plus a list of values (None where missing)."""
    s = s.sort_index()
    full = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    return {"start": str(full.index.min()), "values": [_r(v, nd) for v in full.to_numpy()]}


def _history(store: dict, c: str) -> pd.Series:
    pi = store["frames"][c][0]["pi"].dropna()
    pi.index = pi.index - 1  # known-at month -> reference month of the print
    return pi


def _bands(r: pd.DataFrame, h: int) -> dict:
    """Edges of the published ranges as offsets from the forecast: ``q10``/``q90`` the 80% range, ``q25``/``q75`` the
    50% range.  Since 30 November 2026 they are the 5th/95th and 20th/80th percentiles of the last 120 known errors
    (``calibration.WIDE``; the 10th/90th held 68% of outcomes, ``docs/inflation_calibration.md``)."""
    from .calibration import live_bands

    return live_bands(r, h, "wide")


def regime_data(study: dict, store: dict) -> dict:
    """The regime study for the page: each economy's state path, the state now, and the headline findings."""
    from . import regime_study as RS
    from . import regimes as R

    regs = study["regimes"]
    rec, lon = study[("compare", "recent", True)], study[("compare", "long", True)]
    weighted = [f"Regime-weighted, worst quarter out ({R.METHOD_LABELS[m]})" for m in R.REGIME_METHODS]
    switch = [n for n in rec.index if "est single model" in n or "Regime best model" in n]
    gain = lambda rel: round(100.0 * (1.0 - float(rel)), 1)
    # switching to the best model, under every regime definition tested (inflation only, and the macro-financial ones)
    drv = study.get(("drivers", "recent"))
    drivers = [] if drv is None else [i for i in drv.index if i.startswith("best model|")]
    worst = [float(v) for v in rec.loc[switch, "rel"]] + ([] if drv is None else [float(v) for v in drv.loc[drivers, "rel"]])
    out = {"methods": [{"key": m, "label": {"levels": "Thresholds", "hmm": "Hidden Markov", "jump": "Jump model"}[m],
                        "states": list(RS.STATE_LABELS[m])} for m in ("jump", "hmm", "levels")],
           "history": {}, "paths": {}, "now": {},
           # gains over the median of the 13 models in percent, rounded here so the page and docs/inflation_regimes.md agree
           "findings": {"recent": gain(rec.loc[R.HEADLINE, "rel"]), "long": gain(lon.loc[R.HEADLINE, "rel"]),
                        "wins": int(rec.loc[R.HEADLINE, "wins"]), "cells": int(rec.loc[R.HEADLINE, "cells"]),
                        "regimeRecent": gain(rec.loc[weighted, "rel"].min()), "regimeLong": gain(lon.loc[weighted, "rel"].min()),
                        "switch": [round(-gain(min(worst))), round(-gain(max(worst)))], "definitions": 3 + len(drivers),
                        "longEconomies": list(study["long_codes"])}}
    for c in ECONOMIES:
        out["history"][c] = _series(_history(store, c).loc["1972-01":], 1)
        out["paths"][c], out["now"][c] = {}, {}
        for m, by in regs.items():
            lab = by[c].labels()
            lab.index = lab.index - 1  # known-at month -> reference month of the print, like the history
            full = lab.reindex(pd.period_range(lab.index.min(), lab.index.max(), freq="M"))
            out["paths"][c][m] = {"start": str(full.index.min()), "states": "".join("-" if pd.isna(v) else str(int(v)) for v in full)}
            last = by[c].now.dropna().iloc[-1]
            out["now"][c][m] = {"state": int(np.argmax(last.to_numpy())), "p": [_r(v, 3) for v in last]}
    return out


def site_data(store: dict, results: dict, latest: pd.DataFrame, scenarios: dict | None, scores: pd.DataFrame,
              frames_for_drivers: dict | None = None, asof: str | None = None, previous: dict | None = None,
              surveys: pd.DataFrame | None = None, weights: pd.DataFrame | None = None, regimes: dict | None = None) -> dict:
    out = {"asof": asof or str(pd.Timestamp.today().date()), "economies": [], "history": {}, "latest": {},
           "paths": {}, "subperiods": {}, "accuracy": [], "models": {}, "headline": {}}
    reused = False
    out["subperiodLabels"] = list(SUBPERIODS)
    for c in ECONOMIES:
        hist = _history(store, c)
        out["history"][c] = _series(hist.loc["1990-01":])
        out["economies"].append({"code": c, "name": NAMES[c], "index": INDEX[c], "month": str(hist.index.max()),
                                 "value": _r(hist.iloc[-1])})
        out["latest"][c], out["paths"][c], out["subperiods"][c] = {}, {}, {}
        heads = {}
        for h in HORIZONS:
            res = collect(results, c, h)
            lat = latest[(latest.country == c) & (latest.horizon == h)].set_index("model")
            head = heads[h] = headline_model(c, lat.index, h)  # the combination where adopted, else the weighted one
            out["headline"][c] = headline_info(c, heads)
            med = float(lat.loc[head, "forecast"])
            backtest = "ens:median" in res
            if not backtest and previous is None:
                raise ValueError(f"no backtest results for {c} h={h} and no previous site data to reuse")
            if backtest:
                if head not in res:
                    raise ValueError(f"{c} h={h}: no backtest of the headline model {head}")
                width = _bands(res[head], h)
            else:
                old = previous["latest"][c][str(h)]
                width = {k: v - old.get("headline", old.get("median")) for k, v in old["bands"].items()}
            entry = {"target": str(lat["target_month"].iloc[0]), "headline": _r(med), "head": head,
                     "bands": {k: _r(med + v) for k, v in width.items()},
                     "models": {m: _r(lat.loc[m, "forecast"]) for m in LATEST_MODELS if m in lat.index},
                     "parts": {m[5:]: _r(lat.loc[m, "forecast"]) for m in lat.index if m.startswith("part:")}}
            if weights is not None:  # the weighted combination's weights (0: left out)
                w = weights[(weights["country"] == c) & (weights["horizon"] == h)]
                entry["weights"] = {m: _r(v, 3) for m, v in zip(w["model"], w["weight"])}
            for m in ("fm:timesfm3_cov", "fm:chronos2_cov"):
                r = res.get(m)
                if r is not None and not r.empty:
                    row = r.iloc[-1]
                    entry["models"][m] = _r(row["forecast"])
                    if m == "fm:timesfm3_cov":
                        entry["tfmBand"] = [_r(row["q10"]), _r(row["q90"])]
            out["latest"][c][h] = entry
            pending = [hh for hh in HORIZONS if hh <= h and combined.parts_for(c, hh)
                       and heads.get(hh) not in (combined.KEY, ACCUMULATED)]
            if pending:  # adopted, but not forecast live (e.g. the euro-area flash estimates are not in yet)
                out["headline"][c]["pending"] = pending
            if not backtest:
                reused = True
                out["paths"][c][h] = previous["paths"][c][str(h)]
                out["subperiods"][c][h] = previous["subperiods"][c][str(h)]
                continue
            out["paths"][c][h] = {}
            for m in PATH_MODELS:
                r = res.get(m)
                if r is None or r.empty:
                    continue
                f = r["forecast"].copy()
                f.index = target_month(f.index, h)
                out["paths"][c][h][m] = _series(f)
            sub = subperiod_table({m: r for m, r in res.items() if not m.startswith("deep:")}, h)
            out["subperiods"][c][h] = {m: [_r(v) for v in sub.loc[m, list(SUBPERIODS)]] for m in sub.index}
    for row in scores.to_dict("records"):
        out["accuracy"].append({"c": row["country"], "h": int(row["horizon"]), "m": row["model"],
                                "rel": _r(row["rel. RW"], 3), "mcs": bool(row["in MCS"]), "p": _r(row["DM p"], 4),
                                "n": int(row["N"]), "start": row["start"]})
    for m in ORDER:
        # The report's label of the combination spells out its parts per economy; the page says that elsewhere.
        out["models"][m] = {"label": SHORT[m] if m == combined.KEY else LABELS[m], "short": SHORT[m], "family": family(m)}
    out["backtestAsof"] = (previous.get("backtestAsof") or previous["asof"]) if reused else out["asof"]
    if surveys is not None and not surveys.empty:  # professional forecasters, on the models' own monthly target
        out["surveys"] = [{"c": r["economy"], "h": int(r["horizon"]), "n": int(r["n"]), "survey": _r(r["rel_survey"], 4),
                           "model": _r(r["rel_ens:median"], 4), "p": _r(r["dm_p_ens:median"], 4),
                           "combined": _r(r.get("rel_ens:combined"), 4), "weighted": _r(r.get("rel_ens:weighted"), 4)}
                          for r in surveys[surveys["basis"] == "monthly"].to_dict("records")]
    if regimes is not None:
        out["regimes"] = regime_data(regimes, store)
    if frames_for_drivers:
        out["drivers"] = drivers_data(frames_for_drivers)
    if scenarios:
        out["scenarios"] = scenario_data(scenarios)
    return out


def drivers_data(frames: dict) -> dict:
    from .explain import boosting_importance, driver_regressions

    d = {}
    for h in (12, 3):
        reg = driver_regressions(frames, h)
        d[f"h{h}"] = [{"driver": r.driver, "c": r.economy, "coef": _r(r.coef, 3), "t": _r(r.t, 2), "p": _r(r.p, 4)}
                      for r in reg.itertuples(index=False)]
        meta = reg.groupby("economy")[["R2", "N", "from", "to"]].first()
        d[f"fit{h}"] = {c: {"r2": _r(meta.loc[c, "R2"]), "n": int(meta.loc[c, "N"]), "from": meta.loc[c, "from"],
                            "to": meta.loc[c, "to"]} for c in meta.index}
    bi = boosting_importance(frames, 12)
    blocks = bi.groupby(["economy", "group"])["gain share"].sum()
    d["blocks"] = {c: {g: _r(v, 3) for g, v in blocks[c].items()} for c in frames}
    return d


def scenario_data(responses: dict) -> dict:
    from .scenario import LEVERS, MODELS, PRESETS

    out = {"levers": [{"key": lv.key, "label": lv.label, "unit": lv.unit, "grid": list(lv.grid), "note": lv.note}
                      for lv in LEVERS],
           "presets": [{"key": p.key, "label": p.label, "blurb": p.blurb, "values": p.values} for p in PRESETS],
           "models": list(MODELS), "resp": {}, "active": {}, "check": []}
    for (c, h, m), r in sorted(responses.items()):
        if not r:
            continue
        out["resp"].setdefault(c, {}).setdefault(str(h), {})[m] = {
            "base": _r(r["base"], 3), "curves": {k: [_r(v, 3) for v in vals] for k, vals in r["curves"].items()}}
        act = out["active"].setdefault(c, {})
        for k, cols in r["active"].items():
            act[k] = sorted(set(act.get(k, [])) | set(cols))
    # How far the lever-by-lever shortcut is from solving each preset jointly (median across models).
    for c in ECONOMIES:
        for h in HORIZONS:
            rs = [responses[(c, h, m)] for m in MODELS if responses.get((c, h, m))]
            for p in PRESETS:
                joint = np.median([r["base"] + r["joint"][p.key] for r in rs])
                add = np.median([r["base"] + r["additive"][p.key] for r in rs])
                base = np.median([r["base"] for r in rs])
                out["check"].append({"c": c, "h": h, "preset": p.key, "joint": _r(joint - base, 3),
                                     "additive": _r(add - base, 3)})
    return out


def stickiness_data(S: dict, latest: pd.DataFrame) -> dict:
    """Stickiness by regime (stickiness.py) for the page: the measures, each economy's elevated-regime probability
    (now and since 2000) and the 12-month forecast with the elevated regime's stickiness."""
    from .combined import headline_model
    from .stickiness import LABELS, MEASURES

    def rows(t):
        out = {}
        for meas in MEASURES:
            for reg in ("normal", "elevated"):
                r = t[(t.measure == meas) & (t.regime == reg)].iloc[0]
                out.setdefault(meas, {})[reg] = [_r(r.estimate, 2), _r(r.lo, 2), _r(r.hi, 2)]
        return out

    T = S["tables"]
    out = {"labels": {m: LABELS[m] for m in MEASURES}, "us": rows(T[("hmm", "US")]), "pooled": rows(T[("hmm", "pooled")]),
           "months": {k: {reg: _r(T[("hmm", k)].loc[T[("hmm", k)]["regime"] == reg, "months"].iloc[0], 0) for reg in ("normal", "elevated")}
                      for k in ("US", "pooled")},
           "rules": {"core_stickier": S["rule1"], "forecasts_better": S["rule2"], "joins": S["rule3"]},
           "scores": {k: {m: _r(v, 3) for m, v in t.mean().items()} for k, t in S["scores"].items()}, "econ": {}}
    for c in {k[1] for k in S["now"]}:
        g = latest[(latest.country == c) & (latest.horizon == 12)].set_index("model")
        if g.empty:
            continue
        head = float(g.loc[headline_model(c, list(g.index), 12), "forecast"])
        nh, nl = S["now"][("hmm", c)], S["now"][("levels", c)]
        path = S.get("paths", {}).get("hmm", {}).get(c)
        e = {"p": _r(nh["p_elev"], 3), "p_levels": _r(nl["p_elev"], 3),
             "add": [_r(nh["elevated"] - nh["normal"], 2), _r(nl["elevated"] - nl["normal"], 2)], "headline": _r(head, 2),
             "sticky": [_r(head + nh["elevated"] - nh["normal"], 2), _r(head + nl["elevated"] - nl["normal"], 2)]}
        if path is not None:
            p = path.loc[pd.Period("2000-01", "M"):]
            e["path"] = {"start": str(p.index[0]), "values": [_r(v, 3) for v in p]}
        out["econ"][c] = e
    return out


def rewind_data(result: dict) -> dict:
    """The past-prices dashboard (rewind.py): editable months, actual changes, presets and model responses."""
    from .rewind import SERIES, summarise

    summ = summarise(result)
    out = {"series": [{"key": s.key, "label": s.label, "grid": list(s.grid), "note": s.note} for s in SERIES], "econ": {}}
    for c, meta in result["meta"].items():
        win = meta["window"]
        months = {k: [str(m) for m in v] for k, v in win.items()}
        presets = []
        for p, edits in meta["presets"]:
            vals = {k: [0.0] * len(v) for k, v in win.items()}
            for (k, m), v in edits.items():
                vals[k][win[k].index(m)] = _r(v, 3)
            presets.append({"key": p.key, "label": p.label, "blurb": p.blurb, "values": vals})
        resp = {}
        for h, models in summ[c]["models"].items():
            resp[str(h)] = {m: {"base": _r(r["base"], 3),
                                "curves": {k: [[_r(v, 3) for v in cv] for cv in curves] for k, curves in r["curves"].items()}}
                            for m, r in models.items()}
        out["econ"][c] = {"months": months, "actual": {k: [_r(v, 3) for v in a] for k, a in meta["actual"].items()},
                          "weights": {k: _r(v, 3) for k, v in meta["weights"].items()}, "origin": meta["origin"],
                          "oil_level": [_r(v, 2) for v in meta.get("oil_level", [])],
                          "currency": {"US": "$", "UK": "£", "JP": "¥", "EA": "€"}.get(c, ""),
                          "presets": presets, "resp": resp,
                          "check": [{**ck, "joint": _r(ck["joint"], 3), "additive": _r(ck["additive"], 3)} for ck in summ[c]["check"]]}
    return out


def previous_data(html: str) -> dict:
    """The data embedded in a page built by ``render``."""
    marker = "const DATA = "
    i = html.find(marker)
    if i < 0:
        raise ValueError("no embedded site data found")
    data, _ = json.JSONDecoder().raw_decode(html, i + len(marker))
    return data


def render(template: str, data: dict) -> str:
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    if "/*__DATA__*/null" not in template:
        raise ValueError("template has no /*__DATA__*/null placeholder")
    return template.replace("/*__DATA__*/null", payload)


def write_site(data: dict, template_path: Path, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render(template_path.read_text(), data))
    return out_path

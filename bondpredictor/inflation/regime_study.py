"""The regime study: which combination of the models to use, and whether to shift it with the regime.

``run`` computes everything from the stored backtests; ``render`` writes it up.  See ``regimes`` for
the methods.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from . import regimes as R
from .evaluation import model_confidence_set, unpack_results

HISTORY = "results/inflation/history"
BENCH = ("ucsv", "ar", "rw")
ECONOMIES = ("US", "UK", "JP", "EA")
HORIZONS = (3, 6, 12, 24)
PREVIOUS = "Median of the models alone"  # the live rule until November 2026
# (name, pool, benchmarks added, first origin scored, sub-period cuts by target month)
SAMPLES = {
    "recent": dict(start="2000-01", splits=("2013-01",), members=R.POOL),  # the models refitted for the live forecast
    "recent18": dict(start="2000-01", splits=("2013-01",), members=R.MEMBERS),  # with the five pooled models
    "long": dict(start="1980-01", splits=("2000-01", "2013-01"), members=R.POOL),
}


def load_history(folder: str | Path = HISTORY) -> dict:
    """Backtests for the origins before 2000 (US, UK and Japan), if the files are there."""
    paths = sorted(glob.glob(str(Path(folder) / "*.csv.gz")))
    return unpack_results(paths) if paths else {}


def regime_set(frames: dict[str, pd.DataFrame], **kw) -> dict[str, dict[str, R.Regimes]]:
    """Regimes of every economy under every method: method -> economy -> ``Regimes``."""
    X = {c: R.regime_inputs(f) for c, f in frames.items()}
    return {m: R.identify(X, m, **kw) for m in R.REGIME_METHODS}


def _cell(results, regs, c, h, members, wide, start, splits, full=True):
    F, y, rw = R.panel(results, c, h, tuple(members) + (BENCH if wide else ()))
    rg = {m: regs[m][c] for m in regs}
    S = R.schemes(F, y, h, rg, full=full)
    if wide:
        S.insert(0, PREVIOUS, R.median(F[[m for m in members if m in F]]))
    return (c, h), R.score(S, y, rw, h, start=start, splits=splits), S


def compare(results: dict, regs: dict, codes, sample: str, wide: bool, n_jobs: int = 4, full: bool = True):
    """Scores of every scheme in every economy-horizon cell: ({cell: score frame}, {cell: forecasts})."""
    from joblib import Parallel, delayed

    spec = SAMPLES[sample]
    out = Parallel(n_jobs=n_jobs)(delayed(_cell)(results, regs, c, h, spec["members"], wide, spec["start"], spec["splits"], full)
                                  for c in codes for h in HORIZONS if (c, h, "ridge") in results)
    return {k: s for k, s, _ in out}, {k: f for k, _, f in out}


def summary(scores: dict, base: str = "Median") -> pd.DataFrame:
    """One row per scheme: RMSE relative to ``base`` averaged over the cells, cells won, sub-periods, horizons."""
    def tab(col):
        return pd.DataFrame({k: v[col] for k, v in scores.items()}).drop("n")

    whole = tab("all")
    rel = whole / whole.loc[base]
    parts = [c for c in next(iter(scores.values())).columns if c.startswith("part")]
    out = pd.DataFrame({"rmse": whole.mean(axis=1), "rel": rel.mean(axis=1), "wins": (rel < 1 - 1e-9).sum(axis=1), "cells": rel.shape[1]})
    for p in parts:
        t = tab(p)
        out[p] = (t / t.loc[base]).mean(axis=1)
    for h in HORIZONS:
        if h in rel.columns.get_level_values(1):
            out[f"h{h}"] = rel.T.xs(h, level=1).mean()
    for c in ECONOMIES:
        if c in rel.columns.get_level_values(0):
            out[c] = rel.T.xs(c, level=0).mean()
    return out


def passes(row: pd.Series) -> bool:
    """The rule set before the tests: better on average, in at least 10 of 16 cells (same share), and in each sub-period."""
    parts = [row[c] for c in row.index if str(c).startswith("part")]
    return bool(row["rel"] < 1 and row["wins"] >= math_ceil(0.625 * row["cells"]) and all(p < 1 for p in parts))


def math_ceil(x: float) -> int:
    return int(np.ceil(x - 1e-9))


GROUPS = {**{k: v for k, v in R.FAMILIES.items() if k != "Pooled"}, "All 13 models (median)": R.POOL, "Trend benchmark (UCSV)": ("ucsv",),
          "Autoregression": ("ar",)}


def describe(regs: dict) -> dict:
    """Tables that describe the regimes: time shares, switches, the state now, the state centres, agreement."""
    shares, now, centres = [], [], {}
    for m, by in regs.items():
        for c, r in by.items():
            lab = r.labels()
            n = np.bincount(lab.to_numpy(), minlength=r.now.shape[1])
            years = len(lab) / 12
            shares.append({"method": m, "economy": c, "from": str(lab.index.min()), **{R.STATE_NAMES[i]: n[i] / len(lab) for i in range(len(n))},
                           "switches per decade": 10 * int((np.diff(lab.to_numpy()) != 0).sum()) / years})
            last = r.now.dropna().iloc[-1]
            now.append({"method": m, "economy": c, "month": str(r.now.dropna().index[-1]), **{R.STATE_NAMES[i]: float(last[i]) for i in range(len(last))}})
        r0 = next(iter(by.values()))
        if r0.centres:
            centres[m] = pd.DataFrame(r0.centres[-1], index=R.STATE_NAMES[:len(r0.centres[-1])], columns=[R.INPUT_LABELS[k] for k in R.REGIME_INPUTS])
    agree = {}
    methods = list(regs)
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            x = pd.concat([pd.concat([regs[a][c].labels().rename("a"), regs[b][c].labels().rename("b")], axis=1).dropna() for c in regs[a]])
            agree[(a, b)] = float((x["a"] == x["b"]).mean())
    return {"shares": pd.DataFrame(shares), "now": pd.DataFrame(now), "centres": centres, "agree": agree}


def episodes(r: R.Regimes, since: str = "1972-01") -> str:
    """The state path as text: ``1973-09 High, 1975-03 Low, ...``."""
    lab = r.labels().loc[pd.Period(since, "M"):]
    ch = lab[lab != lab.shift()]
    return ", ".join(f"{p} {R.STATE_NAMES[s]}" for p, s in ch.items())


def left_out(weights: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How often each model was left out since 2000 (share of origins, by horizon), and its average weight."""
    out, avg = {}, {}
    for (c, h), W in weights.items():
        out[(c, h)] = (W == 0).mean()
        avg[(c, h)] = W.mean()
    out, avg = pd.DataFrame(out), pd.DataFrame(avg)
    return out.T.groupby(level=1).mean().T, avg.T.groupby(level=1).mean().T


def run(results: dict, frames: dict[str, pd.DataFrame], history: dict | None = None, n_jobs: int = 4, log=print,
        vix: pd.Series | None = None) -> dict:
    """Everything the write-up needs.  ``frames``: economy -> real-time data frame; ``history``: pre-2000 backtests.

    ``vix``: the VIX by month (monthly mean), for the regimes built from financial conditions; without it
    those are built from monetary policy, oil and share prices only.
    """
    history = load_history() if history is None else history
    full = R.with_history(results, history)
    long_codes = [c for c in ECONOMIES if (c, 3, "ridge") in history]
    regs = regime_set(frames)
    out = {"regimes": regs, "long_codes": long_codes, "describe": describe(regs),
           "episodes": {m: {c: episodes(r) for c, r in regs[m].items()} for m in ("hmm", "jump")}}
    log("regimes identified")
    for sample, codes in (("recent", ECONOMIES), ("long", long_codes), ("recent18", ECONOMIES)):
        for wide in (False, True):
            if sample == "recent18" and not wide:
                continue
            sc, fc = compare(full, regs, codes, sample, wide, n_jobs)
            sm = summary(sc, PREVIOUS if wide else "Median")  # relative to the median of the models alone
            sm["pass"] = [passes(sm.loc[i]) for i in sm.index]
            out[("compare", sample, wide)] = sm
            if wide:
                out[("forecasts", sample)] = fc
                out[("cells", sample)] = pd.DataFrame({k: v["all"] for k, v in sc.items()}).drop("n")
            log(f"compared the schemes: {sample}, {'with' if wide else 'without'} benchmarks ({len(sc)} cells)")
    # significance of the main schemes against the median of the models alone
    tests = {}
    for sample, codes in (("recent", ECONOMIES), ("long", long_codes)):
        spec, fc = SAMPLES[sample], out[("forecasts", sample)]
        for name in next(iter(fc.values())).columns:
            cells = {}
            for (c, h), S in fc.items():
                _, y, rw = R.panel(full, c, h, spec["members"])
                x = S.loc[pd.Period(spec["start"], "M"):]
                cells[(c, h)] = (x[name], x[PREVIOUS], y, rw, h)
            tests[(sample, name)] = R.pooled_test(cells)
    out["tests"] = tests
    # accuracy by state and tests of state dependence
    for sample, codes in (("recent", ECONOMIES), ("long", long_codes)):
        spec = SAMPLES[sample]
        models = R.POOL + ("ucsv", "ar")
        for m in R.REGIME_METHODS:
            out[("by_state", sample, m)] = pd.concat({h: R.by_state(full, regs[m], codes, h, groups=GROUPS, start=spec["start"], models=models)
                                                      for h in HORIZONS}, axis=1)
            out[("dependence", sample, m)] = pd.DataFrame({h: R.state_dependence(full, regs[m], codes, h, R.POOL, ("ucsv",), start=spec["start"],
                                                                                  models=models) for h in HORIZONS})
    log("accuracy by state")
    # what hindsight could gain
    for sample, codes in (("recent", ECONOMIES), ("long", long_codes)):
        spec, rows = SAMPLES[sample], {}
        for c in codes:
            for h in HORIZONS:
                F, y, _ = R.panel(full, c, h, tuple(spec["members"]) + BENCH)
                o = {}
                for m in R.REGIME_METHODS:
                    x = R.ceilings(F, y, h, R._hard(regs[m][c].now.reindex(F.index).to_numpy(float)), start=spec["start"])
                    o["Best single model"], o["Best fixed weights"] = x["best model"], x["fixed weights"]
                    o[f"Best model in each state ({R.METHOD_LABELS[m]})"] = x["best model by state"]
                    o[f"Best weights in each state ({R.METHOD_LABELS[m]})"] = x["weights by state"]
                rows[(c, h)] = o
        t = pd.DataFrame(rows)
        out[("ceilings", sample)] = pd.DataFrame({"mean": t.mean(axis=1), **{h: t.T.xs(h, level=1).mean() for h in HORIZONS}})
    # sensitivity of the regime-weighted combination to how the regimes are identified
    X = {c: R.regime_inputs(f) for c, f in frames.items()}
    sens = []
    variants = [("jump model, penalty 1", dict(method="jump", penalty=1.0)), ("jump model, penalty 2", dict(method="jump", penalty=2.0)),
                ("jump model, penalty 5", dict(method="jump", penalty=5.0)), ("jump model, penalty 10", dict(method="jump", penalty=10.0)),
                ("jump model, two states", dict(method="jump", K=2)), ("hidden Markov model, two states", dict(method="hmm", K=2)),
                ("hidden Markov model, three states", dict(method="hmm"))]
    for label, kw in variants:
        method = kw.pop("method")
        rg = R.identify(X, method, **kw)
        row = {"regimes": label, "switches per decade": float(np.mean([10 * (np.diff(r.labels().to_numpy()) != 0).sum() / (len(r.labels()) / 12)
                                                                       for r in rg.values()]))}
        for sample, codes in (("recent", ECONOMIES), ("long", long_codes)):
            sc, _ = compare(full, {method: rg}, codes, sample, True, n_jobs, full=False)
            sm = summary(sc, PREVIOUS)
            row[sample] = float(sm.loc[f"Regime-weighted, worst quarter out ({R.METHOD_LABELS[method]})", "rel"])
            row[f"{sample}: same record, no regimes"] = float(sm.loc[R.HEADLINE, "rel"])
        sens.append(row)
    out["sensitivity"] = pd.DataFrame(sens)
    log("sensitivity")
    # how large the errors of the weighted combination are in each state (percentage points)
    for sample, codes in (("recent", ECONOMIES), ("long", long_codes)):
        spec, fc, rows = SAMPLES[sample], out[("forecasts", sample)], {}
        for h in HORIZONS:
            e2, n = np.zeros(R.N_STATES), np.zeros(R.N_STATES)
            for c in codes:
                _, y, _ = R.panel(full, c, h, spec["members"])
                d = pd.concat([(fc[(c, h)][R.HEADLINE] - y).rename("e"), regs["hmm"][c].labels().rename("s")], axis=1)
                d = d.loc[pd.Period(spec["start"], "M"):].dropna()
                for k in range(R.N_STATES):
                    x = d.loc[d["s"] == k, "e"]
                    e2[k] += float((x**2).sum())
                    n[k] += len(x)
            rows[h] = {**{R.STATE_NAMES[k]: np.sqrt(e2[k] / n[k]) if n[k] >= 24 else np.nan for k in range(R.N_STATES)},
                       "All": np.sqrt(e2.sum() / n.sum()), **{f"n {R.STATE_NAMES[k]}": n[k] for k in range(R.N_STATES)}}
        out[("error_size", sample)] = pd.DataFrame(rows).T
    corr, dropped = {}, []
    for c in ECONOMIES:
        for h in HORIZONS:
            F, y, _ = R.panel(full, c, h, R.LIVE_POOL)
            E = F.sub(y, axis=0)
            cm = E[list(R.POOL)].loc[pd.Period("2000-01", "M"):].dropna().corr().to_numpy()
            corr[(c, h)] = float(cm[np.triu_indices_from(cm, 1)].mean())
            for t in range(F.index.get_loc(pd.Period("2000-01", "M")), len(F), 12):
                losses = (E**2).iloc[max(0, t - h + 1 - 120):t - h + 1].dropna(axis=1, thresh=60).dropna()
                if len(losses) >= 60:
                    p = model_confidence_set(losses, alpha=0.25, n_boot=300, block=float(max(12, h)))
                    dropped.append(int((p < 0.25).sum()))
    out["error_corr"] = pd.Series(corr)
    out["confidence_set_dropped"] = float(np.mean(dropped))
    weights = R.weighted_backtest(full)[1]
    out["weights"] = weights
    out["left_out"], out["avg_weight"] = left_out(weights)
    out["latest_weights"] = pd.DataFrame({k: W.iloc[-1] for k, W in weights.items()})
    out.update(run_drivers(full, frames, long_codes, vix, n_jobs))
    log("regimes from monetary policy, oil, share prices and the VIX")
    return out


def run_drivers(full: dict, frames: dict[str, pd.DataFrame], long_codes, vix: pd.Series | None = None, n_jobs: int = 4) -> dict:
    """The tests of regimes built from monetary policy, oil, the stock market and the VIX (keys start with ``driver``)."""
    X = driver_inputs(frames, vix)
    regs = driver_regimes(X)
    out = {"driver_regimes": regs, "driver_names": list(regs)}
    out["driver_now"] = {n: {c: int(r.labels().iloc[-1]) for c, r in by.items()} for n, by in regs.items()}
    out["driver_from"] = {n: {c: str(r.labels().index.min()) for c, r in by.items()} for n, by in regs.items()}
    cols = list(regs["macro jump"]["US"].z[-1].columns)
    out["driver_centres"] = pd.DataFrame(regs["macro jump"]["US"].centres[-1], columns=cols)
    out["driver_shares"] = pd.DataFrame({c: np.bincount(r.labels().to_numpy(), minlength=3) / len(r.labels())
                                         for c, r in regs["macro jump"].items()})
    models = R.POOL + ("ucsv", "ar")
    for sample, codes in (("recent", ECONOMIES), ("long", long_codes)):
        spec = SAMPLES[sample]
        sc, _ = compare_drivers(full, regs, codes, sample, n_jobs)
        out[("drivers", sample)] = summary(sc, PREVIOUS)
        rows = {}
        for name, by in regs.items():
            cds = [c for c in codes if c in by]
            dep = pd.DataFrame({h: R.state_dependence(full, by, cds, h, R.POOL, ("ucsv",), start=spec["start"], models=models) for h in HORIZONS})
            trees = pd.DataFrame({h: R.state_dependence(full, by, cds, h, R.FAMILIES["Linear"], R.FAMILIES["Trees"], start=spec["start"],
                                                       models=models) for h in HORIZONS})
            ce = {}
            for c in cds:
                for h in HORIZONS:
                    F, y, _ = R.panel(full, c, h, tuple(spec["members"]) + BENCH)
                    ce[(c, h)] = R.ceilings(F, y, h, R._hard(by[c].now.reindex(F.index).to_numpy(float)), start=spec["start"])
            ce = pd.DataFrame(ce).mean(axis=1)
            rows[name] = {"benchmark": int((dep < 0.05).sum().sum()), "trees": int((trees < 0.05).sum().sum()), "cells": int(dep.notna().sum().sum()),
                          "hindsight": float(ce["best model by state"]), "hindsight, no regimes": float(ce["best model"])}
        out[("driver_tests", sample)] = pd.DataFrame(rows).T
    return out


# ------------------------------------------------------------------ write-up

NAMES = {"US": "United States", "UK": "United Kingdom", "JP": "Japan", "EA": "Euro area"}
MODEL_NAMES = {"ridge": "Ridge", "adalasso": "Adaptive lasso", "enet": "Elastic net", "di": "Factor model", "3prf": "Three-pass filter",
               "csr": "Subset regression", "krr": "Kernel ridge", "rf": "Random forest", "lgbm": "Gradient boosting",
               "mrf": "Macro random forest", "bart": "BART", "hnn": "Hemisphere net", "mlp": "Neural net", "ucsv": "Trend benchmark (UCSV)",
               "ar": "Autoregression", "rw": "No change"}
STATE_LABELS = {"levels": ("Below 1.5%", "1.5% to 4%", "Above 4%"), "hmm": ("Calm", "Elevated", "High"),
                "jump": ("Calm", "Falling back", "Surging")}
ROWS_SIMPLE = [PREVIOUS, "Median", "Trimmed median (5-year record)", "Trimmed median (whole record)", "Trimmed median, drop 50% (whole record)",
               "Confidence-set median", "Mean", "Accuracy weights (5-year record)", "Accuracy weights (whole record)",
               "Weighted, worst quarter out (5-year record)", "Weighted, worst quarter out (10-year record)", R.HEADLINE,
               "Weighted, worst half out (whole record)", "Weighted median (whole record)", "Discounted accuracy weights",
               "Exponential weights", "Fixed share", "Stacking", "Best single model (5-year record)", "Best single model (whole record)"]
RENAME = {PREVIOUS: "Median of the 13 models (the rule until now)", "Median": "Median, benchmarks added to the pool",
          R.HEADLINE: f"**{R.HEADLINE}: adopted**"}


def _fmt(v, nd=3):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def _md(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def _scheme_table(study: dict, names: list[str]) -> str:
    rec, lon = study[("compare", "recent", True)], study[("compare", "long", True)]
    tests = study["tests"]
    rows = []
    for n in names:
        if n not in rec.index:
            continue
        r, l = rec.loc[n], lon.loc[n] if n in lon.index else None
        p = tests.get(("recent", n), (np.nan, np.nan))[1]
        pl = tests.get(("long", n), (np.nan, np.nan))[1]
        base = n == PREVIOUS
        rows.append([RENAME.get(n, n), _fmt(r["rel"]), "" if base else f"{int(r['wins'])} of {int(r['cells'])}", _fmt(r["part1"]), _fmt(r["part2"]),
                     "" if base else _fmt(p, 3), _fmt(l["rel"]) if l is not None else "",
                     "" if base or l is None else f"{int(l['wins'])} of {int(l['cells'])}", "" if base else _fmt(pl, 3)])
    return _md(rows, ["combination", "2000–2026", "cells better", "to 2012", "2013 on", "p-value", "1980–2026", "cells better", "p-value"])


PLACES = {"US": "the US", "UK": "the UK", "JP": "Japan", "EA": "the euro area"}


def _list(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _same(by: dict, what: str) -> str:
    """``by``: economy -> label.  One phrase when all agree, else the list."""
    if len(set(by.values())) == 1:
        return f"all four economies are {what.format(next(iter(by.values())).lower())}"
    return ", ".join(f"{PLACES[c]} {what.format(v.lower())}" for c, v in by.items())


DRIVER_HOW = {
    "direction": "y/y inflation up or down by more than 0.5 pp over a year, or neither",
    "policy": "policy (short) rate up or down by more than 0.5 pp over a year, or neither",
    "policy x direction": "the two above crossed: nine states",
    "oil": "y/y change in the oil price in local currency, by third of its own earlier history",
    "stocks": "y/y change in share prices, by third of its own earlier history",
    "vix": "monthly average of the VIX, by third of its own earlier history (from 1995)",
    "macro jump": "jump model on inflation's level, change and volatility, the policy-rate change, oil and share prices; three states",
    "macro jump 4": "the same with four states",
    "macro hmm": "hidden Markov model on the same six inputs; three states",
    "macro jump vix": "jump model on the six inputs and the VIX; three states (from 1996)",
}


def _state_name(name: str, k: int | None, by: dict) -> str:
    """What to call state ``k`` of regime ``name`` in a table."""
    if k is None:
        return ""
    if name in DRIVER_STATES:
        return DRIVER_STATES[name][k].lower()
    if name == "policy x direction":
        return f"{DRIVER_STATES['policy'][k // 3].lower()}, inflation {DRIVER_STATES['direction'][k % 3].lower()}"
    K = next(iter(by.values())).now.shape[1]
    return {0: "lowest-inflation state", K - 1: "highest-inflation state"}.get(k, "middle state" if K == 3 else f"state {k + 1} of {K}")


def _driver_rows(study: dict, kind: str, sample: str) -> dict:
    t = study[("drivers", sample)]
    return {i.split("|")[1]: float(t.loc[i, "rel"]) for i in t.index if i.startswith(kind + "|")}


def _driver_answer(study: dict) -> list[str]:
    if ("drivers", "recent") not in study:
        return []
    best = {s: _driver_rows(study, "best model", s) for s in ("recent", "long")}
    wt = {s: _driver_rows(study, "weighted", s) for s in ("recent", "long")}
    head = {s: float(study[("drivers", s)].loc[R.HEADLINE, "rel"]) for s in ("recent", "long")}
    both = [n for n in wt["recent"] if wt["recent"][n] < head["recent"] and wt["long"].get(n, 9) < head["long"]]
    lo, hi = min(min(v.values()) for v in best.values()), max(max(v.values()) for v in best.values())
    n = len(best["recent"])
    return [f"* **Regimes built from monetary policy, oil, the stock market and the VIX do no better.**  A further {n} "
            f"definitions were tested (inflation rising or falling, policy tightening or easing, the two crossed, oil, share "
            f"prices, the VIX, and regime models fed with all of them).  Using the best model of the current regime is "
            f"{100 * (lo - 1):.0f}% to {100 * (hi - 1):.0f}% worse than the median for every one of them.  Weighting the models by "
            f"their record in the current regime " + (f"beats the adopted rule in both samples for {_list(_driver_prose(k) for k in both)} only, by a few tenths of a percent." if both
                                                       else "beats the adopted rule in both samples for none of them.")
            + "  The models already have oil, interest rates and share prices among their predictors, and the tree models "
            "already split on them, so a second layer of regimes on top has little left to add (section 5)."]


def _driver_section(study: dict, long_names: str) -> list[str]:
    if ("drivers", "recent") not in study:
        return []
    names = study["driver_names"]
    now, since = study["driver_now"], study["driver_from"]
    rows = []
    for n in names:
        rows.append([DRIVER_LABELS[n], DRIVER_HOW[n], *[_state_name(n, now[n].get(c), study["driver_regimes"][n]) for c in ECONOMIES]])
    L = ["## 5. Other regimes: monetary policy, oil, the stock market, the VIX", "",
         "The regimes above are read from inflation alone.  The same tests were run on regimes read from the forces "
         "behind it.  Each uses only data available at the forecast date; thirds are of a series' own earlier history.  "
         "The euro-area frame has no share prices, so US prices stand in there.  The VIX is one series for all four "
         "economies.", "",
         _md(rows, ["regime", "how it is defined", "US now", "UK now", "Japan now", "euro area now"]), ""]
    c = study["driver_centres"]
    sh = study["driver_shares"]
    label = {"pi": "Inflation (%)", "pi_d12": "Change over a year (pp)", "pi_vol": "Volatility (pp)", "policy": "Policy rate, change over a year (pp)",
             "oil": "Oil price (y/y, %)", "stocks": "Share prices (y/y, %)"}
    crow = [[f"State {i + 1}"] + [_fmt(c.iloc[i][k], 1) for k in c.columns] + [f"{100 * sh.loc[i].mean():.0f}%"] for i in range(len(c))]
    L += ["State centres of the six-input jump model, latest estimate (share of months: average of the four economies):", "",
          _md(crow, ["state"] + [label[k] for k in c.columns] + ["share of months"]), "",
          "It finds a calm state, a state of falling inflation with policy easing and oil falling, and a state of high and "
          "rising inflation with policy tightening and oil rising: the same three as the model fed with inflation alone.", "",
          "RMSE relative to the median of the 13 models (below 1 is better), 2000–2026 for the four economies and "
          f"1980–2026 for {long_names}.  \"Best model of the regime\": switch each month to the model with the best record in "
          "months of the current regime.  \"Weights by regime record\": the adopted rule, each model scored on that "
          "record.  \"Bias correction\": the adopted forecast plus its own average past error in the current regime.  The "
          "last two columns are for 2000–2026: the number of economy-horizon cells in which a test finds that the models' "
          "accuracy against the trend benchmark depends on the regime (5% level), and what choosing each regime's best "
          "model with hindsight would have scored.", ""]
    rec, lon = study[("drivers", "recent")], study[("drivers", "long")]
    tests = study[("driver_tests", "recent")]
    get = lambda t, key: _fmt(float(t.loc[key, "rel"])) if key in t.index else ""
    rows = [["No regimes", get(rec, "Best single model (whole record)"), get(lon, "Best single model (whole record)"),
             "**" + get(rec, R.HEADLINE) + "**", "**" + get(lon, R.HEADLINE) + "**", get(rec, "Bias-corrected, no regimes"),
             get(lon, "Bias-corrected, no regimes"), "", _fmt(float(tests["hindsight, no regimes"].iloc[0]))]]
    for n in names:
        rows.append([DRIVER_LABELS[n], get(rec, f"best model|{n}"), get(lon, f"best model|{n}"), get(rec, f"weighted|{n}"), get(lon, f"weighted|{n}"),
                     get(rec, f"bias-corrected|{n}"), get(lon, f"bias-corrected|{n}"),
                     f"{int(tests.loc[n, 'benchmark'])} of {int(tests.loc[n, 'cells'])}", _fmt(float(tests.loc[n, "hindsight"]))])
    best = {s: _driver_rows(study, "best model", s) for s in ("recent", "long")}
    own = {s: _driver_rows(study, "best model, own record only", s) for s in ("recent", "long")}
    wt = {s: _driver_rows(study, "weighted", s) for s in ("recent", "long")}
    head = {s: float(study[("drivers", s)].loc[R.HEADLINE, "rel"]) for s in ("recent", "long")}
    simple = [n for n in ("oil", "stocks", "vix") if n in tests.index]
    top = min(wt["long"], key=wt["long"].get)
    bias = {smp: _driver_rows(study, "bias-corrected", smp) for smp in ("recent", "long")}
    bias_worse = all(v > head[smp] for smp in bias for v in bias[smp].values())
    dep_bits = [f"{int(tests.loc[n, 'benchmark'])} of {int(tests.loc[n, 'cells'])} cells for {'the VIX' if n == 'vix' else 'the ' + DRIVER_LABELS[n].lower()}"
                for n in simple]
    L += [_md(rows, ["regime", "best model of the regime, 2000–", "1980–", "weights by regime record, 2000–", "1980–",
                     "bias correction, 2000–", "1980–", "accuracy depends on regime", "best model per regime, hindsight"]), "",
          f"* **Applying the best model of each regime loses everywhere.**  It is {100 * (min(best['recent'].values()) - 1):.0f}% to "
          f"{100 * (max(best['recent'].values()) - 1):.0f}% worse than the median since 2000 and {100 * (min(best['long'].values()) - 1):.0f}% to "
          f"{100 * (max(best['long'].values()) - 1):.0f}% worse since 1980.  Judging each model only on its record inside the regime, "
          f"with no weight on its overall record, does not help ({100 * (min(own['recent'].values()) - 1):.0f}% to "
          f"{100 * (max(own['recent'].values()) - 1):.0f}% worse since 2000).",
          f"* **Hindsight says the opposite, and that is the trap.**  Picking each regime's best model after the fact would "
          f"have beaten the median by {100 * (1 - float(tests['hindsight'].max())):.0f}% to {100 * (1 - float(tests['hindsight'].min())):.0f}%, "
          f"most with the nine-state regime, which has the most states to fit.  In real time the same choice loses.  With "
          f"13 models whose errors are 0.84 correlated, the best model of a regime's past months is mostly the luckiest one.",
          f"* **Weighting by regime record matches the adopted rule and does not beat it.**  Since 2000 the range is "
          f"{_fmt(min(wt['recent'].values()))} to {_fmt(max(wt['recent'].values()))} against {_fmt(head['recent'])}; since 1980 it is "
          f"{_fmt(min(wt['long'].values()))} to {_fmt(max(wt['long'].values()))} against {_fmt(head['long'])}.  "
          f"{DRIVER_LABELS[top]} regimes do best since 1980 ({_fmt(wt['long'][top])}) and are "
          f"{'ahead' if wt['recent'][top] < head['recent'] else 'behind'} since 2000 ({_fmt(wt['recent'][top])}).",
          f"* **Oil, share prices and the VIX do not separate the models.**  The test finds regime-dependent accuracy in "
          f"{_list(dep_bits)}.  "
          f"Monetary policy and the multi-input regime models do somewhat better, about as well as the inflation-only regimes of section 3.",
          "* **Correcting the forecast's bias by regime does not work either.**  Adding the forecast's average past error in "
          "the current regime makes it worse than the adopted rule for every definition"
          + (" in both samples" if bias_worse else " since 2000") + ".  Large one-sided misses (2008–09, 2021–23) teach a "
          "correction that is applied after they have stopped.",
          "* **Why so little is left.**  Oil, interest rates and share prices are already predictors in every model, and the "
          "tree models split on them; the macroeconomic random forest lets its coefficients change with exactly such "
          "states.  The regime information is used once inside the models.  Using it a second time, to choose between "
          "them, mostly adds noise.  The VIX is the one input the models do not have, and its regimes neither separate "
          "the models nor predict the forecast's errors.", ""]
    return L


def _gain(rel: float, verb: str = "gains") -> str:
    """'gains 1.2%' for a ratio below 1, 'is 0.4% worse' above."""
    g = 100.0 * (1.0 - float(rel))
    if abs(g) < 0.05:
        return "is level" if verb == "gains" else "level"
    return f"{verb} {g:.1f}%" if g > 0 else f"is {-g:.1f}% worse"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _left_out_text(lo: pd.DataFrame) -> str:
    """A few sentences on which models the rule drops, from the table of shares."""
    short, long_ = lo[[3, 6]].mean(axis=1), lo[[12, 24]].mean(axis=1)
    name = lambda m: {"bart": "BART", "ucsv": "the UCSV trend", "rw": "no change"}.get(m, MODEL_NAMES[m].lower())
    often = [name(m) for m in short.index if short[m] >= 0.5]
    flip = [name(m) for m in lo.index if short[m] <= 0.1 and long_[m] >= 0.4]
    never = [name(m) for m in lo.index if lo.loc[m].max() <= 0.1]
    out = []
    if often:
        out.append(f"At 3 and 6 months the rule mostly drops {_list(often)}.")
    if flip:
        out.append(f"{_cap(_list(flip))} {'is' if len(flip) == 1 else 'are'} kept at short horizons and often dropped at 12 and 24 months.")
    if never:
        out.append(f"{_cap(_list(never))} {'is' if len(never) == 1 else 'are'} almost never dropped.")
    return "  ".join(out)


def render(study: dict, japan_margin: float | None = None) -> str:
    """The write-up of ``run``'s results, in Markdown.  ``japan_margin``: Japan's headline RMSE relative to the rule's."""
    rec, lon = study[("compare", "recent", True)], study[("compare", "long", True)]
    narrow, rec18 = study[("compare", "recent", False)], study[("compare", "recent18", True)]
    head, hl = rec.loc[R.HEADLINE], lon.loc[R.HEADLINE]
    desc, long_codes = study["describe"], study["long_codes"]
    pct = lambda x: f"{100 * (1 - x):.1f}%"
    regime_rows = [f"Regime-weighted, worst quarter out ({R.METHOD_LABELS[m]})" for m in R.REGIME_METHODS]
    best_regime = min(rec.loc[regime_rows, "rel"])
    switch = [n for n in rec.index if "est single model" in n or "Regime best model" in n]
    long_names = _list(PLACES[c] for c in long_codes)
    latest = study["latest_weights"]
    bench_top = [c for c in ECONOMIES if latest[(c, 24)].idxmax() in BENCH]
    ec = study["error_corr"]
    r5 = rec.loc["Weighted, worst quarter out (5-year record)", "rel"]
    l5 = lon.loc["Weighted, worst quarter out (5-year record)", "rel"]
    es = study[("error_size", "long")]
    ratio = es[R.STATE_NAMES[2]] / es[R.STATE_NAMES[0]]
    hz = {h: float(head[f"h{h}"]) for h in HORIZONS}
    econ = {c: float(head[c]) for c in ECONOMIES if c in head.index}
    everywhere = ", at every horizon and in every economy" if max(hz.values()) < 1 and max(econ.values()) < 1 else ""
    flat = [h for h, v in hz.items() if v >= 0.997]
    where_gain = (f"  Since the base-effect fix of the 3- and 6-month models (below) the gain is at "
                  f"{_list(str(h) for h in HORIZONS if h not in flat)} months; at {_list(str(h) for h in flat)} months the rule "
                  f"and the median are level.") if flat else ""
    regime_best = {smp: (tab.loc[regime_rows, "rel"].idxmin(), float(tab.loc[regime_rows, "rel"].min())) for smp, tab in (("recent", rec), ("long", lon))}
    ahead_both = [n for n in regime_rows if rec.loc[n, "rel"] < head["rel"] and lon.loc[n, "rel"] < hl["rel"]]
    L = ["<!-- Generated by `python -m bondpredictor.inflation regimes`. -->", "",
         "# Leaving out the worst models, and shifting with the regime", "",
         "Two questions were put to the backtests.  Should the models with the worst record be kept out of the "
         "combination?  And since models do better in some inflation regimes than in others, can the regime be "
         "identified in real time and the combination shifted with it?", "",
         "## Answers", "",
         f"* **The worst models are now left out, and the rest are weighted by accuracy.**  Of the 13 models fitted per "
         f"economy and the three benchmarks (no change, the UCSV trend, an autoregression), the quarter with the largest "
         f"mean squared error over every error known at the forecast date is dropped; the others get weights "
         f"proportional to the inverse of that error.  Against the plain median of the 13 models, the rule until now, "
         f"RMSE is {pct(head['rel'])} lower over 2000–2026 (lower in {int(head['wins'])} of {int(head['cells'])} economy-horizon "
         f"cells and in both halves{everywhere}) and {pct(hl['rel'])} lower over 1980–2026 "
         f"({long_names}).{where_gain}  This is the headline in the UK and Japan, and in the euro area beyond 6 months; the US "
         f"headline, and the euro area's at 3 and 6 months, beat it with information the models lack "
         f"(`docs/inflation_pilot.md`).",
         f"* **Nothing is gained by forgetting.**  Since 2000, judged on the whole record the rule {_gain(head['rel'])}; "
         f"judged on the last 5 years it {_gain(r5)}.  Since 1980 the two gain {pct(hl['rel'])} and {pct(l5)}.  The plan made "
         f"before the tests, a median without the worst quarter of the last 5 years, "
         f"{_gain(rec.loc['Trimmed median (5-year record)', 'rel'])}; adding the benchmarks to the median "
         f"{_gain(rec.loc['Median', 'rel'])}.  Of the rules built to adapt quickly, the better of exponential "
         f"weights and fixed share {_gain(min(rec.loc['Exponential weights', 'rel'], rec.loc['Fixed share', 'rel']))}.",
         "* **Regimes are real, and they are identified cleanly.**  Three real-time methods (level thresholds, a hidden "
         "Markov model, a statistical jump model), fitted on the four economies together, pick out the 1970s, the "
         "disinflations and 2021–23.  The accuracy of models against benchmarks differs a lot between regimes.",
         (f"* **Shifting the weights with the regime adds little.**  Scoring each model on its record in months like "
          f"the present one gives {pct(best_regime)} at best over 2000–2026, against {pct(head['rel'])} for the same rule "
          f"without regimes; over 1980–2026 it is {pct(min(lon.loc[regime_rows, 'rel']))} against {pct(hl['rel'])}.  "
          + (f"With level thresholds the regime version is now ahead in both samples, by "
             f"{100 * (head['rel'] - rec.loc[ahead_both[0], 'rel']):.1f} and {100 * (hl['rel'] - lon.loc[ahead_both[0], 'rel']):.1f} "
             f"points, less than the 1% margin set before the tests for preferring a more complex rule.  "
             if ahead_both else "The differences are small and change sign between samples.  ")
          + f"Three reasons it cannot do more: the same regime label has "
         f"meant opposite things (high inflation persisted in the 1970s and reversed in 2022–23); high-inflation "
         f"episodes are few; and a forecast's error is known only when its target month is published, 3 to 24 months later."),
         *_driver_answer(study),
         f"* **Switching is the wrong way to shift.**  Moving to the single model with the best record costs "
         f"{100 * (min(rec.loc[switch, 'rel']) - 1):.0f}% to {100 * (max(rec.loc[switch, 'rel']) - 1):.0f}% of accuracy, "
         f"with or without regimes.  The method that works is gradual: all models keep a say, weights move slowly "
         f"with the whole record, and the benchmarks sit in the pool so that weight can drift towards them when "
         f"the models stop adding value"
         + (f" (24 months ahead a benchmark has the largest weight in {_list(PLACES[c] for c in bench_top)} today)." if bench_top else "."),
         f"* **What regimes are good for is the size of the error, not the choice of model.**  Since 1980, errors made "
         f"in the high state have been {ratio.min():.1f} to {ratio.max():.1f} times those made in the calm state (last section).", "",
         f"The gains are small because the models share their information: their errors are {ec.min():.2f} to {ec.max():.2f} "
         f"correlated ({ec.mean():.2f} on average), and even weights chosen with hindsight would beat the median by only "
         f"about a tenth (section 4).  Fresh information moved accuracy far more (`docs/inflation_pilot.md`).", "",
         "## How the tests were run", "",
         "* **Forecasts.**  Monthly origins, 3, 6, 12 and 24 months ahead, each made with the data published by then.  "
         f"For this study the backtests of the 13 models and the benchmarks were extended back from 2000 to 1972 for "
         f"{long_names} (`results/inflation/history/`), so that the weights in 2000 already rest on 28 years of "
         f"errors and the regime tests see the 1970s and 1980s.  The euro area has no data for that.",
         "* **Timing.**  At origin *k* only the errors of forecasts made up to *k − h* are known; every rule uses "
         "those and nothing later.  Regimes at *k* use data up to *k*.",
         "* **Two samples.**  2000–2026 for the four economies (16 economy-horizon cells), the sample of all other "
         f"results; and 1980–2026 for {long_names} ({4 * len(long_codes)} cells).  Sub-periods are by the month forecast.",
         "* **The pool.**  The 13 models refitted for the live forecast, with and without the three benchmarks.  "
         "(The five pooled models of the main report are not refitted live; adding them changes little, see below.)",
         "* **The rule for adopting a combination**, fixed before the tests: lower RMSE than the median on average "
         "over the cells, in at least 10 of the 16 cells (8 of 12), and on average in each sub-period; the simplest "
         "scheme that passes, unless a more complex one is more than 1% better.",
         "* **p-values** test a combination against the median of the 13 models over all cells together: squared-error "
         "differences, scaled by each cell's no-change error, averaged by origin; Newey-West variance with 24 lags; "
         "one-sided.  They do not allow for the number of combinations tried.", "",
         "## 1. Keeping the worst out, and weighting the rest", "",
         "RMSE relative to the median of the 13 models, averaged over the cells (below 1 is better).  Pool: the 13 "
         "models and the three benchmarks.  \"5-year record\": mean squared error over the last 60 known errors; "
         "\"whole record\": over all of them.", "",
         _scheme_table(study, ROWS_SIMPLE), "",
         f"* Leaving out the worst quarter now matters little.  Judged on the whole record, it takes the median from "
         f"{_fmt(rec.loc['Median', 'rel'])} to {_fmt(rec.loc['Trimmed median (whole record)', 'rel'])} and the accuracy weights from "
         f"{_fmt(rec.loc['Accuracy weights (whole record)', 'rel'])} to {_fmt(head['rel'])}.  Moving from the median to weights "
         f"{_gain(rec.loc['Accuracy weights (whole record)', 'rel'] / rec.loc['Median', 'rel'], 'is worth')}.  Before the base-effect fix "
         f"of 29 November, leaving out the worst quarter mattered more: the tree models it dropped at 3 and 6 months are "
         f"now among the better ones there.",
         f"* The confidence-set median lets a test decide how many models to drop (Hansen, Lunde and Nason).  With ten "
         f"years of errors the test drops {study['confidence_set_dropped']:.1f} of the 16 on average, so it stays close to the median.",
         "* Stacking and the exponential-weight rules fit recent errors closely and pay for it out of sample.",
         "* Dropping half instead of a quarter is better since 1980 and worse since 2000; the quarter was the share set "
         "before the tests and is kept.", ""]
    cells = study[("cells", "recent")]
    rel = (cells.loc[R.HEADLINE] / cells.loc[PREVIOUS]).unstack()
    rows = [[NAMES[c]] + [_fmt(rel.loc[c, h]) for h in HORIZONS] for c in ECONOMIES if c in rel.index]
    rows.append(["Average"] + [_fmt(rel[h].mean()) for h in HORIZONS])
    L += ["The adopted rule by economy and horizon, 2000–2026, RMSE relative to the median of the 13 models:", "",
          _md(rows, ["economy"] + [f"{h} months" for h in HORIZONS]), "",
          f"Other pools.  Without the benchmarks the same rule gives {_fmt(narrow.loc[R.HEADLINE, 'rel'])} "
          f"({int(narrow.loc[R.HEADLINE, 'wins'])} of 16 cells).  With the five pooled models added it gives "
          f"{_fmt(rec18.loc[R.HEADLINE, 'rel'])} against the median of all 18 ({int(rec18.loc[R.HEADLINE, 'wins'])} of 16).", ""]
    # ---- regimes
    L += ["## 2. Identifying the regime in real time", "",
          "Inputs, per economy and month, as published at the time: y/y inflation, its change over a year, and the "
          "volatility of monthly changes.  Three methods, each with three states:", "",
          "* **Level thresholds.**  Inflation below 1.5%, 1.5% to 4%, above 4%.  Nothing is estimated.",
          "* **Hidden Markov model** (Hamilton 1989).  Gaussian states, estimated by EM; the state of a month is its "
          "filtered probability, which uses no later data.",
          "* **Statistical jump model** (Nystrup, Lindstrom and Madsen 2020; Shu, Yu and Mulvey 2024).  A clustering "
          "of the months with a penalty for every change of state, so regimes persist; the state of a month is the "
          "end of the cheapest path up to it.", "",
          "The two estimated models are fitted on the four economies together, with the inputs on one scale, so a "
          "state means the same thing everywhere and the euro area, whose data start in 1995, is classified with "
          "what the others' histories teach.  They are re-estimated every 12 months on the data up to then (first in "
          "January 1972), and at each re-estimation the earlier months are relabelled with the new estimates, so "
          "\"months like this one\" is judged with one yardstick.", ""]
    for m in ("hmm", "jump"):
        c = desc["centres"][m]
        rows = [[STATE_LABELS[m][i]] + [_fmt(v, 1) for v in c.iloc[i]] for i in range(len(c))]
        L += [f"State centres, {R.METHOD_LABELS[m]}, latest estimate:", "", _md(rows, ["state"] + list(c.columns)), ""]
    L += ["The hidden Markov model sorts months mainly by level and volatility.  The jump model separates direction: "
          "its middle state is inflation falling back from a peak, its top state inflation surging.", ""]
    sh = desc["shares"]
    rows = []
    for m in R.REGIME_METHODS:
        for _, r in sh[sh["method"] == m].iterrows():
            rows.append([R.METHOD_LABELS[m], NAMES[r["economy"]], r["from"]] + [f"{100 * r[k]:.0f}%" for k in R.STATE_NAMES]
                        + [_fmt(r["switches per decade"], 1)])
    L += ["Share of months in each state (lowest, middle, highest) and changes of state per decade, as classified in real time:", "",
          _md(rows, ["method", "economy", "from", "lowest", "middle", "highest", "changes per decade"]), "",
          "The jump model's path, month of each change:", ""]
    for c in ECONOMIES:
        text = study["episodes"]["jump"][c]
        for i, name in enumerate(R.STATE_NAMES):
            text = text.replace(f" {name}", f" {STATE_LABELS['jump'][i].lower()}")
        L += [f"* {NAMES[c]}: {text}."]
    ag = desc["agree"]
    now = desc["now"]
    levels_now = {r["economy"]: STATE_LABELS["levels"][int(np.argmax([r[k] for k in R.STATE_NAMES]))] for _, r in now[now["method"] == "levels"].iterrows()}
    hmm_now = {r["economy"]: r[R.STATE_NAMES[0]] for _, r in now[now["method"] == "hmm"].iterrows()}
    jump_now = {r["economy"]: STATE_LABELS["jump"][int(np.argmax([r[k] for k in R.STATE_NAMES]))] for _, r in now[now["method"] == "jump"].iterrows()}
    L += ["", f"The two estimated models agree on {100 * ag[('hmm', 'jump')]:.0f}% of the months.  Thresholds flip far more "
          "often, because inflation spends long spells near 1.5% and 4%.  The jump model's states barely depend on its "
          "penalty between 1 and 5 (table in section 4).", "",
          f"**Now** ({now['month'].iloc[0]}).  By the thresholds, " + _same(levels_now, "in the {} band")
          + ".  By the hidden Markov model, the probability of the calm state is " + _list(f"{100 * hmm_now[c]:.0f}% in {PLACES[c]}" for c in ECONOMIES)
          + ".  By the jump model, " + _same(jump_now, "{}")
          + ".  Inflation of 3% to 4% that is steady from month to month sits closer to the calm centre than to the elevated one.", ""]
    # ---- accuracy by state
    L += ["## 3. Do the models behave differently across regimes?", "",
          "RMSE relative to no change by state of the hidden Markov model at the forecast date.  A group's forecast is "
          "the median of its members.  Squared errors are scaled by each economy's no-change error before pooling.", ""]
    for sample, title, codes in (("long", f"1980–2026, {long_names}", long_codes), ("recent", "2000–2026, four economies", ECONOMIES)):
        t = study[("by_state", sample, "hmm")]
        rows = []
        for g in [i for i in t.index if i != "n"]:
            rows.append([g] + [_fmt(t.loc[g, (h, k)], 2) for h in (3, 12, 24) for k in range(R.N_STATES)])
        rows.append(["months"] + [f"{int(t.loc['n', (h, k)])}" for h in (3, 12, 24) for k in range(R.N_STATES)])
        L += [f"{title}:", "", _md(rows, ["group"] + [f"{h}m, {STATE_LABELS['hmm'][k].lower()}" for h in (3, 12, 24) for k in range(R.N_STATES)]), ""]
    dep = {m: pd.concat([study[("dependence", "long", m)], study[("dependence", "recent", m)].loc[[c for c in ECONOMIES if c not in long_codes]]])
           for m in R.REGIME_METHODS}
    counts = {m: (int((d < 0.05).sum().sum()), int(d.notna().sum().sum())) for m, d in dep.items()}
    L += ["* Twenty-four months ahead, in the long sample, the models lose to the trend benchmark in the calm and "
          "elevated states and beat it in the high state.  Since 2000 the two are level in the calm state and the "
          "models are ahead in the elevated one.  The ranking of models against benchmarks depends on the regime, and "
          "the dependence itself has changed between eras.",
          "* Within the models, the linear ones are ahead of the trees in most states, by most at 3 months when "
          "inflation is high: trees cannot forecast outside the range they were trained on.  In the calm and elevated "
          "states the median of all 13 is as good as the best group.  In the high state one group is well ahead at "
          "each horizon, but a different one each time, on fewer than 50 months of data.",
          "* A formal test (Giacomini and White 2006: does the squared-error difference between the models' median "
          "and the trend benchmark depend on the state?) rejects at 5% in "
          + _list(f"{counts[m][0]} of {counts[m][1]} economy-horizon cells with the {R.METHOD_LABELS[m]}" for m in R.REGIME_METHODS)
          + ".  That is more than chance, but far from everywhere; the clearest cases are the UK and the euro area 24 months ahead.", ""]
    # ---- regime shifting
    regime_names = [f"Regime trimmed median ({R.METHOD_LABELS[m]})" for m in R.REGIME_METHODS] + regime_rows \
        + ["Similarity-weighted, worst quarter out"] + [f"Regime best model ({R.METHOD_LABELS[m]})" for m in R.REGIME_METHODS]
    L += ["## 4. Does shifting with the regime pay?", "",
          "Each rule below scores a model on its past errors weighted by how much the month of each error belonged to "
          "the state of the forecast date (probabilities for the hidden Markov model), shrunk towards the model's "
          "all-state score with 24 months of weight.  \"Similarity-weighted\" names no regime: each past month counts "
          "by how close its three inputs were to today's.  All use the whole record.", "",
          _scheme_table(study, [PREVIOUS, R.HEADLINE] + regime_names), "",
          "The fair comparison is with the adopted rule in the second row, which uses the same record without regimes.  "
          + (f"{_list(ahead_both)} {'is' if len(ahead_both) == 1 else 'are'} ahead of it in both samples, by less than the 1% "
             "margin set before the tests for preferring a more complex rule; the regime models estimated from the "
             "data are not.  " if ahead_both else "No regime version beats it in both samples.  ")
          + "When the study was first run, before that control, regime weighting looked 1% better "
          "than weighting on a 5-year record; the gain came from the longer record, not from the regimes.  Regime "
          "versions of the median gain no more than the median without the worst quarter, and switching to the best "
          "model of the current regime is as costly as switching without regimes.", ""]
    sens = study["sensitivity"]
    rows = [[r["regimes"], _fmt(r["switches per decade"], 1), _fmt(r["recent"]), _fmt(r["recent: same record, no regimes"]),
             _fmt(r["long"]), _fmt(r["long: same record, no regimes"])] for _, r in sens.iterrows()]
    L += ["How the result depends on the regime model (regime-weighted, worst quarter out; RMSE relative to the median of the 13 models):", "",
          _md(rows, ["regimes", "changes per decade", "2000–2026", "no regimes", "1980–2026", "no regimes"]), "",
          "**What hindsight could gain.**  RMSE relative to the median of the same pool (models and benchmarks) for "
          "choices fitted on the test sample itself, which no real-time rule can match:", ""]
    for sample, title in (("recent", "2000–2026"), ("long", "1980–2026")):
        t = study[("ceilings", sample)]
        rows = [[i] + [_fmt(t.loc[i, k]) for k in ["mean"] + list(HORIZONS)] for i in t.index]
        L += [f"{title}:", "", _md(rows, ["chosen with hindsight", "average"] + [f"{h} months" for h in HORIZONS]), ""]
    cr, cl = study[("ceilings", "recent")]["mean"], study[("ceilings", "long")]["mean"]
    by_state = [i for i in cr.index if i.startswith("Best weights in each state")]
    extra = [100 * (c["Best fixed weights"] - c[i]) for c in (cr, cl) for i in by_state]
    lo_hi = lambda a, b: f"{pct(max(a, b))} to {pct(min(a, b))}"
    L += [f"Knowing the best single model in advance would be worth {lo_hi(cr['Best single model'], cl['Best single model'])}.  "
          f"The best fixed weights, 16 numbers fitted in sample, are worth {lo_hi(cr['Best fixed weights'], cl['Best fixed weights'])}; "
          f"fitting them separately for each state, three times as many numbers, adds {min(extra):.0f} to {max(extra):.0f} points more.  "
          f"The real-time rule captures {100 * (1 - head['rel']):.0f} to {100 * (1 - hl['rel']):.0f} points of this, and regimes have "
          "little room to add to it.", ""]
    # ---- weights
    lo, latest = study["left_out"], study["latest_weights"]
    rows = [[MODEL_NAMES[m]] + [f"{100 * lo.loc[m, h]:.0f}%" for h in HORIZONS] for m in lo.index]
    L += _driver_section(study, long_names)
    L += ["## 6. Which models are left out", "",
          "Share of forecast dates since 2000 at which a model was among the dropped quarter, averaged over the four economies:", "",
          _md(rows, ["model"] + [f"{h} months" for h in HORIZONS]), "",
          _left_out_text(lo), "",
          f"At the latest backtest origin ({study['weights'][('US', 12)].index[-1]}):", ""]
    for c in ECONOMIES:
        bits = []
        for h in HORIZONS:
            w = latest[(c, h)]
            top = w.sort_values(ascending=False).index[0]
            bits.append(f"{h} months: {', '.join(MODEL_NAMES[m].lower() if m != 'bart' else 'BART' for m in w.index if w[m] == 0)} out, "
                        f"largest weight {MODEL_NAMES[top].lower()} ({100 * w[top]:.0f}%)")
        L += [f"* {NAMES[c]}.  " + "; ".join(bits) + "."]
    # ---- error size
    L += ["", "## 7. What the regime does tell you: the size of the error", "",
          "RMSE of the adopted combination in percentage points, by the hidden Markov state at the forecast date:", ""]
    for sample, title in (("recent", "2000–2026, four economies"), ("long", f"1980–2026, {long_names}")):
        t = study[("error_size", sample)]
        rows = [[f"{h} months"] + [_fmt(t.loc[h, k], 2) for k in R.STATE_NAMES] + [_fmt(t.loc[h, "All"], 2)]
                + [f"{int(t.loc[h, f'n {R.STATE_NAMES[0]}'])} / {int(t.loc[h, f'n {R.STATE_NAMES[1]}'])} / {int(t.loc[h, f'n {R.STATE_NAMES[2]}'])}"] for h in HORIZONS]
        L += [f"{title}:", "", _md(rows, ["horizon"] + [s.lower() for s in STATE_LABELS["hmm"]] + ["all", "months (calm / elevated / high)"]), ""]
    L += ["Errors grow with the state at the forecast date, with one exception: 24 months ahead since 2000, the largest "
          "misses were forecasts of 2021–22 made from calm months.  A regime is identified from data up to the forecast "
          "date; it does not say what the regime will be at the target date.", "",
          "The published ranges around the forecasts come from the last ten years of errors, which include 2021–23.  "
          "In a calm state they are therefore on the wide side.  Ranges that depend on the state are a natural next step.", "",
          "## Caveats", "",
          "* The adopted rule was not the plan made before the tests (a median without the worst quarter of the last 5 "
          "years, which did nothing).  It came out of comparing some forty combinations, so its measured gain is an "
          f"upper estimate.  What speaks for it: it passes the adoption rule in both samples and the gain is in "
          f"both halves of each sample.  Against it: since the base-effect fix its gain is about 1%, it is level with "
          f"the median at 3 and 6 months, and with the five pooled models in the pool it no longer passes "
          f"({_fmt(rec18.loc[R.HEADLINE, 'rel'])}).",
          "* A weighted mean is less robust than a median to one model going wrong on a single date.  Leaving out the "
          "quarter with the worst record limits that; it does not remove it.",
          "* Backtests use today's data vintages; the pre-2000 backtests start with ten years of training data and are "
          "noisier than the later ones.",
          "* The euro area has no history before 2000, so its weights rest on a shorter record.",
          *([f"* Japan's headline (the bottom-up model) beats this combination by {100 * (1 - japan_margin):.1f}% on average.  "
             "It still passes the rule for adopting a headline; the margin is thin."] if japan_margin is not None else []), "",
          "## References", "",
          "Aiolfi and Timmermann (2006), Persistence in forecasting performance and conditional combination strategies, *Journal of Econometrics*.  "
          "Bates and Granger (1969), The combination of forecasts, *Operational Research Quarterly*.  "
          "Cesa-Bianchi and Lugosi (2006), *Prediction, Learning, and Games*.  "
          "Chauvet and Piger (2008), A comparison of the real-time performance of business cycle dating methods, *Journal of Business and Economic Statistics*.  "
          "Dendramis, Kapetanios and Marcellino (2020), A similarity-based approach for macroeconomic forecasting, *Journal of the Royal Statistical Society A*.  "
          "Diebold and Shin (2019), Machine learning for regularized survey forecast combination, *International Journal of Forecasting*.  "
          "Giacomini and White (2006), Tests of conditional predictive ability, *Econometrica*.  "
          "Hamilton (1989), A new approach to the economic analysis of nonstationary time series and the business cycle, *Econometrica*.  "
          "Hansen, Lunde and Nason (2011), The model confidence set, *Econometrica*.  "
          "Herbster and Warmuth (1998), Tracking the best expert, *Machine Learning*.  "
          "Hubrich and Skudelny (2017), Forecast combination for euro area inflation: a cure in times of crisis?, *Journal of Forecasting*.  "
          "Nystrup, Lindstrom and Madsen (2020), Learning hidden Markov models with persistent states by penalizing jumps, *Expert Systems with Applications*.  "
          "Samuels and Sekkel (2017), Model confidence sets and forecast combination, *International Journal of Forecasting*.  "
          "Shu, Yu and Mulvey (2024), Downside risk reduction using regime-switching signals: a statistical jump model approach, *Journal of Asset Management*.  "
          "Stock and Watson (2004), Combination forecasts of output growth in a seven-country data set, *Journal of Forecasting*.  "
          "Stock and Watson (2007), Why has U.S. inflation become harder to forecast?, *Journal of Money, Credit and Banking*.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ regimes from monetary policy, oil, stocks and the VIX

POLICY = {"US": "fedfunds_d12", "UK": "policy_rate_d12", "JP": "call_rate_d12", "EA": "euribor3m_d12"}  # 12-month change, pp
STOCKS_FROM = {"EA": "US"}  # the euro-area frame has no share prices: the US series stands in
DRIVER_LABELS = {
    "direction": "Inflation direction", "policy": "Monetary policy", "policy x direction": "Monetary policy and inflation direction",
    "oil": "Oil price", "stocks": "Stock market", "vix": "VIX", "macro jump": "Jump model, six macro-financial inputs",
    "macro jump 4": "Jump model, six inputs, four states", "macro hmm": "Hidden Markov model, six macro-financial inputs",
    "macro jump vix": "Jump model, seven inputs with the VIX",
}
# The same in running text (no commas, so the names can be listed).
DRIVER_PROSE = {"vix": "the VIX", "macro jump": "the jump model on six macro-financial inputs",
                "macro jump 4": "the four-state jump model on six inputs",
                "macro hmm": "the hidden Markov model on six macro-financial inputs",
                "macro jump vix": "the jump model on seven inputs with the VIX"}


def _driver_prose(k: str) -> str:
    return DRIVER_PROSE.get(k, DRIVER_LABELS[k].lower())


DRIVER_STATES = {
    "direction": ("Falling", "Steady", "Rising"), "policy": ("Easing", "On hold", "Tightening"),
    "oil": ("Lowest third", "Middle third", "Highest third"), "stocks": ("Lowest third", "Middle third", "Highest third"),
    "vix": ("Lowest third", "Middle third", "Highest third"),
}
MOVE = 0.5  # pp over 12 months: inflation counts as rising or falling, policy as tightening or easing, beyond this


def _one_hot(state: pd.Series, K: int) -> R.Regimes:
    s = state.dropna().astype(int)
    return R.Regimes(pd.DataFrame(np.eye(K)[s.to_numpy()], index=s.index, columns=range(K)))


def by_sign(x: pd.Series, move: float = MOVE) -> pd.Series:
    """0 below ``-move``, 2 above ``move``, 1 between (NaN where ``x`` is missing)."""
    return pd.Series(np.where(x.isna(), np.nan, np.where(x > move, 2.0, np.where(x < -move, 0.0, 1.0))), index=x.index)


def by_tercile(x: pd.Series, min_obs: int = 60) -> pd.Series:
    """Which third of its own earlier history each value falls in (0, 1, 2), using earlier months only."""
    lo = x.expanding(min_obs).quantile(1 / 3).shift(1)
    hi = x.expanding(min_obs).quantile(2 / 3).shift(1)
    return pd.Series(np.where(x.isna() | lo.isna(), np.nan, np.where(x > hi, 2.0, np.where(x < lo, 0.0, 1.0))), index=x.index)


def driver_inputs(frames: dict[str, pd.DataFrame], vix: pd.Series | None = None, start: str = R.REGIME_START) -> dict[str, pd.DataFrame]:
    """Per economy: inflation's level, change and volatility, the policy-rate change, oil and stock-price growth, the VIX.

    All as known at each origin.  The policy rate and share prices are carried forward up to two months
    where the latest month is not yet published.
    """
    out = {}
    for c, f in frames.items():
        src = frames[STOCKS_FROM.get(c, c)]
        x = pd.DataFrame({"pi": f["pi"], "pi_d12": f["pi_d12"], "pi_vol": f["pi_vol"], "policy": f[POLICY[c]].ffill(limit=2),
                          "oil": f["oil_yoy"], "stocks": src["stocks_yoy"].reindex(f.index).ffill(limit=2)})
        if vix is not None:
            x["vix"] = vix.reindex(f.index).ffill(limit=1)
        out[c] = x.loc[pd.Period(start, "M"):]
    return out


def driver_regimes(inputs: dict[str, pd.DataFrame], first: str = R.REGIME_FIRST, estimated: bool = True) -> dict[str, dict[str, R.Regimes]]:
    """Regimes from one driver at a time, from two crossed, and from models of all of them: name -> economy -> regimes."""
    cut = pd.Period(first, "M")
    out = {k: {} for k in ("direction", "policy", "policy x direction", "oil", "stocks")}
    has_vix = all("vix" in x for x in inputs.values())
    if has_vix:
        out["vix"] = {}
    for c, x in inputs.items():
        direction, policy = by_sign(x["pi_d12"]), by_sign(x["policy"])
        out["direction"][c] = _one_hot(direction.loc[cut:], 3)
        out["policy"][c] = _one_hot(policy.loc[cut:], 3)
        out["policy x direction"][c] = _one_hot((3 * policy + direction).loc[cut:], 9)
        out["oil"][c] = _one_hot(by_tercile(x["oil"]).loc[cut:], 3)
        out["stocks"][c] = _one_hot(by_tercile(x["stocks"]).loc[cut:], 3)
        if has_vix:
            out["vix"][c] = _one_hot(by_tercile(x["vix"]).loc[cut:], 3)
    if estimated:
        six = {c: x[["pi", "pi_d12", "pi_vol", "policy", "oil", "stocks"]].dropna() for c, x in inputs.items()}
        out["macro jump"] = R.identify(six, "jump", first="1980-01")
        out["macro jump 4"] = R.identify(six, "jump", first="1980-01", K=4)
        out["macro hmm"] = R.identify(six, "hmm", first="1980-01")
        if has_vix:
            seven = {c: x[["pi", "pi_d12", "pi_vol", "policy", "oil", "stocks", "vix"]].dropna() for c, x in inputs.items()}
            out["macro jump vix"] = R.identify(seven, "jump", first="1996-01")
    return out


def _driver_cell(results, regs, c, h, members, start, splits):
    F, y, rw = R.panel(results, c, h, tuple(members) + BENCH)
    E2 = R.squared_errors(F, y)
    whole = R.past_scores(E2, h, window=None)
    S = {PREVIOUS: R.median(F[[m for m in members if m in F]]), R.HEADLINE: R.inverse_mse(F, whole, share=R.TRIM_SHARE),
         "Best single model (whole record)": R.best_model(F, whole)}
    for name, by in regs.items():
        if c not in by:
            continue
        st = by[c].aligned(F.index)
        soft = R.past_scores(E2, h, window=None, states=st)
        own = R.past_scores(E2, h, window=None, states=st, shrink=1e-6)
        S[f"best model|{name}"] = R.best_model(F, soft)
        S[f"best model, own record only|{name}"] = R.best_model(F, own)
        S[f"weighted|{name}"] = R.inverse_mse(F, soft, share=R.TRIM_SHARE)
        S[f"trimmed median|{name}"] = R.trimmed_median(F, soft)
        S[f"bias-corrected|{name}"] = R.bias_corrected(S[R.HEADLINE], y, h, st)
    S["Bias-corrected, no regimes"] = R.bias_corrected(S[R.HEADLINE], y, h)
    S = pd.DataFrame(S)
    return (c, h), R.score(S, y, rw, h, start=start, splits=splits), S


def compare_drivers(results: dict, regs: dict, codes, sample: str, n_jobs: int = 4):
    """Like ``compare``, for the rules that shift with a driver regime: ({cell: scores}, {cell: forecasts})."""
    from joblib import Parallel, delayed

    spec = SAMPLES[sample]
    out = Parallel(n_jobs=n_jobs)(delayed(_driver_cell)(results, regs, c, h, spec["members"], spec["start"], spec["splits"])
                                  for c in codes for h in HORIZONS if (c, h, "ridge") in results)
    return {k: s for k, s, _ in out}, {k: f for k, _, f in out}

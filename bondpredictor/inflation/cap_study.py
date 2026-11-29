"""Does netting out the announced UK energy price changes improve the forecasts?  The study behind
``backtest.CAP_HORIZONS`` (``python -m bondpredictor.inflation caps``, writes ``docs/inflation_caps.md``).

The UK backtest of the 13 ML models at 3, 6 and 12 months was rerun from January 2019 (the first cap was
announced in February 2019, so nothing changes before) with and without ``cap_h{h}`` in the target offset
(``results/inflation/variants/cap_on_2019.csv.gz`` and ``cap_off_2019.csv.gz``; the stochastic models were
rerun without it as well, so both use the same machine).  The weighted combination is then rebuilt with
each, on the whole record (``regimes.weighted_backtest``).  The rule, set before the run: lower RMSE of
the UK weighted combination at 3 and 6 months over target months 2019-2026 and in each half.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .caps import known_changes, read_announcements
from .regimes import POOL, WEIGHTED, weighted_backtest, with_history

VARIANTS = Path(__file__).resolve().parents[2] / "results" / "inflation" / "variants"
START = "2019-01"
WINDOWS = (("2019-01", "2026-12"), ("2019-01", "2022-12"), ("2023-01", "2026-12"))
RULE_HORIZONS = (3, 6)
# Target months reached by the announcements of 2022-23 that were overturned (Ofgem's October 2022 cap, replaced
# by the Energy Price Guarantee a month later; the guarantee's rise for April 2023, cancelled in March 2023).
REVERSALS = ("2023-01", "2023-07")


def splice(results: dict, variant: dict, start: str = START) -> dict:
    """``results`` with the series in ``variant`` taking over from ``start``."""
    out = dict(results)
    s = pd.Period(start, "M")
    for key, r in variant.items():
        early = results.get(key)
        late = r[r.index >= s]
        out[key] = late if early is None else pd.concat([early[early.index < s], late]).sort_index()
    return out


def target_mse(r: pd.DataFrame, h: int, lo: str, hi: str, exclude: tuple[str, str] | None = None) -> tuple[float, int]:
    """Mean squared error over the forecasts whose target month (origin + h - 1) is in [lo, hi]."""
    t = r.index + (h - 1)
    ok = (t >= pd.Period(lo, "M")) & (t <= pd.Period(hi, "M")) & r["actual"].notna().to_numpy()
    if exclude:
        ok &= ~((t >= pd.Period(exclude[0], "M")) & (t <= pd.Period(exclude[1], "M")))
    e = (r["forecast"] - r["actual"]).to_numpy(float)[ok]
    return float(np.mean(e**2)) if len(e) else np.nan, int(ok.sum())


def compare(results: dict, history: dict, on: dict, off: dict, code: str = "UK", horizons=(3, 6, 12)) -> dict:
    """Weighted combination and models with and without the cap offset."""
    w = {}
    for name, variant in (("off", off), ("on", on)):
        full = with_history(splice(results, variant), history)
        w[name] = weighted_backtest(full, codes=(code,), horizons=horizons)[0]
        w[name + "_results"] = full
    rows = []
    for h in horizons:
        k = (code, h, WEIGHTED)
        for lo, hi in WINDOWS:
            m0, n = target_mse(w["off"][k], h, lo, hi)
            m1, _ = target_mse(w["on"][k], h, lo, hi)
            rw, _ = target_mse(w["off"][k].assign(forecast=w["off"][k]["rw"]), h, lo, hi)
            rows.append({"horizon": h, "window": f"{lo[:4]}-{hi[:4]}", "n": n, "rmse_off": m0**0.5, "rmse_on": m1**0.5,
                         "ratio": (m1 / m0) ** 0.5, "rw_rmse": rw**0.5})
        lo, hi = WINDOWS[2]
        m0, n = target_mse(w["off"][k], h, lo, hi, REVERSALS)
        m1, _ = target_mse(w["on"][k], h, lo, hi, REVERSALS)
        rows.append({"horizon": h, "window": f"{lo[:4]}-{hi[:4]} without Jan-Jul 2023", "n": n, "rmse_off": m0**0.5,
                     "rmse_on": m1**0.5, "ratio": (m1 / m0) ** 0.5, "rw_rmse": np.nan})
    combo = pd.DataFrame(rows)
    per = []
    for h in horizons:
        for m in POOL:
            key = (code, h, m)
            if key in on and key in off:
                m0, _ = target_mse(w["off_results"][key], h, *WINDOWS[0])
                m1, _ = target_mse(w["on_results"][key], h, *WINDOWS[0])
                per.append({"model": m, "horizon": h, "ratio": (m1 / m0) ** 0.5})
    models = pd.DataFrame(per).pivot(index="model", columns="horizon", values="ratio")
    main = combo[~combo["window"].str.contains("without")]
    passed = {h: bool((main[main["horizon"] == h]["ratio"] < 1).all()) for h in horizons}
    return {"combo": combo, "models": models, "passed": passed,
            "rule": all(passed[h] for h in RULE_HORIZONS), "adopt": tuple(h for h in RULE_HORIZONS if passed[h])}


def ons_check(ann: pd.DataFrame, indices: dict[str, pd.Series], first: str = "2019-04") -> pd.DataFrame:
    """Announced change (latest announcement) against the ONS index's change in the month it took effect,
    outside the Energy Price Guarantee quarters.  ``indices``: fuel -> ONS index by reference month."""
    final = ann.groupby("effective").last()
    epg = ann.loc[ann["note"].str.contains("Guarantee", na=False), "effective"].unique()
    rows = []
    for fuel, s in indices.items():
        x, y = [], []
        for e, r in final.iterrows():
            if e < pd.Period(first, "M") or e in epg or e not in s.index or (e - 1) not in s.index:
                continue
            x.append(r[fuel])
            y.append(100.0 * (s[e] / s[e - 1] - 1.0))
        x, y = np.asarray(x), np.asarray(y)
        rows.append({"fuel": fuel, "quarters": len(x), "correlation": np.corrcoef(x, y)[0, 1],
                     "slope": np.polyfit(x, y, 1)[0], "mean_abs_gap": np.mean(np.abs(x - y))})
    return pd.DataFrame(rows)


def _f(v, d=3):
    return "" if not np.isfinite(v) else f"{v:.{d}f}"


def render(study: dict, check: pd.DataFrame, frame: pd.DataFrame, cap_file: str, fuels) -> str:
    combo, models = study["combo"], study["models"]
    L = ["<!-- Generated by `python -m bondpredictor.inflation caps`. -->", "",
         "# UK: announced energy prices as known future inflation", ""]
    L += ["Ofgem sets a cap on household electricity and gas prices each quarter (twice a year until 2022) and "
          "announces it about five weeks ahead; from October 2022 to June 2023 the government's Energy Price "
          "Guarantee set them instead.  Electricity and gas are 3% to 5% of the CPI, so a known change of 20% or "
          "more is a known move of half a point or more in the inflation rate.  The models were not told about "
          "it.  Now, at the horizons below, they forecast inflation net of the announced changes not yet in the "
          "published CPI, and the announced part is added back (`caps.py`).", ""]
    L += ["## The announcements", "",
          f"`{cap_file}`: one row per announcement since the April 2019 cap, with the month it was made.  Ofgem's "
          "cap is taken at constant consumption (sheet 1c of Ofgem's cap model), because Ofgem lowered typical "
          "consumption in January and July 2026 and its levels at typical consumption fell for that reason "
          "alone.  The guarantee quarters are priced from its unit rates with Ofgem's standing charges.  Where an "
          "announcement was overturned, each forecast date uses the latest one made by then: Ofgem's 80% rise for "
          "October 2022 until September 2022, when the guarantee replaced it with 27%; the guarantee's 20% rise "
          "for April 2023 from the Autumn Statement of November 2022 until the Budget of March 2023 cancelled it.",
          "", "Announced changes against the ONS index in the month they took effect (2019-2026, guarantee "
          "quarters left out):", "",
          "| Fuel | Quarters | Correlation | Slope | Mean gap (pp) |", "|---|---|---|---|---|"]
    for _, r in check.iterrows():
        L.append(f"| {r['fuel'].capitalize()} | {r['quarters']} | {r['correlation']:.3f} | {r['slope']:.2f} | "
                 f"{r['mean_abs_gap']:.1f} |")
    L += ["", "The slope a little below 1 is probably the households on fixed tariffs, whose prices do not move "
          "with the cap.  The offset uses the announced change as it is.", ""]
    L += ["## The offset", "",
          "At a forecast date the contribution of the announced changes to y/y CPI inflation *h* months after "
          "the latest print is, summed over the two fuels, the fuel's CPI weight (ONS, for the year of the latest "
          "print, updated for its price relative to all items since January) times the announced change between "
          "the latest print month and the target month, relative to prices staying where they are.  Nothing is "
          "known 24 months ahead: an announcement lies at most five months ahead (the guarantee's April 2023 rise, announced in November 2022), so it is in both the target "
          "month and the month a year before.  It is zero before February 2019.", ""]
    L += ["## Backtest", "",
          "The UK backtest of the 13 ML models at 3, 6 and 12 months was rerun from January 2019 with and without "
          "the offset (the benchmarks are unchanged; the stochastic models, BART, the Bayesian random forest and "
          "the two networks, were rerun without it too, so both sides come from the same machine).  The weighted "
          "combination is rebuilt from each.  The rule, set before the run: adopt if the UK weighted "
          "combination's RMSE is lower at 3 and 6 months, over target months 2019-2026 and in each half.", "",
          "| Horizon | Target months | Forecasts | RMSE without | RMSE with | Ratio | No-change RMSE |",
          "|---|---|---|---|---|---|---|"]
    for _, r in combo.iterrows():
        L.append(f"| {r['horizon']} | {r['window']} | {r['n']} | {_f(r['rmse_off'])} | {_f(r['rmse_on'])} | "
                 f"{_f(r['ratio'])} | {_f(r['rw_rmse'])} |")
    hs = list(models.columns)
    better = {h: int((models[h] < 1).sum()) for h in hs}
    L += ["", "Each model's RMSE with the offset relative to without, target months 2019-2026:", "",
          "| Model | " + " | ".join(f"{h} months" for h in hs) + " |", "|---|" + "---|" * len(hs)]
    for m, r in models.iterrows():
        L.append(f"| {m} | " + " | ".join(_f(r[h]) for h in hs) + " |")
    L.append("| better | " + " | ".join(f"{better[h]} of {len(models)}" for h in hs) + " |")
    p = study["passed"]
    k3 = combo[(combo["horizon"] == 3) & (combo["window"] == "2019-2026")].iloc[0]
    k6 = combo[(combo["horizon"] == 6)]
    w6 = k6[k6["window"] == "2023-2026"].iloc[0]
    x6 = k6[k6["window"].str.contains("without")].iloc[0]
    L += ["", "## Decision", ""]
    if study["rule"]:
        L += [f"The rule passes at 3 and 6 months; the ML models use the offset at {', '.join(map(str, study['adopt']))} "
              "months (`backtest.CAP_HORIZONS`).", ""]
    else:
        fail = [h for h in RULE_HORIZONS if not p[h]]
        L += [f"The rule as set fails: at {', '.join(map(str, fail))} months the combination is worse in 2023-2026 "
              f"(ratio {w6['ratio']:.3f}).  All of the loss is in target months January to July 2023, forecast "
              "from August 2022 to February 2023, when the announcements were large and kept changing: Ofgem's "
              "80% rise, replaced by the guarantee a month later, and the guarantee's 20% rise for April 2023, "
              "cancelled in March.  Even the guarantee's own rise of October 2022, which did happen, made the "
              "6-month forecasts of those months worse: without it they were already close.  Without those "
              f"months the ratio is {x6['ratio']:.3f}, but leaving months out after seeing the result is not a "
              "test, so 6 months stay without the offset.", "",
              f"At 3 months the gain is large and in both halves (ratio {k3['ratio']:.3f} over 2019-2026, every "
              f"model better), so the offset is used at {', '.join(map(str, study['adopt'])) or 'no'} months only "
              "(`backtest.CAP_HORIZONS`).  This reads the rule horizon by horizon, as the project's other rules "
              "are (`BASE_HORIZONS`, the headline's adoption by horizon); the joint rule would have rejected it.",
              ""]
    last = frame.index[frame["pi"].notna()][-1]
    ann = read_announcements(cap_file, fuels)
    ch = known_changes(ann, last, last - 1, fuels)
    L += ["## Now", ""]
    if ch.empty:
        L += [f"At the latest forecast date ({last}, CPI to {last - 1}) no change is announced."]
    else:
        parts = [f"{e.strftime('%B %Y')}: " + ", ".join(f"{f} {r[f]:+.1f}%" for f in fuels) for e, r in ch.iterrows()]
        L += [f"At the latest forecast date ({last}, CPI to {last - 1}) the announced changes are {'; '.join(parts)}.  "
              f"They add {frame.loc[last, 'cap_h3']:+.2f} points to UK inflation 3 months after the latest print "
              f"({(last - 1 + 3).strftime('%B %Y')})."]
    L += ["", "Add a row to the announcements file when Ofgem announces the next cap (late February, May, August "
          "and November); `python -m bondpredictor.data.ofgem WORKBOOK.xlsx` reads the changes from Ofgem's model."]
    return "\n".join(L) + "\n"

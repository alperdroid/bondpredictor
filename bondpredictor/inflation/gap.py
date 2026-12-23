"""Closing the 12-month gap with the published models (US).

On the published papers' own windows the US 12-month headline (the sum of 12 monthly forecasts, the median of the
13 models) scores 0.82 of the no-change error over origins 2001-2015 (Medeiros, Vasconcelos, Veiga and Zilberman
2021, whose random forest scores 0.74) and 0.82 over 2003-2014 (Goulet Coulombe 2024, macroeconomic random forest
0.74); docs/inflation_literature.md.

Diagnosis (23 December 2026, before this test).  Over origins 2001-2015 the forecasts made from mid-2007 to
mid-2009 carry the gap: 36% of the no-change forecast's squared error comes from the 2008 origins alone, against
26% for the UCSV trend and for the combination the headline replaced.  Without the origins July 2007 to June 2009
the headline scores 0.80, the UCSV 0.78.  From the oil spike of 2008 the monthly models carried the fast monthly
rises forward (about 4.5% forecast for 2009 from May to July 2008; 2009 came in at -0.7% to -1.5%).  Since 2020
the headline (0.79) is well ahead of the UCSV (1.02).

Candidates, each built from backtests already on disk (no new model runs):

* ``gap:nowcast``: the month under way from the fuel-price nowcast.  The first of the 12 monthly forecasts (the
  month after the latest print, not yet published) is replaced by the nowcast of the next print
  (``pilot.nowcast``, weekly pump prices and crude oil), as in the combination; the other 11 stay.
* ``gap:ucsv``: half the headline, half the UCSV trend (shrinking the monthly models towards a smooth trend).
* ``gap:thirds``: a third each of the headline, the combination it replaced (nowcast, bottom-up and survey-anchored
  models) and the UCSV trend.
* ``gap:trees``: the median of the tree models' sums of monthly forecasts only (random forest, gradient boosting,
  macroeconomic random forest, BART), whose forecasts stay within the range of past outcomes.  Their scores on
  Medeiros et al.'s window were seen before this rule (random forest 0.778; docs/inflation_accumulated.md).

Rule fixed before scoring (23 December 2026).  US, 12 months, relative RMSE against no change on the origins where
every candidate and the headline have a forecast and the outcome is known.  The candidate with the lowest score over
origins 2000-2026 replaces the headline if it scores lower than the headline over 2000-2026, in each half (origins
to 2012 and from 2013), and over origins 2020-2026.  Otherwise the headline stays.  Reported, not part of the rule:
the published papers' windows (origins 2001-2015 and 2003-2014), a Diebold-Mariano test against the headline, and
each candidate at the latest origin.

Outcome (23 December 2026): the rule fails and the headline stays.  The best candidate over 2000-2026, the month
under way from the nowcast (0.805 against 0.811), is better to 2012 (0.776 against 0.795) but not from 2013 (0.832
against 0.827) nor over 2020-2026 (0.794 against 0.787); Diebold-Mariano p = 0.42.  Shrinking towards the UCSV trend
closes about half the gap on the papers' windows (0.77 against 0.82 for half UCSV or a third each) but costs the
years since 2020 (0.87 to 0.90 against 0.79): the papers' windows reward a smooth forecast, the years since 2020 do
not.  docs/inflation_gap.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .accumulated import KEY as CURRENT
from .accumulated import accumulate, monthly_change

CODE, H = "US", 12
TREES = ("rf", "lgbm", "mrf", "bart")
CANDIDATES = {
    "gap:nowcast": "Month under way from the fuel-price nowcast, 11 monthly forecasts",
    "gap:ucsv": "Half the headline, half the UCSV trend",
    "gap:thirds": "A third each: headline, the combination it replaced, UCSV",
    "gap:trees": "Tree models' sums of monthly forecasts, median",
}
LABELS = {CURRENT: "Headline: sum of 12 monthly forecasts, median of 13 models", "ens:combined": "Combination it replaced",
          "ucsv": "UCSV trend", **CANDIDATES}
RULE_WINDOWS = {"2000-2026": ("2000-01", None), "to 2012": ("2000-01", "2012-12"), "from 2013": ("2013-01", None),
                "2020-2026": ("2020-01", None)}
PAPER_WINDOWS = {"Medeiros et al. 2001-2015": ("2001-01", "2015-12"), "Goulet Coulombe 2003-2014": ("2003-01", "2014-12")}
PUBLISHED = 0.74  # the best published figure on both papers' windows


def _median(series: dict) -> pd.Series:
    F = pd.DataFrame(series)
    return F.median(axis=1).where(F.notna().all(axis=1))


def build(acc_res: dict, full: dict, frame: pd.DataFrame, now: pd.Series) -> dict[str, pd.DataFrame]:
    """Backtest series (forecast, actual, rw by origin) of the headline, its references and the candidates.

    ``acc_res``: the monthly backtests (``output/inflation/accumulated.pkl``); ``full``: model -> backtest frame
    for the US at 12 months (``report.collect``, with the combination); ``now``: the nowcast of the change in the
    y/y rate at the next print, by origin (``pilot.nowcast``).
    """
    from .scenario import MODELS

    sums = {m: accumulate(acc_res, frame, CODE, H, m)["forecast"] for m in MODELS}
    sa = monthly_change(frame)
    first = {}  # the month under way: replace (forecast sa[k+1] - sa[k-11]) by the nowcast of pi[k+1] - pi[k]
    for m in MODELS:
        p = acc_res.get((CODE, 1, m))
        if p is None or p.empty:
            continue
        step = (p["forecast"] - p["rw"]).reindex(sums[m].index)
        first[m] = sums[m] - (step - sa.shift(11).reindex(sums[m].index)) + now.reindex(sums[m].index)
    head = _median(sums)
    idx = head.index
    ucsv, comb = (full[m]["forecast"].reindex(idx) if m in full else pd.Series(np.nan, index=idx)
                  for m in ("ucsv", "ens:combined"))
    fc = {CURRENT: head, "ens:combined": comb, "ucsv": ucsv,
          "gap:nowcast": _median(first) if len(first) == len(MODELS) else pd.Series(np.nan, index=idx),
          "gap:ucsv": 0.5 * head + 0.5 * ucsv,
          "gap:thirds": (head + comb + ucsv) / 3.0,
          "gap:trees": _median({m: sums[m] for m in TREES})}
    actual, rw = frame[f"tgt{H}"].reindex(idx), frame["pi"].reindex(idx)
    return {m: pd.DataFrame({"forecast": f.reindex(idx), "actual": actual, "rw": rw}) for m, f in fc.items()}


def _window(index: pd.PeriodIndex, lo: str, hi: str | None) -> np.ndarray:
    ok = index >= pd.Period(lo, "M")
    return ok & (index <= pd.Period(hi, "M")) if hi else ok


def score(series: dict[str, pd.DataFrame], windows: dict) -> pd.DataFrame:
    """Relative RMSE against no change by window, on the origins where every series has a forecast and outcome."""
    F = pd.DataFrame({m: r["forecast"] for m, r in series.items()})
    any_r = next(iter(series.values()))
    y, rw = any_r["actual"], any_r["rw"]
    ok_all = F.notna().all(axis=1) & y.notna() & rw.notna()
    rows = []
    for name, (lo, hi) in windows.items():
        ok = ok_all & _window(F.index, lo, hi)
        base = np.sqrt(((rw[ok] - y[ok]) ** 2).mean())
        for m in F:
            rows.append({"window": name, "model": m, "rel": float(np.sqrt(((F.loc[ok, m] - y[ok]) ** 2).mean()) / base),
                         "n": int(ok.sum()), "from": str(F.index[ok].min()), "to": str(F.index[ok].max())})
    return pd.DataFrame(rows)


def dm_against_headline(series: dict[str, pd.DataFrame], lo: str = "2000-01") -> pd.DataFrame:
    """Diebold-Mariano (Newey-West, h-1 lags) of each candidate against the headline; negative t: the candidate is better."""
    from .surveys import _nw_t

    F = pd.DataFrame({m: r["forecast"] for m, r in series.items()})
    y = next(iter(series.values()))["actual"]
    ok = F.notna().all(axis=1) & y.notna() & _window(F.index, lo, None)
    out = []
    for m in CANDIDATES:
        d = ((y[ok] - F.loc[ok, m]) ** 2 - (y[ok] - F.loc[ok, CURRENT]) ** 2).to_numpy()
        t, p = _nw_t(d, H - 1)
        out.append({"model": m, "dm_t": t, "dm_p": p})
    return pd.DataFrame(out)


def decide(table: pd.DataFrame) -> dict:
    """The rule: the best candidate over 2000-2026 must beat the headline there, in each half and over 2020-2026."""
    t = table.pivot(index="model", columns="window", values="rel")
    best = min(CANDIDATES, key=lambda m: t.loc[m, "2000-2026"])
    checks = {w: bool(t.loc[best, w] < t.loc[CURRENT, w]) for w in RULE_WINDOWS}
    return {"best": best, "checks": checks, "adopt": all(checks.values())}


def render(table: pd.DataFrame, papers: pd.DataFrame, dm: pd.DataFrame, verdict: dict, latest: dict) -> str:
    def grid(t, windows):
        p = t.pivot(index="model", columns="window", values="rel").reindex(list(LABELS))[list(windows)]
        n = t.groupby("window")["n"].first()
        head = "| | " + " | ".join(f"{w} (n={n[w]})" for w in windows) + " |"
        lines = [head, "|---|" + "---|" * len(windows)]
        for m, r in p.iterrows():
            lines.append(f"| {LABELS[m]} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
        return lines

    best, checks = verdict["best"], verdict["checks"]
    L = ["# Closing the 12-month gap with the published models (US)", "",
         ("Design, diagnosis and rule: `bondpredictor/inflation/gap.py` (fixed before scoring, 23 December 2026).  "
          "Relative RMSE against the no-change forecast of the y/y rate 12 months on; windows by forecast origin."), "",
         "## Decision", "",
         f"* Best candidate over 2000-2026: **{LABELS[best]}**.",
         "* Against the headline: " + ", ".join(f"{w} {'better' if ok else 'not better'}" for w, ok in checks.items()) + ".",
         f"* **{'The rule passes: it becomes the US headline at 12 months.' if verdict['adopt'] else 'The rule fails: the headline stays.'}**",
         "", "## Rule windows", "", *grid(table, RULE_WINDOWS), "",
         f"## The published papers' windows (best published: {PUBLISHED:.2f})", "", *grid(papers, PAPER_WINDOWS), "",
         "## Diebold-Mariano against the headline (origins 2000-2026)", "",
         "| candidate | t | p |", "|---|---|---|"]
    L += [f"| {LABELS[r.model]} | {r.dm_t:+.2f} | {r.dm_p:.3f} |" for r in dm.itertuples()]
    if latest:
        L += ["", f"## Latest origin ({latest.get('origin', '')}, target {latest.get('target', '')})", "",
              "| | forecast |", "|---|---|"]
        L += [f"| {LABELS[m]} | {v:.2f}% |" for m, v in latest.items() if m in LABELS]
    return "\n".join(L) + "\n"

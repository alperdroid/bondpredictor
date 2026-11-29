"""Announced changes in regulated prices as known future inflation (the UK energy price cap).

Ofgem announces household electricity and gas prices about five weeks before they take effect (and the
government's Energy Price Guarantee replaced them from October 2022 to June 2023).  At a forecast origin
the announced changes not yet in the published CPI are known, so the models forecast the change in
inflation net of them.  ``cap_h{h}`` is their contribution to y/y inflation ``h`` months after the latest
print, relative to the fuel prices staying where they are (pp):

    100 * sum over fuels of  share * (rel(T) / rel(T - 12) - 1)

where ``T`` is the target month, ``rel(t)`` the product of the announced changes effective after the
latest print month and up to ``t``, and ``share`` the fuel's CPI weight (ONS, parts per 1000, for the year
of the latest print) updated for its price relative to all items since January.  Changes published by
the origin count, and for each effective month only the latest announcement made by then.  Zero where
nothing is announced, which is every origin before February 2019.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def read_announcements(path: str | Path, fuels=None) -> pd.DataFrame:
    """The announcements file: ``effective``, ``announced`` (monthly periods) and a % change per fuel."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    df = pd.read_csv(p, comment="#", dtype={"effective": str, "announced": str})
    df["effective"] = pd.PeriodIndex(df["effective"], freq="M")
    df["announced"] = pd.PeriodIndex(df["announced"], freq="M")
    if (df["announced"] > df["effective"]).any():
        raise ValueError(f"{p}: an announcement after its effective month")
    if fuels is not None:
        missing = [f for f in fuels if f not in df]
        if missing:
            raise ValueError(f"{p}: no column for {', '.join(missing)}")
    return df.sort_values(["effective", "announced"]).reset_index(drop=True)


def known_changes(ann: pd.DataFrame, origin: pd.Period, after: pd.Period, fuels) -> pd.DataFrame:
    """Changes effective after month ``after`` as known at ``origin``: the latest announcement per effective month."""
    seen = ann[(ann["announced"] <= origin) & (ann["effective"] > after)]
    return seen.groupby("effective")[list(fuels)].last()


def fuel_shares(index: pd.PeriodIndex, caps: dict, cpi: pd.Series, cpi_lag: int = 1) -> pd.DataFrame:
    """Each fuel's share of the CPI at each origin (decimal): its weight for the year of the latest print,
    times its price relative to all items since that January.  ``caps``: fuel -> (index, weight by year);
    the indices and ``cpi`` are on the known-at grid."""
    out = {}
    cpi = cpi.reindex(index)
    for fuel, (s, w) in caps.items():
        s = s.reindex(index)
        vals = np.full(len(index), np.nan)
        for i, k in enumerate(index):
            m = k - cpi_lag
            jan = pd.Period(f"{m.year}-01", "M") + cpi_lag  # row at which January's print is known
            wt = w.get(m.year, np.nan)
            if not np.isfinite(wt):  # weights not (yet) published for that year: the latest earlier one
                earlier = w[w.index < m.year].dropna()
                wt = earlier.iloc[-1] if len(earlier) else np.nan
            rel = 1.0
            if jan in s.index and jan in cpi.index:
                r = (s[k] / s[jan]) / (cpi[k] / cpi[jan])
                rel = r if np.isfinite(r) else 1.0
            vals[i] = wt / 1000.0 * rel
        out[fuel] = vals
    return pd.DataFrame(out, index=index)


def cap_column(index: pd.PeriodIndex, ann: pd.DataFrame, shares: pd.DataFrame, h: int, cpi_lag: int = 1) -> pd.Series:
    """Known contribution of announced price changes to y/y inflation ``h`` months after the latest print (pp)."""
    fuels = list(shares.columns)
    out = np.zeros(len(index))
    first = ann["announced"].min()
    for i, k in enumerate(index):
        if k < first:
            continue
        m = k - cpi_lag
        T = m + h
        ch = known_changes(ann, k, m, fuels)
        if ch.empty:
            continue
        g = 1.0 + ch / 100.0
        total = 0.0
        for f in fuels:
            rel_t = float(g.loc[g.index <= T, f].prod())
            rel_y = float(g.loc[g.index <= T - 12, f].prod())
            sh = shares[f].iloc[i]
            if np.isfinite(sh):
                total += sh * (rel_t / rel_y - 1.0)
        out[i] = 100.0 * total
    return pd.Series(out, index=index, name=f"cap_h{h}")


def cap_columns(index: pd.PeriodIndex, cap_file: str, caps: dict, cpi: pd.Series, horizons, cpi_lag: int = 1) -> pd.DataFrame:
    """``cap_h{h}`` for every horizon (target offsets, not features)."""
    ann = read_announcements(cap_file, caps)
    shares = fuel_shares(index, caps, cpi, cpi_lag)
    return pd.concat([cap_column(index, ann, shares, h, cpi_lag) for h in horizons], axis=1)

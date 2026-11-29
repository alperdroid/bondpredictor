"""National consumer prices of the largest euro-area economies, with their flash estimates.

Germany, France, Italy and Spain publish a flash estimate of their HICP at the end of the month it
refers to, a few days before Eurostat's euro-area flash and about two and a half weeks before the
final figures.  Eurostat's final national HICPs (``prc_hicp_minr``) give the history; a flash for a
later month can be added by hand to ``data/manual/ea_flash.csv`` (columns ``month``, ``country``,
``yoy``: the flash year-on-year rate in percent, as published), and is used until Eurostat has the
final figure for that month.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .download import Downloader

FLASH_FILE = Path("data/manual/ea_flash.csv")
HICP = "prc_hicp_minr?geo={geo}&unit=I15&coicop18=TOTAL"


def read_flash(path: Path = FLASH_FILE) -> pd.DataFrame:
    """The hand-entered flash estimates: one row per month and country (empty without the file)."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["month", "country", "yoy"])
    t = pd.read_csv(path, comment="#", dtype={"month": str, "country": str})
    t["month"] = pd.PeriodIndex(t["month"], freq="M")
    t["country"] = t["country"].str.strip().str.upper()
    return t.dropna(subset=["yoy"])


def extend_with_flash(index: pd.Series, flash: pd.DataFrame, country: str) -> pd.Series:
    """The index by reference month, with each flash after its last month turned into an index level."""
    s = index.dropna().sort_index()
    rows = flash[flash["country"] == country].sort_values("month")
    for _, r in rows.iterrows():
        m = r["month"]
        if m in s.index or (m - 12) not in s.index or m != s.index.max() + 1:
            continue  # the final figure is out, the base month is missing, or there is a gap
        s.loc[m] = float(s.loc[m - 12]) * (1.0 + float(r["yoy"]) / 100.0)
    return s.sort_index()


def fetch_flash(dl: Downloader, key: str, path: Path = FLASH_FILE) -> pd.Series:
    """``key``: a country code (DE, FR, IT, ES).  Eurostat's HICP index, extended by any flash in ``path``."""
    from .eurostat import fetch_eurostat

    raw = fetch_eurostat(dl, HICP.format(geo=key)).astype(float)
    s = raw.copy()
    s.index = pd.PeriodIndex(s.index, freq="M")
    out = extend_with_flash(s, read_flash(path), key)
    out.index = out.index.to_timestamp()  # as the other loaders return it
    return out.replace([np.inf, -np.inf], np.nan).rename(raw.name)

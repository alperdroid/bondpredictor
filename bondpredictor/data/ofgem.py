"""Ofgem's energy price cap: changes in household electricity and gas prices, from Ofgem's cap model.

Ofgem publishes, with each quarterly announcement, a workbook of the cap levels ("Energy price cap
levels" / "Default tariff cap level", www.ofgem.gov.uk).  Its sheet "1c Consumption adjusted levels"
gives the level for every period since 2017 at one annual consumption (the latest typical values), so
the change from one period to the next is a price change.  The levels at typical consumption in the
other sheets are not: Ofgem lowered typical consumption in January and July 2026.

``python -m bondpredictor.data.ofgem WORKBOOK.xlsx`` prints the changes as rows of
``data/manual/uk_energy_cap.csv`` (single-rate electricity and gas, direct debit, GB average).  The
Energy Price Guarantee quarters (October 2022 to June 2023) are not in the workbook and are entered by
hand.  Needs openpyxl (the ``excel`` extra).
"""

from __future__ import annotations

import sys

import pandas as pd

SHEET = "1c"
FUELS = {"electricity": "Electricity: Single", "gas": "Gas"}
_MONTHS = {"Jan": 1, "Apr": 4, "Jul": 7, "Oct": 10}


def _start(label: str) -> pd.Period:
    """First month of a cap period, e.g. 'Oct 2022 - Dec 2022' -> 2022-10."""
    mon, year = label.split()[:2]
    return pd.Period(f"{year}-{_MONTHS[mon[:3]]:02d}", "M")


def cap_levels(path: str) -> pd.DataFrame:
    """Cap at constant consumption, £ a year excluding VAT: one row per period start, a column per fuel."""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = [list(r) for r in wb[next(n for n in wb.sheetnames if n.startswith(SHEET))].iter_rows(values_only=True)]

    def is_block(c, prefix):
        return isinstance(c, str) and (c.strip() == prefix if prefix == "Gas" else c.startswith(prefix))

    # The first table ("Other Payment Method", i.e. direct debit) with a block for each fuel.
    rb = next(i for i, r in enumerate(rows) if all(any(is_block(c, p) for c in r) for p in FUELS.values()))
    starts = sorted(j for j, c in enumerate(rows[rb]) if isinstance(c, str) and c.strip())
    out = {}
    for fuel, prefix in FUELS.items():
        j0 = next(j for j in starts if is_block(rows[rb][j], prefix))
        j1 = next((j for j in starts if j > j0), j0 + 60)
        rh = next(i for i in range(rb + 1, rb + 80) if j0 < len(rows[i]) and rows[i][j0] == "Typical consumption")
        rt = next(i for i in range(rh + 1, rh + 30)
                  if j0 < len(rows[i]) and isinstance(rows[i][j0], str) and rows[i][j0].startswith("Total"))
        out[fuel] = {_start(rows[rh][j]): float(rows[rt][j]) for j in range(j0 + 1, j1)
                     if j < len(rows[rh]) and isinstance(rows[rh][j], str) and "20" in rows[rh][j]
                     and isinstance(rows[rt][j], (int, float))}
    return pd.DataFrame(out).sort_index()


def cap_changes(path: str, since: str = "2019-04") -> pd.DataFrame:
    """% change of each fuel's cap from the previous period, from ``since``; announced two months before."""
    lv = cap_levels(path)
    ch = (100.0 * (lv / lv.shift(1) - 1.0)).round(1).loc[pd.Period(since, "M"):]
    ch.insert(0, "announced", [p - 2 for p in ch.index])
    ch.index.name = "effective"
    return ch


if __name__ == "__main__":
    for eff, r in cap_changes(sys.argv[1]).iterrows():
        print(f"{eff},{r['announced']},{r['electricity']:.1f},{r['gas']:.1f},Ofgem cap")

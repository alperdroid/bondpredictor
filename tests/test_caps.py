"""Announced energy price changes (UK price cap) as known future inflation."""

import numpy as np
import pandas as pd
import pytest

from bondpredictor.inflation import config as cfg
from bondpredictor.inflation.backtest import Spec, target_offset
from bondpredictor.inflation.caps import (
    cap_column,
    fuel_shares,
    known_changes,
    read_announcements,
)

IDX = pd.period_range("2019-01", "2022-12", freq="M")


def _write(tmp_path, rows):
    p = tmp_path / "cap.csv"
    p.write_text("# comment\neffective,announced,electricity,note\n" + "\n".join(rows) + "\n")
    return p


def _flat_shares(weight=100.0):
    """One fuel at a constant price relative to all items: its share is the weight."""
    s = pd.Series(100.0, index=IDX)
    caps = {"electricity": (s, pd.Series({y: weight for y in range(2018, 2023)}))}
    return fuel_shares(IDX, caps, pd.Series(100.0, index=IDX))


def test_timing_and_supersession(tmp_path):
    ann = read_announcements(_write(tmp_path, ["2020-04,2020-02,10,cap", "2020-04,2020-03,-5,revised"]), ["electricity"])
    sh = _flat_shares()
    h3, h12, h24 = (cap_column(IDX, ann, sh, h) for h in (3, 12, 24))
    p = lambda s: pd.Period(s, "M")
    assert h3[p("2020-01")] == 0.0  # not yet announced
    assert h3[p("2020-02")] == pytest.approx(1.0)  # print for January, target April: 10% of a 10% share
    assert h12[p("2020-02")] == pytest.approx(1.0)
    assert h24[p("2020-02")] == 0.0  # in both the target month and the year before it
    assert h3[p("2020-03")] == pytest.approx(-0.5)  # the later announcement replaces the first
    assert h3[p("2020-04")] == pytest.approx(-0.5)  # print for March: April's change still to come
    assert h3[p("2020-05")] == 0.0  # April is in the published CPI
    assert cap_column(IDX, ann, sh, 1)[p("2020-02")] == 0.0  # target February: before the change


def test_two_years_ahead(tmp_path):
    ann = read_announcements(_write(tmp_path, ["2021-06,2020-02,10,far ahead"]), ["electricity"])
    sh = _flat_shares()
    k = pd.Period("2020-02", "M")
    assert cap_column(IDX, ann, sh, 12)[k] == 0.0  # target January 2021
    assert cap_column(IDX, ann, sh, 24)[k] == pytest.approx(1.0)  # January 2022 on January 2021


def test_known_changes_keeps_latest_announcement(tmp_path):
    ann = read_announcements(_write(tmp_path, ["2020-04,2020-02,10,a", "2020-04,2020-03,-5,b", "2020-07,2020-05,3,c"]))
    ch = known_changes(ann, pd.Period("2020-05", "M"), pd.Period("2020-03", "M"), ["electricity"])
    assert ch["electricity"].to_dict() == {pd.Period("2020-04", "M"): -5.0, pd.Period("2020-07", "M"): 3.0}


def test_share_is_price_updated_from_january():
    s = pd.Series(100.0, index=IDX)
    s[s.index >= pd.Period("2020-06", "M")] = 150.0  # the fuel's price rises by half in May (print known in June)
    caps = {"electricity": (s, pd.Series({2019: 20.0, 2020: 20.0, 2021: 30.0}))}
    sh = fuel_shares(IDX, caps, pd.Series(100.0, index=IDX))["electricity"]
    assert sh[pd.Period("2020-03", "M")] == pytest.approx(0.020)
    assert sh[pd.Period("2020-07", "M")] == pytest.approx(0.030)  # 20/1000 times 1.5
    assert sh[pd.Period("2021-03", "M")] == pytest.approx(0.030)  # new year's weight, price back on January's
    assert sh[pd.Period("2022-03", "M")] == pytest.approx(0.030)  # weight not yet published: the latest one


def test_announcement_after_effective_month_rejected(tmp_path):
    with pytest.raises(ValueError, match="after its effective month"):
        read_announcements(_write(tmp_path, ["2020-04,2020-05,10,late"]))


def test_target_offset_adds_cap_when_asked():
    frame = pd.DataFrame({"cap_h3": [1.0, np.nan], "anchor_h3": [0.5, 0.5]}, index=IDX[:2])
    X = pd.DataFrame({"mech": [0.2, 0.2]}, index=IDX[:2])
    assert list(target_offset(Spec("x", "ridge"), X, frame, 3)) == [0.0, 0.0]
    assert list(target_offset(Spec("x", "ridge", cap_horizons=(3,)), X, frame, 3)) == [1.0, 0.0]
    assert list(target_offset(Spec("x", "ridge", cap_horizons=(3,), base_horizons=(3,)), X, frame, 3)) == [1.2, 0.2]
    assert list(target_offset(Spec("x", "ridge", cap_horizons=(6,)), X, frame, 3)) == [0.0, 0.0]


def test_model_zoo_cap_horizons():
    from bondpredictor.inflation.backtest import CAP_HORIZONS, model_zoo

    zoo = {s.name: s for s in model_zoo(1)}
    assert all(zoo[b].cap_horizons == () for b in ("rw", "ucsv", "ar"))
    assert zoo["ridge"].cap_horizons == CAP_HORIZONS == (3,)


def test_uk_announcements_file():
    ann = read_announcements(cfg.UK.cap_file, [f.name for f in cfg.UK.cap_fuels])
    assert ann["announced"].min() == pd.Period("2019-02", "M")
    # The Energy Price Guarantee replaced Ofgem's October 2022 cap a month after it was announced.
    oct22 = known_changes(ann, pd.Period("2022-09", "M"), pd.Period("2022-08", "M"), ["electricity", "gas"])
    assert oct22.loc[pd.Period("2022-10", "M"), "gas"] < known_changes(
        ann, pd.Period("2022-08", "M"), pd.Period("2022-07", "M"), ["gas"]).loc[pd.Period("2022-10", "M"), "gas"]


def test_ons_csv_annual_rows():
    from bondpredictor.data.ons import parse_ons_csv

    s = parse_ons_csv('"Title","CPI WEIGHTS 04.5.1 Electricity"\n"CDID","CJXA"\n"2024","23.3"\n"2025","19.1"\n')
    assert list(s.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")]
    assert s.iloc[-1] == pytest.approx(19.1)


def test_study_splice_and_target_window():
    from bondpredictor.inflation.cap_study import splice, target_mse

    idx = pd.period_range("2018-10", "2019-06", freq="M")
    base = {("UK", 3, "ridge"): pd.DataFrame({"forecast": 1.0, "actual": 0.0, "rw": 0.0}, index=idx)}
    late = pd.DataFrame({"forecast": 2.0, "actual": 0.0, "rw": 0.0}, index=idx[3:])
    out = splice(base, {("UK", 3, "ridge"): late}, "2019-01")[("UK", 3, "ridge")]
    assert list(out["forecast"]) == [1.0] * 3 + [2.0] * 6
    # Target month = origin + 2 at 3 months: origins 2018-11 and 2018-12 target January and February 2019.
    mse, n = target_mse(out, 3, "2019-01", "2019-02")
    assert n == 2 and mse == pytest.approx(1.0)
    mse, n = target_mse(out, 3, "2019-01", "2019-12", exclude=("2019-01", "2019-02"))
    assert n == 6 and mse == pytest.approx(4.0)  # origins 2019-01 to 2019-06

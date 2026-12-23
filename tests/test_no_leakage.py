"""Reconstruit des lignes comme si on était au jour J : elles doivent être identiques à celles du panel."""
import numpy as np
import pandas as pd
import pytest

from sofr_lab import sources
from sofr_lab.calendar import BDAY
from sofr_lab.panel import FEATURES, build_panel, h41_available

RAW = sources.load_raw()
FULL = build_panel(RAW)
DAYS = ["2019-09-17", "2020-03-16", "2022-06-16", "2023-08-31", "2024-09-30", "2025-10-30", "2025-12-31", "2026-06-15", "2026-12-10",
        "2023-05-22", "2024-11-29", "2025-11-28"]


def as_known_on(day):
    J, d = pd.Timestamp(day), {k: v.copy() for k, v in RAW.items()}
    dt = lambda s: pd.to_datetime(s, errors="coerce")
    d["nyfed_rates"] = d["nyfed_rates"][dt(d["nyfed_rates"].date) < J]
    d["nyfed_repo_ops"] = d["nyfed_repo_ops"][dt(d["nyfed_repo_ops"].op) <= J]
    d["treasury_tga"] = d["treasury_tga"][dt(d["treasury_tga"].date) <= J - 2 * BDAY]
    f, t = d["fred"], dt(d["fred"].date)
    weekly, policy = f.id.isin(["WRESBAL", "WALCL", "WLRRAL", "WTREGEN", "TREAST"]), f.id.isin(["IORB", "IOER", "DFEDTARU", "DFEDTARL"])
    ok = np.where(policy, t <= J, t <= J - 2 * BDAY)
    ok[weekly] = h41_available(pd.DatetimeIndex(t[weekly])) <= J
    d["fred"] = f[ok]
    for k in ("treasury_auctions", "treasurydirect_recent"):
        d[k] = d[k][dt(d[k].announcemt_date) < J]
    return d


@pytest.mark.parametrize("day", DAYS)
def test_row_only_uses_information_available_that_day(day):
    row, ref = build_panel(as_known_on(day)).loc[day], FULL.loc[day]
    assert np.isnan(row["sofr"])
    bad = [c for c in FEATURES + ["anchor"] if not np.isclose(row[c], ref[c], equal_nan=True, atol=1e-6)]
    assert not bad, {c: (row[c], ref[c]) for c in bad}


def test_calendar_matches_actual_fixings():
    actual = FULL.index[:-1]
    assert list(pd.date_range(actual[0], actual[-1], freq=BDAY)) == list(actual)


def test_fed_decision_is_read_from_repo_facility_when_fred_is_late():
    J, d = pd.Timestamp("2026-12-10"), as_known_on("2026-12-10")
    f = d["fred"]
    d["fred"] = f[~(f.id.eq("IORB") & (pd.to_datetime(f.date) >= J))]
    row = build_panel(d).loc[J]
    assert np.isclose(row["d_iorb"], 25) and np.isclose(row["anchor"], FULL.loc[J, "anchor"])

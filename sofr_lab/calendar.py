"""Calendrier : jours fériés du marché monétaire US et réunions FOMC."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USColumbusDay, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay, USThanksgivingDay,
                                    sunday_to_monday, nearest_workday)
from pandas.tseries.offsets import CustomBusinessDay


class SOFRCalendar(AbstractHolidayCalendar):
    """Jours sans fixing SOFR (calendrier SIFMA, Vendredi saint inclus)."""
    rules = [Holiday("NewYear", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
             Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USColumbusDay,
             Holiday("Veterans", month=11, day=11, observance=sunday_to_monday), USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


HOLIDAYS = SOFRCalendar().holidays("2015-01-01", "2035-12-31").union(
    pd.DatetimeIndex(["2018-12-05"]))  # deuil national
BDAY = CustomBusinessDay(holidays=HOLIDAYS)


def next_fixing_date(day) -> pd.Timestamp:
    return pd.Timestamp(day).normalize() + BDAY


# Jour de décision (dernier jour de réunion). 2021-2027 : federalreserve.gov/monetarypolicy/fomccalendars.htm.
FOMC = pd.DatetimeIndex("""2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-03-15 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28 2027-09-15 2027-10-27 2027-11-17""".split())


def calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Tout est connu à l'avance : aucune information future."""
    f = pd.DataFrame(index=idx)
    nxt = pd.DatetimeIndex([d + BDAY for d in idx])
    prv = pd.DatetimeIndex([d - BDAY for d in idx])
    period_ends = {p: np.asarray(nxt.to_period(p) != idx.to_period(p)) for p in ("M", "Q", "Y")}
    f["month_end"], f["quarter_end"], f["year_end"] = (period_ends[p].astype(int) for p in ("M", "Q", "Y"))
    f["month_start"] = np.asarray(prv.to_period("M") != idx.to_period("M")).astype(int)
    f["quarter_start"] = np.asarray(prv.to_period("Q") != idx.to_period("Q")).astype(int)
    f["year_start"] = np.asarray(prv.to_period("Y") != idx.to_period("Y")).astype(int)
    me = pd.DatetimeIndex([pd.Timestamp(d) + pd.offsets.MonthEnd(0) for d in idx]) + pd.Timedelta(days=1)
    ms = idx.to_period("M").start_time
    hol = HOLIDAYS.values.astype("datetime64[D]")
    d = idx.values.astype("datetime64[D]")
    f["bdays_to_month_end"] = np.busday_count(d, me.values.astype("datetime64[D]"), holidays=hol) - 1
    f["bday_of_month"] = np.busday_count(ms.values.astype("datetime64[D]"), d, holidays=hol) + 1
    mid = pd.DatetimeIndex([pd.Timestamp(x.year, x.month, 15) for x in idx])
    mid = pd.DatetimeIndex([m if (m.weekday() < 5 and m not in HOLIDAYS) else m + BDAY for m in mid])
    f["mid_month_settle"] = (idx == mid).astype(int)
    f["weekday"] = idx.dayofweek
    f["days_since_prev"] = (idx - prv).days
    f["days_to_next"] = (nxt - idx).days
    f["month"] = idx.month
    f["tax_date"] = [int((x.month, x.day) in {(4, 15), (4, 16), (4, 17), (4, 18), (6, 15), (6, 16), (6, 17), (9, 15),
                                             (9, 16), (9, 17), (12, 15), (12, 16), (12, 17), (1, 15), (1, 16)}) for x in idx]
    pos = FOMC.searchsorted(idx, side="left")
    f["days_to_fomc"] = (FOMC[np.minimum(pos, len(FOMC) - 1)] - idx).days
    f["days_since_fomc"] = (idx - FOMC[np.maximum(pos - 1, 0)]).days
    return f

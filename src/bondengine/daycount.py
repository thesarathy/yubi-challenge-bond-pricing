"""Day-count conventions.

Every function here is pure and returns an exact ``Decimal`` so that the
reference engine is bit-for-bit deterministic across machines.

Conventions implemented (ISDA 2006 Definitions, section 4.16):

* ``30/360``       - 30/360 Bond Basis (4.16(f))
* ``30E/360``      - 30E/360 Eurobond Basis (4.16(g))
* ``ACT/360``      - Actual/360 (4.16(e))
* ``ACT/365F``     - Actual/365 Fixed (4.16(d)); the Indian corporate-bond default
* ``ACT/ACT-ISDA`` - Actual/Actual ISDA (4.16(b))
* ``ACT/ACT-ICMA`` - Actual/Actual ICMA (4.16(c)); needs the reference
  coupon period, supplied by the schedule module
"""

from __future__ import annotations

import calendar as _cal
from datetime import date
from decimal import Decimal
from enum import Enum

from .errors import ConventionError
from .precision import precise

_ZERO = Decimal(0)


class DayCount(str, Enum):
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, raw: str) -> "DayCount":
        key = raw.strip().upper().replace(" ", "").replace("_", "/")
        alias = _ALIASES.get(key)
        if alias is None:
            raise ConventionError(f"unknown day-count convention: {raw!r}")
        return alias

    @property
    def needs_reference_period(self) -> bool:
        return self is DayCount.ACT_ACT_ICMA


_ALIASES: dict[str, DayCount] = {
    "30/360": DayCount.THIRTY_360,
    "30/360US": DayCount.THIRTY_360,
    "30/360BONDBASIS": DayCount.THIRTY_360,
    "BONDBASIS": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBOND": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360,
    "ACTUAL/360": DayCount.ACT_360,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "ACTUAL/365": DayCount.ACT_365F,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,  # bond-market default meaning
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    "ACTUAL/ACTUAL-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL-ISDA": DayCount.ACT_ACT_ISDA,
}


def _days_in_year(year: int) -> int:
    return 366 if _cal.isleap(year) else 365


def day_count_30_360(d1: date, d2: date) -> int:
    """30/360 Bond Basis day numerator."""
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def day_count_30e_360(d1: date, d2: date) -> int:
    """30E/360 day numerator."""
    dd1 = min(d1.day, 30)
    dd2 = min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> Decimal:
    if d1.year == d2.year:
        return Decimal((d2 - d1).days) / Decimal(_days_in_year(d1.year))
    first = Decimal((date(d1.year + 1, 1, 1) - d1).days) / Decimal(_days_in_year(d1.year))
    last = Decimal((d2 - date(d2.year, 1, 1)).days) / Decimal(_days_in_year(d2.year))
    return first + Decimal(d2.year - d1.year - 1) + last


@precise
def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """Year fraction between ``d1`` and ``d2`` (negative if ``d2 < d1``).

    For ACT/ACT-ICMA the caller must pass the *single* regular reference
    period ``[ref_start, ref_end]`` that contains the interval and the coupon
    frequency.  Multi-period ICMA fractions are assembled by
    :func:`bondengine.schedule.periods_between`.
    """
    if d1 == d2:
        return _ZERO
    if d2 < d1:
        return -year_fraction(dc, d2, d1, ref_start=ref_start, ref_end=ref_end, frequency=frequency)

    if dc is DayCount.ACT_360:
        return Decimal((d2 - d1).days) / Decimal(360)
    if dc is DayCount.ACT_365F:
        return Decimal((d2 - d1).days) / Decimal(365)
    if dc is DayCount.THIRTY_360:
        return Decimal(day_count_30_360(d1, d2)) / Decimal(360)
    if dc is DayCount.THIRTY_E_360:
        return Decimal(day_count_30e_360(d1, d2)) / Decimal(360)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency:
            raise ConventionError("ACT/ACT-ICMA requires ref_start, ref_end and frequency")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ConventionError("ACT/ACT-ICMA reference period must be positive")
        return Decimal((d2 - d1).days) / (Decimal(frequency) * Decimal(ref_days))
    raise ConventionError(f"unsupported day count {dc}")  # pragma: no cover


def day_numerator(dc: DayCount, d1: date, d2: date) -> int:
    """Integer day count used for the *within-period* fraction.

    Using integer numerators (not year fractions) for the fraction of a coupon
    period keeps that ratio exact: ``days(settle, next) / days(prev, next)``.
    """
    if dc in (DayCount.THIRTY_360,):
        return day_count_30_360(d1, d2)
    if dc in (DayCount.THIRTY_E_360,):
        return day_count_30e_360(d1, d2)
    return (d2 - d1).days

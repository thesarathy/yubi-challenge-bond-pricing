"""Coupon schedule generation.

Schedules are generated *backward from maturity* (market standard), with each
coupon date computed directly from the maturity anchor:

    grid(j) = maturity - j * (12 / frequency) months

Computing every date from the anchor (instead of stepping from the previous
date) prevents day drift: stepping back from 31-Mar gives 30-Sep and then
30-Mar (the 31st is lost forever), while anchoring gives 31-Mar / 30-Sep /
31-Mar as it should.
"""

from __future__ import annotations

import calendar as _cal
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from .daycount import DayCount, day_numerator
from .errors import ConventionError, TermSheetError

VALID_FREQUENCIES = (1, 2, 4, 12)


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"

    @classmethod
    def parse(cls, raw: str) -> "StubType":
        try:
            return cls(raw.strip().upper().replace(" ", "_"))
        except ValueError as exc:
            raise ConventionError(f"unknown stub type: {raw!r}") from exc


def is_month_end(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    If ``eom`` is set and ``d`` is a month end, the result is the month end of
    the target month.  Otherwise the day is clamped to the target month length.
    """
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    last = _cal.monthrange(year, month)[1]
    day = last if (eom and is_month_end(d)) else min(d.day, last)
    return date(year, month, day)


@dataclass(frozen=True, slots=True)
class Period:
    """One accrual period.  ``end == schedule.grid(end_grid)`` always holds."""

    start: date
    end: date
    end_grid: int


@dataclass(frozen=True, slots=True)
class Schedule:
    maturity: date
    months: int
    eom: bool
    periods: tuple[Period, ...]

    @property
    def frequency(self) -> int:
        return 12 // self.months

    @property
    def issue(self) -> date:
        return self.periods[0].start

    def grid(self, j: int) -> date:
        return add_months(self.maturity, -j * self.months, self.eom)

    def period_index(self, d: date) -> int:
        """Index of the period with ``start <= d < end``."""
        if d < self.periods[0].start or d >= self.maturity:
            raise ValueError(f"{d} outside schedule [{self.issue}, {self.maturity})")
        ends = [p.end for p in self.periods]
        return bisect_right(ends, d)

    def periods_between(self, d1: date, idx: int, dc: DayCount) -> Decimal:
        """Number of *notional* coupon periods from ``d1`` to ``periods[idx].end``.

        Whole notional periods count as exactly 1; the partial period is the
        ratio of day numerators under ``dc`` (actual days for ACT-based
        conventions, 30/360 days for the 30/360 family).  Handles short and long
        stubs uniformly.
        """
        p = self.periods[idx]
        if not (p.start <= d1 <= p.end):
            raise ValueError(f"{d1} not inside period {p.start}..{p.end}")
        j = p.end_grid
        whole = 0
        while self.grid(j + 1) >= d1:
            whole += 1
            j += 1
        upper = self.grid(j)
        if upper == d1:
            return Decimal(whole)
        lower = self.grid(j + 1)
        num = day_numerator(dc, d1, upper)
        den = day_numerator(dc, lower, upper)
        return Decimal(whole) + Decimal(num) / Decimal(den)


def generate_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    *,
    eom: bool = True,
    stub: StubType = StubType.SHORT_FRONT,
) -> Schedule:
    if frequency not in VALID_FREQUENCIES:
        raise TermSheetError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity <= issue:
        raise TermSheetError(f"maturity {maturity} must be after issue {issue}")

    months = 12 // frequency
    use_eom = eom and is_month_end(maturity)

    # Collect (date, grid_index) strictly after issue, newest first.
    coupon_dates: list[tuple[date, int]] = [(maturity, 0)]
    j = 1
    while True:
        d = add_months(maturity, -j * months, use_eom)
        if d <= issue:
            break
        coupon_dates.append((d, j))
        j += 1

    coupon_dates.reverse()  # ascending
    has_stub = add_months(maturity, -j * months, use_eom) != issue
    if stub is StubType.LONG_FRONT and has_stub and len(coupon_dates) > 1:
        coupon_dates.pop(0)  # merge the short stub into the next period

    periods: list[Period] = []
    start = issue
    for end, grid_idx in coupon_dates:
        periods.append(Period(start, end, grid_idx))
        start = end
    return Schedule(maturity, months, use_eom, tuple(periods))

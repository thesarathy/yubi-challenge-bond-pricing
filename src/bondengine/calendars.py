"""Business-day calendars and business-day conventions."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta
from enum import Enum

from .errors import ConventionError


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, raw: str) -> "BusinessDayConvention":
        key = raw.strip().upper().replace(" ", "_").replace("-", "_")
        key = {"MF": "MODIFIED_FOLLOWING", "F": "FOLLOWING", "P": "PRECEDING",
               "MP": "MODIFIED_PRECEDING", "NONE": "UNADJUSTED"}.get(key, key)
        try:
            return cls(key)
        except ValueError as exc:
            raise ConventionError(f"unknown business-day convention: {raw!r}") from exc


class BusinessCalendar:
    """Weekend mask plus an explicit holiday set.

    Immutable and hashable so it can participate in cache keys.
    """

    __slots__ = ("name", "_holidays", "_weekend")

    def __init__(self, name: str = "WEEKEND", holidays: Iterable[date] = (),
                 weekend: Iterable[int] = (5, 6)) -> None:
        self.name = name
        self._holidays = frozenset(holidays)
        self._weekend = frozenset(weekend)

    def __hash__(self) -> int:
        return hash((self.name, self._holidays, self._weekend))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, BusinessCalendar) and self.name == other.name
                and self._holidays == other._holidays and self._weekend == other._weekend)

    def __repr__(self) -> str:
        return f"BusinessCalendar({self.name!r}, {len(self._holidays)} holidays)"

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self._weekend and d not in self._holidays

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            out = self._roll(d, 1)
            return out if out.month == d.month else self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING:
            out = self._roll(d, -1)
            return out if out.month == d.month else self._roll(d, 1)
        raise ConventionError(f"unsupported convention {bdc}")  # pragma: no cover

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d


WEEKEND_ONLY = BusinessCalendar()

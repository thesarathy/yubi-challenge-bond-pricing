"""Term sheet of a fixed-rate bullet bond and its cash flows."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import cached_property

from .calendars import WEEKEND_ONLY, BusinessCalendar, BusinessDayConvention
from .daycount import DayCount, year_fraction
from .errors import TermSheetError
from .precision import precise
from .schedule import Schedule, StubType, generate_schedule

HUNDRED = Decimal(100)


@dataclass(frozen=True, slots=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon: Decimal
    principal: Decimal

    @property
    def amount(self) -> Decimal:
        return self.coupon + self.principal


@dataclass(frozen=True)
class FixedRateBond:
    """Fixed-rate bullet bond.

    ``coupon_rate`` is an annual decimal rate (``Decimal("0.0725")`` = 7.25%).
    ``redemption`` is a percentage of face (100 = par redemption).
    Accrual uses *unadjusted* schedule dates (bond-market standard); the
    business-day convention only moves *payment* dates.
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    face: Decimal = HUNDRED
    redemption: Decimal = HUNDRED
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    eom: bool = True
    stub: StubType = StubType.SHORT_FRONT
    calendar: BusinessCalendar = field(default=WEEKEND_ONLY, compare=True)

    def __post_init__(self) -> None:
        for name in ("coupon_rate", "face", "redemption"):
            value = getattr(self, name)
            if not isinstance(value, Decimal):
                object.__setattr__(self, name, Decimal(str(value)))
        if not self.coupon_rate.is_finite() or self.coupon_rate < 0:
            raise TermSheetError(f"{self.bond_id}: coupon_rate must be >= 0")
        if self.coupon_rate > 1:
            raise TermSheetError(f"{self.bond_id}: coupon_rate {self.coupon_rate} looks like a "
                                 "percentage; pass decimals (0.0725 for 7.25%)")
        if not self.face.is_finite() or self.face <= 0:
            raise TermSheetError(f"{self.bond_id}: face must be > 0")
        if not self.redemption.is_finite() or self.redemption <= 0:
            raise TermSheetError(f"{self.bond_id}: redemption must be > 0")
        # Validates frequency and dates eagerly.
        _ = self.schedule

    @cached_property
    def schedule(self) -> Schedule:
        return generate_schedule(self.issue_date, self.maturity_date, self.frequency,
                                 eom=self.eom, stub=self.stub)

    def _icma_fraction(self, start: date, end: date, idx: int) -> Decimal:
        """ICMA year fraction between two dates inside period ``idx``."""
        sch = self.schedule
        return (sch.periods_between(start, idx, self.day_count)
                - sch.periods_between(end, idx, self.day_count)) / Decimal(self.frequency)

    @precise
    def accrual_fraction(self, start: date, end: date, idx: int) -> Decimal:
        """Year fraction for accrual from ``start`` to ``end`` inside period ``idx``."""
        if self.day_count is DayCount.ACT_ACT_ICMA:
            return self._icma_fraction(start, end, idx)
        return year_fraction(self.day_count, start, end)

    @cached_property
    @precise
    def cashflows(self) -> tuple[CashFlow, ...]:
        flows = []
        periods = self.schedule.periods
        last = len(periods) - 1
        principal = self.face * self.redemption / HUNDRED
        for i, p in enumerate(periods):
            coupon = self.face * self.coupon_rate * self.accrual_fraction(p.start, p.end, i)
            flows.append(CashFlow(
                accrual_start=p.start,
                accrual_end=p.end,
                payment_date=self.calendar.adjust(p.end, self.bdc),
                coupon=coupon,
                principal=principal if i == last else Decimal(0),
            ))
        return tuple(flows)

    @precise
    def accrued_interest(self, settlement: date) -> Decimal:
        """Accrued coupon at ``settlement`` in currency units (same scale as face)."""
        idx = self.schedule.period_index(settlement)
        start = self.schedule.periods[idx].start
        return self.face * self.coupon_rate * self.accrual_fraction(start, settlement, idx)

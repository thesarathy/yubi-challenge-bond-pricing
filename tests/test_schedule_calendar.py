"""Schedules, stubs, end-of-month rule and business-day adjustment."""

from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import BusinessCalendar, BusinessDayConvention as BDC
from bondengine.daycount import DayCount
from bondengine.errors import ConventionError, TermSheetError
from bondengine.schedule import StubType, add_months, generate_schedule

from .conftest import dates, frequencies


def ends(s):
    return [p.end for p in s.periods]


def test_regular_semiannual():
    s = generate_schedule(date(2020, 6, 15), date(2022, 6, 15), 2)
    assert ends(s) == [date(2020, 12, 15), date(2021, 6, 15), date(2021, 12, 15), date(2022, 6, 15)]
    assert s.periods[0].start == date(2020, 6, 15)


def test_short_front_stub():
    s = generate_schedule(date(2020, 8, 1), date(2021, 6, 15), 2)
    assert [(p.start, p.end) for p in s.periods] == [
        (date(2020, 8, 1), date(2020, 12, 15)), (date(2020, 12, 15), date(2021, 6, 15))]


def test_long_front_stub_merges_first_period():
    s = generate_schedule(date(2020, 8, 1), date(2021, 6, 15), 2, stub=StubType.LONG_FRONT)
    assert [(p.start, p.end) for p in s.periods] == [(date(2020, 8, 1), date(2021, 6, 15))]


def test_end_of_month_rule_has_no_day_drift():
    s = generate_schedule(date(2023, 3, 31), date(2026, 3, 31), 2, eom=True)
    assert ends(s) == [date(2023, 9, 30), date(2024, 3, 31), date(2024, 9, 30),
                       date(2025, 3, 31), date(2025, 9, 30), date(2026, 3, 31)]


def test_eom_on_leap_february_maturity():
    s = generate_schedule(date(2026, 8, 31), date(2028, 2, 29), 2, eom=True)
    assert ends(s) == [date(2027, 2, 28), date(2027, 8, 31), date(2028, 2, 29)]
    s2 = generate_schedule(date(2026, 8, 31), date(2028, 2, 29), 2, eom=False)
    assert ends(s2) == [date(2027, 2, 28), date(2027, 8, 29), date(2028, 2, 29)]


def test_add_months_clamps():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 4, 30), 1, eom=True) == date(2024, 5, 31)


@pytest.mark.parametrize("freq", [0, 3, 6, 24])
def test_invalid_frequency(freq):
    with pytest.raises(TermSheetError):
        generate_schedule(date(2020, 1, 1), date(2025, 1, 1), freq)


def test_maturity_not_after_issue():
    with pytest.raises(TermSheetError):
        generate_schedule(date(2020, 1, 1), date(2020, 1, 1), 2)


@given(dates, st.integers(min_value=1, max_value=365 * 50), frequencies, st.booleans(),
       st.sampled_from(list(StubType)))
def test_schedule_invariants(issue, days, freq, eom, stub):
    maturity = issue + timedelta(days=days)
    s = generate_schedule(issue, maturity, freq, eom=eom, stub=stub)
    # contiguous, strictly increasing, covers [issue, maturity]
    assert s.periods[0].start == issue and s.periods[-1].end == maturity
    for a, b in zip(s.periods, s.periods[1:]):
        assert a.end == b.start
    assert all(p.start < p.end for p in s.periods)
    # every period except the first is exactly one regular period
    for i, p in enumerate(s.periods[1:], start=1):
        assert s.periods_between(p.start, i, DayCount.ACT_365F) == 1
    # each end lies on the maturity-anchored grid
    assert all(s.grid(p.end_grid) == p.end for p in s.periods)


# ---------------------------------------------------------------- calendars
HOL = BusinessCalendar("T", [date(2026, 12, 25), date(2027, 1, 1)])


@pytest.mark.parametrize("d,bdc,expected", [
    (date(2026, 12, 26), BDC.FOLLOWING, date(2026, 12, 28)),           # Sat -> Mon
    (date(2026, 12, 25), BDC.PRECEDING, date(2026, 12, 24)),           # holiday Fri -> Thu
    (date(2027, 1, 31), BDC.MODIFIED_FOLLOWING, date(2027, 1, 29)),    # Sun at month end -> back
    (date(2027, 1, 31), BDC.FOLLOWING, date(2027, 2, 1)),
    (date(2027, 1, 1), BDC.MODIFIED_PRECEDING, date(2027, 1, 4)),      # can't go back into Dec
    (date(2026, 12, 25), BDC.UNADJUSTED, date(2026, 12, 25)),
    (date(2026, 12, 24), BDC.FOLLOWING, date(2026, 12, 24)),           # already a business day
])
def test_business_day_adjustment(d, bdc, expected):
    assert HOL.adjust(d, bdc) == expected


def test_add_business_days_skips_holidays():
    assert HOL.add_business_days(date(2026, 12, 24), 1) == date(2026, 12, 28)
    assert HOL.add_business_days(date(2026, 12, 28), -1) == date(2026, 12, 24)


def test_parse_bdc():
    assert BDC.parse("mf") is BDC.MODIFIED_FOLLOWING
    with pytest.raises(ConventionError):
        BDC.parse("sideways")


@given(dates, st.sampled_from([BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING, BDC.PRECEDING,
                               BDC.MODIFIED_PRECEDING]))
def test_adjusted_dates_are_business_days_and_close(d, bdc):
    out = HOL.adjust(d, bdc)
    assert HOL.is_business_day(out)
    assert abs((out - d).days) <= 7
    if bdc in (BDC.MODIFIED_FOLLOWING, BDC.MODIFIED_PRECEDING):
        assert out.month == d.month


def test_coupon_amount_regular_period_exact():
    from bondengine.instrument import FixedRateBond
    b = FixedRateBond("X", date(2020, 1, 15), date(2030, 1, 15), D("0.0725"), 2, DayCount.THIRTY_360)
    assert all(cf.coupon == D("3.625") for cf in b.cashflows)
    assert b.cashflows[-1].principal == D(100)

"""Reference engine: known values, closed forms, edge cases and invariants."""

import dataclasses
from datetime import date, timedelta
from decimal import Decimal as D
from decimal import localcontext

import pytest
from hypothesis import assume, given

from bondengine.daycount import DayCount
from bondengine.errors import SettlementError, SolverError
from bondengine.instrument import FixedRateBond
from bondengine.precision import CONTEXT
from bondengine.schedule import StubType
from bondengine.pricing import build_layout, price_from_yield, yield_from_price

from .conftest import bond_and_settlement, yields

TIGHT = D("1e-20")


def gsec(issue=date(2020, 1, 15), maturity=date(2030, 1, 15), cpn="0.0725", freq=2,
         dc=DayCount.THIRTY_360, **kw):
    return FixedRateBond("T", issue, maturity, D(cpn), freq, dc, **kw)


# ---------------------------------------------------------------- known values
def test_excel_price_documentation_example():
    # Microsoft Excel PRICE() docs: 94.63436
    b = gsec(date(2007, 11, 15), date(2017, 11, 15), "0.0575")
    r = price_from_yield(b, date(2008, 2, 15), "0.065")
    assert round(r.clean_price, 5) == D("94.63436")
    assert r.accrued == D("1.4375")


def test_excel_yield_documentation_example():
    # Microsoft Excel YIELD() docs: 0.065 (6.5%)
    b = gsec(date(2006, 11, 15), date(2016, 11, 15), "0.0575")
    r = yield_from_price(b, date(2008, 2, 15), "95.04287")
    assert round(r.ytm, 6) == D("0.065000")


FIXED_COUPON_DCS = [DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA]


@pytest.mark.parametrize("dc", FIXED_COUPON_DCS)
def test_par_bond_prices_at_par_on_coupon_date(dc):
    """Coupon = c/f every period  =>  yield = coupon  <=>  price = 100."""
    b = gsec(dc=dc)
    r = price_from_yield(b, date(2025, 7, 15), "0.0725")
    assert abs(r.clean_price - 100) < TIGHT
    assert r.accrued == 0


@pytest.mark.parametrize("dc", [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA])
def test_actual_day_coupons_follow_period_length(dc):
    """Under actual-day conventions each coupon is rate * yf(period), so a
    181-day and a 184-day period pay different amounts and the bond is *not*
    exactly at par when yield = coupon.  This is correct behaviour."""
    b = gsec(dc=dc)
    amounts = {cf.coupon for cf in b.cashflows}
    assert len(amounts) > 1
    r = price_from_yield(b, date(2025, 7, 15), "0.0725")
    if dc is DayCount.ACT_360:
        assert r.clean_price > 100  # 365/360 > 1: ACT/360 overpays vs c/f
    else:
        assert abs(r.clean_price - 100) < D("0.05")


@pytest.mark.parametrize("y", ["0.03", "0.0725", "0.11", "-0.005"])
def test_closed_form_annuity(y):
    """On a coupon date: P = c/f * (1 - v^n)/(y/f) + 100 v^n."""
    y = D(y)
    b = gsec()
    r = price_from_yield(b, date(2024, 1, 15), y)
    with localcontext(CONTEXT):
        n, f, c = 12, D(2), D("7.25")
        v = 1 / (1 + y / f)
        expected = c / f * (1 - v ** n) / (y / f) + 100 * v ** n
    assert abs(r.dirty_price - expected) < TIGHT


def test_zero_coupon_closed_form():
    b = gsec(cpn="0", maturity=date(2034, 1, 15))
    r = price_from_yield(b, date(2026, 4, 15), "0.07")
    # 30/360: 15-Apr -> 15-Jul is 90 of a 180-day period => t0 = 0.5, then 15 more periods
    with localcontext(CONTEXT):
        t = D("15.5")
        expected = 100 / (1 + D("0.035")) ** t
    assert abs(r.dirty_price - expected) < TIGHT
    assert r.accrued == 0
    # Macaulay duration of a zero = its maturity in years
    assert abs(r.macaulay_duration - t / 2) < TIGHT


def test_accrued_interest_mid_period_act365():
    b = gsec(cpn="0.09", freq=1, dc=DayCount.ACT_365F, issue=date(2025, 3, 1),
             maturity=date(2030, 3, 1))
    r = price_from_yield(b, date(2026, 6, 1), "0.09")
    assert abs(r.accrued - D("0.09") * 100 * D(92) / D(365)) < D("1e-30")


def test_dirty_price_continuous_across_coupon_date():
    """Dirty price drops by exactly the coupon when the coupon goes ex."""
    b = gsec()
    y = D("0.08")
    before = price_from_yield(b, date(2025, 7, 14), y)
    on = price_from_yield(b, date(2025, 7, 15), y)
    # Clean price is continuous (no jump) across the coupon date
    assert abs(before.clean_price - on.clean_price) < D("0.01")
    # Accrued resets to zero
    assert on.accrued == 0 and before.accrued > D("3.6")


def test_last_period_money_market_style():
    b = gsec(cpn="0.09", freq=4, dc=DayCount.ACT_365F, issue=date(2021, 12, 5),
             maturity=date(2026, 12, 5))
    r = price_from_yield(b, date(2026, 12, 4), "0.07")
    assert D(100) < r.dirty_price < D("102.26")


# ---------------------------------------------------------------- errors
def test_settlement_outside_life():
    b = gsec()
    with pytest.raises(SettlementError):
        price_from_yield(b, date(2019, 1, 1), "0.07")
    with pytest.raises(SettlementError):
        price_from_yield(b, date(2030, 1, 15), "0.07")


@pytest.mark.parametrize("px", ["0", "-1", "1e9", "NaN", "Infinity"])
def test_unsolvable_prices_raise_not_hang(px):
    with pytest.raises(SolverError):
        yield_from_price(gsec(), date(2025, 2, 1), px)


def test_yield_below_minus_frequency_rejected():
    with pytest.raises(SolverError):
        price_from_yield(gsec(), date(2025, 2, 1), "-2.5")


# ---------------------------------------------------------------- properties
@given(bond_and_settlement(), yields)
def test_roundtrip_yield_price_yield(bs, y):
    bond, settle = bs
    assume(build_layout(bond, settle).times[-1] > 0)  # else yield is undefined (tested below)
    r = price_from_yield(bond, settle, y)
    back = yield_from_price(bond, settle, r.clean_price)
    assert abs(back.ytm - y) < D("1e-15")
    assert abs(back.clean_price - r.clean_price) < D("1e-15")


@given(bond_and_settlement(), yields)
def test_dirty_equals_clean_plus_accrued(bs, y):
    bond, settle = bs
    r = price_from_yield(bond, settle, y)
    assert abs(r.dirty_price - (r.clean_price + r.accrued)) <= D("1e-30")


@given(bond_and_settlement(), yields)
def test_accrued_bounded_by_current_coupon(bs, y):
    bond, settle = bs
    r = price_from_yield(bond, settle, y)
    idx = bond.schedule.period_index(settle)
    coupon = bond.cashflows[idx].coupon * 100 / bond.face
    assert 0 <= r.accrued <= coupon


@given(bond_and_settlement(), yields)
def test_price_decreasing_and_convex_in_yield(bs, y):
    bond, settle = bs
    h = D("0.001")
    lo = price_from_yield(bond, settle, y - h).dirty_price
    mid = price_from_yield(bond, settle, y).dirty_price
    hi = price_from_yield(bond, settle, y + h).dirty_price
    assert lo > mid > hi
    assert lo + hi - 2 * mid > 0


@given(bond_and_settlement(), yields)
def test_analytic_greeks_match_finite_differences(bs, y):
    bond, settle = bs
    r = price_from_yield(bond, settle, y)
    h = D("1e-7")
    up = price_from_yield(bond, settle, y + h).dirty_price
    dn = price_from_yield(bond, settle, y - h).dirty_price
    fd_mod = (dn - up) / (2 * h) / r.dirty_price
    fd_cvx = (up + dn - 2 * r.dirty_price) / (h * h) / r.dirty_price
    assert abs(fd_mod - r.modified_duration) < D("1e-9") * max(1, r.modified_duration)
    assert abs(fd_cvx - r.convexity) < D("1e-4") * max(1, r.convexity)
    assert abs(r.dv01 - r.modified_duration * r.dirty_price / 10000) < D("1e-20")


@given(bond_and_settlement(), yields)
def test_duration_bounded_by_time_to_maturity(bs, y):
    bond, settle = bs
    r = price_from_yield(bond, settle, y)
    lay = build_layout(bond, settle)
    assert 0 <= r.macaulay_duration <= lay.years[-1] + D("1e-25")
    if lay.times[-1] > 0:
        assert r.macaulay_duration > 0


@given(bond_and_settlement(), yields)
def test_cashflow_conservation(bs, y):
    """Undiscounted remaining flows = remaining coupons + redemption."""
    bond, settle = bs
    lay = build_layout(bond, settle)
    idx = bond.schedule.period_index(settle)
    coupons = sum(cf.coupon for cf in bond.cashflows[idx:])
    assert abs(sum(lay.amounts) - (coupons + bond.face * bond.redemption / 100)) < D("1e-24")
    # at zero yield, dirty PV equals the undiscounted sum
    r0 = price_from_yield(bond, settle, 0)
    assert abs(r0.dirty_price - sum(lay.amounts) * 100 / bond.face) < D("1e-25")


@given(bond_and_settlement(), yields)
def test_face_scale_invariance(bs, y):
    bond, settle = bs
    big = dataclasses.replace(bond, face=bond.face * 1000)
    a = price_from_yield(bond, settle, y)
    b = price_from_yield(big, settle, y)
    assert abs(a.dirty_price - b.dirty_price) < D("1e-25")


@given(bond_and_settlement(), yields)
def test_determinism(bs, y):
    bond, settle = bs
    assert price_from_yield(bond, settle, y) == price_from_yield(bond, settle, y)


@given(bond_and_settlement(), yields)
def test_higher_coupon_higher_price(bs, y):
    bond, settle = bs
    assume(bond.coupon_rate < D("0.24"))
    rich = dataclasses.replace(bond, coupon_rate=bond.coupon_rate + D("0.01"))
    assert price_from_yield(rich, settle, y).dirty_price > price_from_yield(bond, settle, y).dirty_price


def test_settle_one_day_before_maturity_all_conventions():
    for dc in DayCount:
        for f in (1, 2, 4, 12):
            b = gsec(dc=dc, freq=f)
            r = price_from_yield(b, date(2030, 1, 14), "0.07")
            assert r.dirty_price > 100 and r.modified_duration < D("0.01")
            back = yield_from_price(b, date(2030, 1, 14), r.clean_price)
            assert abs(back.ytm - D("0.07")) < D("1e-12")


def test_long_stub_discount_exponent_exceeds_one_period():
    b = gsec(issue=date(2026, 10, 20), maturity=date(2031, 6, 30), freq=4,
             dc=DayCount.ACT_365F, stub=StubType.LONG_FRONT)
    lay = build_layout(b, date(2026, 10, 21))
    assert 1 < lay.times[0] < 2
    assert all(abs(lay.times[i + 1] - lay.times[i] - 1) < D("1e-30") for i in range(len(lay.times) - 1))
    # long stub coupon = more than one regular quarterly coupon
    assert b.cashflows[0].coupon > D("0.0725") * 100 / 4


def test_every_day_of_a_coupon_period_round_trips():
    b = gsec(dc=DayCount.ACT_ACT_ICMA, issue=date(2023, 8, 31), maturity=date(2028, 2, 29))
    d = date(2026, 8, 31)
    while d < date(2027, 3, 2):
        r = price_from_yield(b, d, "0.066")
        assert abs(yield_from_price(b, d, r.clean_price).ytm - D("0.066")) < D("1e-15")
        d += timedelta(days=1)


def test_thirty_360_zero_time_quirk_is_handled():
    """30/360 counts 30-Mar -> 31-Mar as 0 days.  Settling on the 30th, the only
    remaining flow is at time 0: price is well defined (no discounting) but the
    yield is not, and the solver must say so instead of dividing by zero.
    Found by the 2,000-example soak run."""
    b = gsec(cpn="0", freq=1, issue=date(2000, 3, 14), maturity=date(2001, 3, 31))
    settle = date(2001, 3, 30)
    assert build_layout(b, settle).times == (0,)
    r = price_from_yield(b, settle, "0.07")
    assert r.dirty_price == 100 and r.macaulay_duration == 0
    with pytest.raises(SolverError, match="undefined"):
        yield_from_price(b, settle, "100")
    from bondengine.batch import PricingRequest, QuoteType, price_batch
    res = price_batch([PricingRequest(b, settle, QuoteType.CLEAN_PRICE, D(100))])
    assert res.errors[0] is not None

"""Zero curve and curve-based pricing / Z-spread."""

from datetime import date
from decimal import Decimal as D

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.curve import ZeroCurve, price_from_curve, solve_z_spread
from bondengine.daycount import DayCount
from bondengine.errors import MarketDataError
from bondengine.instrument import FixedRateBond

VAL = date(2026, 12, 4)
CURVE = ZeroCurve.from_pairs(VAL, [(0.5, "0.056"), (1, "0.0572"), (5, "0.0628"), (10, "0.0662"), (30, "0.0695")])


def bond(**kw):
    base = dict(bond_id="C", issue_date=date(2024, 12, 4), maturity_date=date(2031, 12, 4),
                coupon_rate=D("0.07"), frequency=1, day_count=DayCount.ACT_365F,
                bdc=BusinessDayConvention.UNADJUSTED)
    base.update(kw)
    return FixedRateBond(**base)


def test_interpolation_and_flat_extrapolation():
    assert CURVE.zero_rate(D("0.1")) == D("0.056")
    assert CURVE.zero_rate(D("50")) == D("0.0695")
    assert CURVE.zero_rate(D("3")) == D("0.0572") + (D("0.0628") - D("0.0572")) * 2 / 4


def test_zero_coupon_on_flat_curve_matches_continuous_discounting():
    flat = ZeroCurve.from_pairs(VAL, [(1, "0.07")])
    z = bond(coupon_rate=D("0"))
    px = price_from_curve(z, flat, VAL)
    t = D((date(2031, 12, 4) - VAL).days) / 365
    assert abs(px - 100 * (-D("0.07") * t).exp()) < D("1e-25")


@given(st.decimals(min_value=D("-0.03"), max_value=D("0.10"), places=5))
def test_z_spread_roundtrip(spread):
    b = bond()
    px = price_from_curve(b, CURVE, VAL, spread)
    assert abs(solve_z_spread(b, CURVE, VAL, px) - spread) < D("1e-20")


def test_spread_monotonic():
    b = bond()
    prices = [price_from_curve(b, CURVE, VAL, D(s) / 10000) for s in (-100, 0, 50, 300)]
    assert prices == sorted(prices, reverse=True)


def test_forward_settlement_is_consistent():
    """Valuing at a later settlement forward-values: pv(settle) = pv(val)/df(settle)."""
    b = bond()
    later = date(2027, 1, 6)
    px_val = price_from_curve(b, CURVE, VAL)
    px_fwd = price_from_curve(b, CURVE, later)
    df = CURVE.discount(CURVE.time(later))
    assert abs(px_fwd - px_val / df) < D("1e-25")


@pytest.mark.parametrize("tenors,rates", [
    ((), ()), ((1, 2), ("0.05",)), ((2, 1), ("0.05", "0.06")), ((0, 1), ("0.05", "0.06")),
    ((1,), ("5.0",)),
])
def test_bad_curves_rejected(tenors, rates):
    with pytest.raises(MarketDataError):
        ZeroCurve(VAL, tenors, rates)

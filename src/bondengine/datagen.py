"""Seeded synthetic bond universe for tests, sample data and benchmarks.

The mix is modelled on the Indian fixed-income market (G-Secs, T-Bills,
corporate bonds, NCDs) plus the global conventions the engine supports, with
deliberately awkward cases: odd first coupons (stubs), month-end maturities,
long first stubs, zero coupons, premium/discount pricing and negative yields.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

from .batch import PricingRequest, QuoteType
from .calendars import WEEKEND_ONLY, BusinessCalendar, BusinessDayConvention
from .daycount import DayCount
from .instrument import FixedRateBond
from .pricing import price_from_yield
from .schedule import StubType, add_months

# (label, frequency, day count, min years, max years, coupon range %)
PROFILES = [
    ("GSEC", 2, DayCount.THIRTY_360, 1, 40, (5.5, 8.0)),
    ("SDL", 2, DayCount.THIRTY_360, 2, 15, (6.5, 8.5)),
    ("CORP", 1, DayCount.ACT_365F, 1, 10, (7.0, 11.5)),
    ("NCDQ", 4, DayCount.ACT_365F, 1, 5, (8.0, 12.0)),
    ("NCDM", 12, DayCount.ACT_ACT_ICMA, 1, 5, (8.5, 12.5)),
    ("UST", 2, DayCount.ACT_ACT_ICMA, 1, 30, (0.5, 5.0)),
    ("EUR", 1, DayCount.THIRTY_E_360, 1, 20, (0.0, 4.0)),
    ("MMKT", 4, DayCount.ACT_360, 1, 3, (3.0, 6.0)),
    ("ISDA", 2, DayCount.ACT_ACT_ISDA, 1, 10, (2.0, 7.0)),
    ("TBILL", 1, DayCount.ACT_365F, 0, 1, (0.0, 0.0)),
]


def _q(x: float, places: int) -> Decimal:
    return Decimal(f"{x:.{places}f}")


def random_bond(rng: random.Random, idx: int, valuation: date,
                calendar: BusinessCalendar = WEEKEND_ONLY) -> FixedRateBond:
    label, freq, dc, lo_y, hi_y, (c_lo, c_hi) = rng.choice(PROFILES)
    if label == "TBILL":
        maturity = valuation + timedelta(days=rng.choice([91, 182, 364]) - rng.randint(0, 80))
        issue = maturity - timedelta(days=rng.choice([91, 182, 364]))
        if issue > valuation:
            issue = valuation - timedelta(days=1)
    else:
        remaining_m = rng.randint(max(lo_y * 12, 1), hi_y * 12)
        maturity = add_months(valuation, remaining_m)
        if rng.random() < 0.2:  # month-end maturity
            maturity = add_months(date(maturity.year, maturity.month, 1), 1) - timedelta(days=1)
        maturity += timedelta(days=rng.randint(0, 2) if rng.random() < 0.3 else 0)
        age_days = rng.randint(0, 365 * 5)
        issue = valuation - timedelta(days=age_days)
        if issue >= maturity:  # pragma: no cover - defensive
            issue = valuation
    coupon = _q(rng.uniform(c_lo, c_hi) / 100, 4)
    return FixedRateBond(
        bond_id=f"{label}-{idx:06d}",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        face=Decimal(rng.choice([100, 1000, 100000])),
        bdc=rng.choice(list(BusinessDayConvention)),
        eom=rng.random() < 0.8,
        stub=StubType.LONG_FRONT if rng.random() < 0.1 else StubType.SHORT_FRONT,
        calendar=calendar,
    )


def random_requests(n: int, seed: int = 7, valuation: date = date(2026, 12, 4),
                    calendar: BusinessCalendar = WEEKEND_ONLY,
                    price_share: float = 0.5) -> list[PricingRequest]:
    """Generate ``n`` requests; ``price_share`` of them quoted by clean price.

    Price quotes are produced by the reference engine from a random yield and
    rounded to 4 dp (as a real market quote would be), so the solver has to
    *find* a yield rather than recover one exactly.
    """
    rng = random.Random(seed)
    out: list[PricingRequest] = []
    for i in range(n):
        bond = random_bond(rng, i, valuation, calendar)
        c = float(bond.coupon_rate)
        y = _q(max(-0.004, rng.gauss(c if c > 0 else 0.065, 0.015)), 6)
        if rng.random() < price_share:
            clean = price_from_yield(bond, valuation, y).clean_price
            out.append(PricingRequest(bond, valuation, QuoteType.CLEAN_PRICE,
                                      clean.quantize(Decimal("0.0001"))))
        else:
            out.append(PricingRequest(bond, valuation, QuoteType.YIELD, y))
    return out


def request_to_row(req: PricingRequest) -> dict[str, str]:
    b = req.bond
    return {
        "bond_id": b.bond_id,
        "issue_date": b.issue_date.isoformat(),
        "maturity_date": b.maturity_date.isoformat(),
        "coupon_rate": str(b.coupon_rate),
        "frequency": str(b.frequency),
        "day_count": b.day_count.value,
        "settlement_date": req.settlement.isoformat(),
        "quote_type": req.quote_type.value,
        "quote": str(req.quote),
        "face": str(b.face),
        "redemption": str(b.redemption),
        "bdc": b.bdc.value,
        "eom": "true" if b.eom else "false",
        "stub": b.stub.value,
    }

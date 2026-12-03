from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from decimal import Decimal, getcontext
from pathlib import Path

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondengine.calendars import BusinessDayConvention  # noqa: E402
from bondengine.precision import PRECISION  # noqa: E402
from bondengine.daycount import DayCount  # noqa: E402
from bondengine.instrument import FixedRateBond  # noqa: E402
from bondengine.schedule import StubType  # noqa: E402

settings.register_profile("ci", max_examples=150, deadline=None, derandomize=True,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("thorough", max_examples=2000, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

# Test-side Decimal arithmetic must use the same precision as the engine,
# otherwise expected values are rounded to 28 digits and comparisons fail
# for reasons unrelated to the code under test.
getcontext().prec = PRECISION

D = Decimal

dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2080, 12, 31))
frequencies = st.sampled_from([1, 2, 4, 12])
day_counts = st.sampled_from(list(DayCount))
coupons = st.decimals(min_value=D("0"), max_value=D("0.25"), places=4)
yields = st.decimals(min_value=D("-0.02"), max_value=D("0.40"), places=6)


@st.composite
def bond_and_settlement(draw: st.DrawFn) -> tuple[FixedRateBond, date]:
    issue = draw(dates)
    tenor_days = draw(st.integers(min_value=10, max_value=365 * 40))
    maturity = issue + timedelta(days=tenor_days)
    settle = issue + timedelta(days=draw(st.integers(min_value=0, max_value=tenor_days - 1)))
    bond = FixedRateBond(
        bond_id="H",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(coupons),
        frequency=draw(frequencies),
        day_count=draw(day_counts),
        face=draw(st.sampled_from([D(100), D(1000), D(1000000)])),
        redemption=draw(st.sampled_from([D(100), D(100), D(101), D(98)])),
        bdc=draw(st.sampled_from(list(BusinessDayConvention))),
        eom=draw(st.booleans()),
        stub=draw(st.sampled_from(list(StubType))),
    )
    return bond, settle

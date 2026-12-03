"""Market data: zero-coupon yield curve and curve-based pricing / Z-spread.

The curve is a set of (tenor in years, continuously compounded zero rate)
pillars.  Interpolation is linear in zero rate between pillars with flat
extrapolation at both ends -- simple, monotone in the inputs, and easy to
reason about in a defence.  Times are ACT/365F from the valuation date to each
*adjusted payment date*.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .errors import MarketDataError, SolverError
from .instrument import HUNDRED, FixedRateBond
from .pricing import validate_settlement
from .precision import precise, to_decimal

ZERO = Decimal(0)
DAYS_365 = Decimal(365)


@dataclass(frozen=True)
class ZeroCurve:
    valuation_date: date
    tenors: tuple[Decimal, ...]
    rates: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        tenors = tuple(to_decimal(t) for t in self.tenors)
        rates = tuple(to_decimal(r) for r in self.rates)
        if not tenors or len(tenors) != len(rates):
            raise MarketDataError("curve needs >= 1 pillar and equal-length tenors/rates")
        if any(not t.is_finite() or t <= 0 for t in tenors):
            raise MarketDataError("curve tenors must be positive")
        if any(b <= a for a, b in zip(tenors, tenors[1:])):
            raise MarketDataError("curve tenors must be strictly increasing")
        if any(not r.is_finite() or abs(r) > 1 for r in rates):
            raise MarketDataError("curve rates must be finite decimals within [-100%, 100%]")
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "rates", rates)

    @classmethod
    def from_pairs(cls, valuation_date: date, pairs: Sequence[tuple[object, object]]) -> "ZeroCurve":
        ordered = sorted((to_decimal(t), to_decimal(r)) for t, r in pairs)
        return cls(valuation_date, tuple(t for t, _ in ordered), tuple(r for _, r in ordered))

    def time(self, d: date) -> Decimal:
        return Decimal((d - self.valuation_date).days) / DAYS_365

    @precise
    def zero_rate(self, t: Decimal) -> Decimal:
        if t <= self.tenors[0]:
            return self.rates[0]
        if t >= self.tenors[-1]:
            return self.rates[-1]
        i = bisect_right(self.tenors, t)
        t0, t1 = self.tenors[i - 1], self.tenors[i]
        r0, r1 = self.rates[i - 1], self.rates[i]
        return r0 + (r1 - r0) * (t - t0) / (t1 - t0)

    @precise
    def discount(self, t: Decimal, spread: Decimal = ZERO) -> Decimal:
        return (-(self.zero_rate(t) + spread) * t).exp()


@precise
def price_from_curve(bond: FixedRateBond, curve: ZeroCurve, settlement: date,
                     z_spread: object = ZERO) -> Decimal:
    """Dirty price per 100 face, discounted on ``curve`` + ``z_spread`` and
    forward-valued to ``settlement``."""
    validate_settlement(bond, settlement)
    s = to_decimal(z_spread)
    t_settle = curve.time(settlement)
    if t_settle < 0:
        raise MarketDataError("settlement before curve valuation date")
    df_settle = curve.discount(t_settle, s)
    pv = ZERO
    for cf in bond.cashflows:
        if cf.accrual_end <= settlement:
            continue
        pv += cf.amount * curve.discount(curve.time(cf.payment_date), s)
    return pv / df_settle * HUNDRED / bond.face


@precise
def solve_z_spread(bond: FixedRateBond, curve: ZeroCurve, settlement: date,
                   dirty_price: object) -> Decimal:
    """Constant spread over the zero curve that reprices ``dirty_price``.

    Bisection on a monotone function -- 100 halvings of a 20 000 bp bracket
    give ~1e-26 resolution, which is beyond Decimal(34) price noise.
    """
    target = to_decimal(dirty_price)
    if target <= 0:
        raise SolverError("dirty price must be > 0")
    lo, hi = Decimal("-0.5"), Decimal("1.5")
    if not price_from_curve(bond, curve, settlement, hi) <= target <= price_from_curve(bond, curve, settlement, lo):
        raise SolverError(f"{bond.bond_id}: z-spread outside [-5000bp, 15000bp]")
    for _ in range(100):
        mid = (lo + hi) / 2
        if price_from_curve(bond, curve, settlement, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

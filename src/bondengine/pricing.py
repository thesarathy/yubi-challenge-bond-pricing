"""Reference pricing engine (exact Decimal arithmetic).

Price / yield convention (ICMA "street" convention, identical to Excel
``PRICE``/``YIELD`` for regular periods):

    Dirty = sum_k  CF_k * v^(t0 + k),     v = 1 / (1 + y/f)

where ``f`` is the coupon frequency and ``t0`` is the number of *notional*
coupon periods from settlement to the next coupon date (a fraction of a
period, or > 1 for a long first stub).  Clean = Dirty - Accrued.

This module is the source of truth; :mod:`bondengine.batch` is a vectorised
float64 port that is continuously parity-tested against it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .errors import SettlementError, SolverError
from .instrument import HUNDRED, FixedRateBond
from .precision import precise, to_decimal

ONE = Decimal(1)
ZERO = Decimal(0)
BP = Decimal("0.0001")

SOLVER_TOL = Decimal("1e-22")
# Lowest yield the solver will return (-99% p.a.).  Mathematically PV is defined
# for any y > -f, but a price that needs y < -99% is a bad quote, not a bond.
YIELD_FLOOR = Decimal("-0.99")
SOLVER_MAX_ITER = 200


@dataclass(frozen=True, slots=True)
class CashFlowLayout:
    """Remaining cash flows of a bond as seen from a settlement date."""

    bond_id: str
    settlement: date
    frequency: int
    face: Decimal
    accrued: Decimal
    amounts: tuple[Decimal, ...]
    times: tuple[Decimal, ...]  # in coupon periods from settlement

    @property
    def years(self) -> tuple[Decimal, ...]:
        f = Decimal(self.frequency)
        return tuple(t / f for t in self.times)


@dataclass(frozen=True, slots=True)
class PricingResult:
    """All prices are quoted per 100 of face."""

    bond_id: str
    settlement: date
    ytm: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    yield_elasticity: Decimal
    solver_iterations: int = 0


def validate_settlement(bond: FixedRateBond, settlement: date) -> None:
    if settlement < bond.issue_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settlement} before issue {bond.issue_date}")
    if settlement >= bond.maturity_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settlement} on/after maturity "
                              f"{bond.maturity_date}")


@precise
def build_layout(bond: FixedRateBond, settlement: date) -> CashFlowLayout:
    validate_settlement(bond, settlement)
    sch = bond.schedule
    idx = sch.period_index(settlement)
    t0 = sch.periods_between(settlement, idx, bond.day_count)
    flows = bond.cashflows[idx:]
    return CashFlowLayout(
        bond_id=bond.bond_id,
        settlement=settlement,
        frequency=bond.frequency,
        face=bond.face,
        accrued=bond.accrued_interest(settlement),
        amounts=tuple(cf.amount for cf in flows),
        times=tuple(t0 + k for k in range(len(flows))),
    )


def _check_yield(y: Decimal, f: int) -> None:
    if not y.is_finite() or y <= -f:
        raise SolverError(f"yield {y} invalid: must be finite and > -{f} (1 + y/f > 0)")


@precise
def present_value(layout: CashFlowLayout, y: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    """Return (dirty PV, dPV/dy, d2PV/dy2) in currency units.

    Only one fractional power is taken (``v**t0``); every later discount
    factor is an exact multiply by ``v`` -- cheaper and avoids accumulating
    independent rounding from ``len(cashflows)`` separate ``pow`` calls.
    """
    f = layout.frequency
    _check_yield(y, f)
    fd = Decimal(f)
    v = ONE / (ONE + y / fd)
    df = v ** layout.times[0]
    pv = d1 = d2 = ZERO
    for amount, t in zip(layout.amounts, layout.times):
        a_df = amount * df
        pv += a_df
        d1 += a_df * t
        d2 += a_df * t * (t + ONE)
        df *= v
    # d/dy v^t = -t/f * v^(t+1)
    return pv, -d1 * v / fd, d2 * v * v / (fd * fd)


@precise
def analytics_from_layout(layout: CashFlowLayout, y: Decimal, iterations: int = 0) -> PricingResult:
    y = to_decimal(y)
    pv, d1, d2 = present_value(layout, y)
    scale = HUNDRED / layout.face
    f = Decimal(layout.frequency)
    modified = -d1 / pv
    macaulay = modified * (ONE + y / f)
    dirty = pv * scale
    accrued = layout.accrued * scale
    return PricingResult(
        bond_id=layout.bond_id,
        settlement=layout.settlement,
        ytm=y,
        clean_price=dirty - accrued,
        dirty_price=dirty,
        accrued=accrued,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=d2 / pv,
        dv01=-d1 * BP * scale,
        # Elasticity of price w.r.t. yield level: (dP/P) / (dy/y)
        yield_elasticity=-modified * y,
        solver_iterations=iterations,
    )


def price_from_yield(bond: FixedRateBond, settlement: date, ytm: object) -> PricingResult:
    return analytics_from_layout(build_layout(bond, settlement), to_decimal(ytm))


@precise
def solve_yield(layout: CashFlowLayout, target_dirty: Decimal) -> tuple[Decimal, int]:
    """Safeguarded Newton-Raphson for the yield giving ``target_dirty`` (currency units).

    PV(y) is strictly decreasing and convex for positive cash flows, so a
    bracket [lo, hi] always exists and is maintained; any Newton step that
    leaves the bracket is replaced by bisection.  Convergence is therefore
    guaranteed and deterministic (no random restarts, fixed iteration cap).
    """
    if not target_dirty.is_finite() or target_dirty <= 0:
        raise SolverError(f"{layout.bond_id}: dirty price must be > 0, got {target_dirty}")
    if layout.times[-1] == 0:
        # e.g. 30/360 counts 30-Mar -> 31-Mar as 0 days: PV no longer depends on y.
        raise SolverError(f"{layout.bond_id}: yield undefined -- all remaining cash flows are at "
                          "time 0 under the day-count convention")
    f = Decimal(layout.frequency)
    lo = YIELD_FLOOR
    hi = ONE
    if present_value(layout, lo)[0] < target_dirty:
        raise SolverError(f"{layout.bond_id}: price {target_dirty} implies a yield below -99%")
    while present_value(layout, hi)[0] > target_dirty:
        hi *= 2
        if hi > 1024:
            raise SolverError(f"{layout.bond_id}: price {target_dirty} implies yield above 102400%")

    # Initial guess: classic approximate-YTM formula, clamped into bracket.
    total_cf = sum(layout.amounts)
    years = layout.times[-1] / f
    redemption_guess = layout.amounts[-1]
    coupon_guess = (total_cf - redemption_guess) / years if years > 0 else ZERO
    y = (coupon_guess + (redemption_guess - target_dirty) / years) / ((redemption_guess + target_dirty) / 2)
    if not lo < y < hi:
        y = (lo + hi) / 2

    for it in range(1, SOLVER_MAX_ITER + 1):
        pv, dpv, _ = present_value(layout, y)
        diff = pv - target_dirty
        if diff == 0:
            return y, it
        if diff > 0:
            lo = y  # price too high -> yield must rise
        else:
            hi = y
        y_new = y - diff / dpv if dpv != 0 else (lo + hi) / 2
        if not lo < y_new < hi:
            y_new = (lo + hi) / 2
        if abs(y_new - y) <= SOLVER_TOL or hi - lo <= SOLVER_TOL:
            return y_new, it
        y = y_new
    raise SolverError(f"{layout.bond_id}: yield solver did not converge")  # pragma: no cover


def yield_from_price(bond: FixedRateBond, settlement: date, price: object, *,
                     clean: bool = True) -> PricingResult:
    """Solve the yield for a quoted price (per 100 face) and return full analytics."""
    px = to_decimal(price)
    if not px.is_finite() or px <= 0:
        raise SolverError(f"{bond.bond_id}: quoted price must be > 0, got {px}")
    layout = build_layout(bond, settlement)
    y, iters = solve_yield(layout, _to_dirty_currency(layout, px, clean))
    return analytics_from_layout(layout, y, iters)


@precise
def _to_dirty_currency(layout: CashFlowLayout, price: Decimal, clean: bool) -> Decimal:
    amount = price * layout.face / HUNDRED
    return amount + layout.accrued if clean else amount

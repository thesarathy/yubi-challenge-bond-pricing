"""bondengine -- deterministic, high-throughput fixed-rate bond pricing."""

from .batch import BatchResult, PricingRequest, QuoteType, price_batch
from .calendars import BusinessCalendar, BusinessDayConvention
from .curve import ZeroCurve, price_from_curve, solve_z_spread
from .daycount import DayCount, year_fraction
from .errors import BondEngineError
from .instrument import CashFlow, FixedRateBond
from .pricing import PricingResult, price_from_yield, yield_from_price
from .schedule import StubType, generate_schedule

__version__ = "1.0.0"

__all__ = [
    "BatchResult", "BondEngineError", "BusinessCalendar", "BusinessDayConvention", "CashFlow",
    "DayCount", "FixedRateBond", "PricingRequest", "PricingResult", "QuoteType", "StubType",
    "ZeroCurve", "generate_schedule", "price_batch", "price_from_curve", "price_from_yield",
    "solve_z_spread", "year_fraction", "yield_from_price", "__version__",
]

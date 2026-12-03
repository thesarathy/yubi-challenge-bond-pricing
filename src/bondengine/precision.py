"""Single source of truth for Decimal arithmetic settings.

All reference-engine arithmetic runs inside :data:`CONTEXT` (34 significant
digits = IEEE 754 decimal128, banker's rounding, traps on invalid operations).
Because Python's ``decimal`` module is a correctly rounded software
implementation, results are identical on every CPU / OS.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import ParamSpec, TypeVar

PRECISION = 34
CONTEXT = Context(
    prec=PRECISION,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)

P = ParamSpec("P")
R = TypeVar("R")


def precise(fn: Callable[P, R]) -> Callable[P, R]:
    """Run ``fn`` inside the engine's Decimal context."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with localcontext(CONTEXT):
            return fn(*args, **kwargs)

    return wrapper


def to_decimal(value: object) -> Decimal:
    """Convert user input to Decimal *via str* so 0.1 stays 0.1."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))

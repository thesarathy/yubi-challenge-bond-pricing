"""CSV input/output.

Input rows that fail validation are *quarantined* (reported with line number
and reason) instead of aborting the run: one bad term sheet must never stop
the pricing of the other 99 999.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .batch import COLUMNS, BatchResult, PricingRequest, QuoteType
from .calendars import BusinessCalendar, BusinessDayConvention
from .curve import ZeroCurve
from .daycount import DayCount
from .errors import BondEngineError, MarketDataError
from .instrument import FixedRateBond
from .schedule import StubType

REQUIRED = ("bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency",
            "day_count", "settlement_date", "quote_type", "quote")
OPTIONAL_DEFAULTS = {"face": "100", "redemption": "100", "bdc": "FOLLOWING",
                     "eom": "true", "stub": "SHORT_FRONT"}


@dataclass(frozen=True)
class RowError:
    line: int
    bond_id: str
    error: str


def parse_date(raw: str) -> date:
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise BondEngineError(f"bad date {raw!r} (expected YYYY-MM-DD)") from exc


def parse_rate(raw: str) -> Decimal:
    """'0.0725', '7.25%' -> Decimal('0.0725')."""
    s = raw.strip()
    try:
        if s.endswith("%"):
            return Decimal(s[:-1].strip()) / Decimal(100)
        return Decimal(s)
    except InvalidOperation as exc:
        raise BondEngineError(f"bad number {raw!r}") from exc


def parse_decimal(raw: str) -> Decimal:
    try:
        value = Decimal(raw.strip())
    except InvalidOperation as exc:
        raise BondEngineError(f"bad number {raw!r}") from exc
    if not value.is_finite():
        raise BondEngineError(f"non-finite number {raw!r}")
    return value


def parse_bool(raw: str) -> bool:
    s = raw.strip().lower()
    if s in ("1", "true", "yes", "y"):
        return True
    if s in ("0", "false", "no", "n"):
        return False
    raise BondEngineError(f"bad boolean {raw!r}")


def parse_frequency(raw: str) -> int:
    s = raw.strip().upper()
    named = {"ANNUAL": 1, "SEMIANNUAL": 2, "SEMI-ANNUAL": 2, "QUARTERLY": 4, "MONTHLY": 12}
    if s in named:
        return named[s]
    try:
        return int(s)
    except ValueError as exc:
        raise BondEngineError(f"bad frequency {raw!r}") from exc


def row_to_request(row: dict[str, str], calendar: BusinessCalendar) -> PricingRequest:
    missing = [k for k in REQUIRED if not (row.get(k) or "").strip()]
    if missing:
        raise BondEngineError(f"missing required field(s): {', '.join(missing)}")
    get = lambda k: (row.get(k) or "").strip() or OPTIONAL_DEFAULTS[k]  # noqa: E731
    bond = FixedRateBond(
        bond_id=row["bond_id"].strip(),
        issue_date=parse_date(row["issue_date"]),
        maturity_date=parse_date(row["maturity_date"]),
        coupon_rate=parse_rate(row["coupon_rate"]),
        frequency=parse_frequency(row["frequency"]),
        day_count=DayCount.parse(row["day_count"]),
        face=parse_decimal(get("face")),
        redemption=parse_decimal(get("redemption")),
        bdc=BusinessDayConvention.parse(get("bdc")),
        eom=parse_bool(get("eom")),
        stub=StubType.parse(get("stub")),
        calendar=calendar,
    )
    qtype = QuoteType.parse(row["quote_type"])
    quote = parse_rate(row["quote"]) if qtype is QuoteType.YIELD else parse_decimal(row["quote"])
    return PricingRequest(bond, parse_date(row["settlement_date"]), qtype, quote)


def load_requests(path: Path, calendar: BusinessCalendar) -> tuple[list[PricingRequest], list[RowError]]:
    requests: list[PricingRequest] = []
    errors: list[RowError] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or ())
        absent = [k for k in REQUIRED if k not in header]
        if absent:
            raise MarketDataError(f"{path}: missing column(s) {absent}")
        for line, row in enumerate(reader, start=2):
            try:
                requests.append(row_to_request(row, calendar))
            except BondEngineError as exc:
                errors.append(RowError(line, (row.get("bond_id") or "").strip(),
                                       f"{type(exc).__name__}: {exc}"))
    return requests, errors


def load_holidays(path: Path | None, name: str = "CUSTOM") -> BusinessCalendar:
    if path is None:
        return BusinessCalendar()
    days = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            s = raw.split("#", 1)[0].strip().split(",")[0].strip()
            if s and s.lower() != "date":
                days.append(parse_date(s))
    return BusinessCalendar(name, days)


def load_curve(path: Path, valuation_date: date) -> ZeroCurve:
    pairs = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pairs.append((parse_decimal(row["tenor_years"]), parse_rate(row["zero_rate"])))
    return ZeroCurve.from_pairs(valuation_date, pairs)


def _fmt(x: float) -> str:
    return "" if math.isnan(x) else f"{x:.10f}"


def write_results(path: Path, requests: Sequence[PricingRequest], result: BatchResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "settlement_date", "quote_type", "quote", "status", *COLUMNS,
                    "solver_iterations", "error"])
        for i, req in enumerate(requests):
            err = result.errors[i]
            w.writerow([req.bond.bond_id, req.settlement.isoformat(), req.quote_type.value,
                        str(req.quote), "OK" if err is None else "ERROR",
                        *(_fmt(float(result.values[c][i])) for c in COLUMNS),
                        int(result.iterations[i]), err or ""])


def write_row_errors(path: Path, errors: Iterable[RowError]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["line", "bond_id", "error"])
        for e in errors:
            w.writerow([e.line, e.bond_id, e.error])

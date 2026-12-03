"""High-throughput vectorised pricing engine (NumPy float64).

Pipeline
--------
1. **Layout** (per bond, Decimal, cached): schedule -> remaining cash flows ->
   (amount, time-in-periods) pairs plus accrued interest.  This is exact and
   shared with the reference engine, so conventions are implemented once.
2. **Pack** layouts into dense ``(rows, max_flows)`` matrices, zero-padded.
3. **Kernel**: PV / dPV / d2PV for all rows at once; a vectorised safeguarded
   Newton solver for price -> yield.

Determinism guarantees
----------------------
* Cash flows are accumulated column by column in a fixed order, so zero
  padding (whose width depends on the other bonds in a chunk) adds exact
  zeros and never changes a row's result.
* Solver updates are row-local and converged rows are frozen, so a row's
  result does not depend on which other rows share its chunk.

Together these make the output bit-identical regardless of chunk size, row
order or worker count -- asserted in ``tests/test_batch.py``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum
from functools import lru_cache

import numpy as np

from .errors import BondEngineError, ConventionError
from .instrument import FixedRateBond
from .pricing import YIELD_FLOOR, CashFlowLayout, build_layout

SOLVER_MAX_ITER = 100
SOLVER_TOL = 1e-15
MAX_YIELD = 1024.0


class QuoteType(str, Enum):
    YIELD = "YIELD"
    CLEAN_PRICE = "CLEAN_PRICE"
    DIRTY_PRICE = "DIRTY_PRICE"

    @classmethod
    def parse(cls, raw: str) -> "QuoteType":
        key = raw.strip().upper().replace(" ", "_")
        key = {"YTM": "YIELD", "PRICE": "CLEAN_PRICE", "CLEAN": "CLEAN_PRICE",
               "DIRTY": "DIRTY_PRICE"}.get(key, key)
        try:
            return cls(key)
        except ValueError as exc:
            raise ConventionError(f"unknown quote type {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class PricingRequest:
    bond: FixedRateBond
    settlement: date
    quote_type: QuoteType
    quote: Decimal  # yield as decimal, or price per 100 face


COLUMNS = ("ytm", "clean_price", "dirty_price", "accrued", "macaulay_duration",
           "modified_duration", "convexity", "dv01", "yield_elasticity")


@dataclass
class BatchResult:
    bond_ids: list[str]
    values: dict[str, np.ndarray]
    iterations: np.ndarray
    errors: list[str | None] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.bond_ids)

    @property
    def ok(self) -> np.ndarray:
        return np.array([e is None for e in self.errors], dtype=bool)


@lru_cache(maxsize=131_072)
def cached_layout(bond: FixedRateBond, settlement: date) -> CashFlowLayout:
    return build_layout(bond, settlement)


@dataclass(frozen=True)
class Packed:
    amounts: np.ndarray  # (m, n)
    times: np.ndarray    # (m, n)  coupon periods; padded with 0
    freq: np.ndarray     # (m,)
    face: np.ndarray     # (m,)
    accrued: np.ndarray  # (m,)
    count: np.ndarray    # (m,) number of real (unpadded) cash flows

    def take(self, idx: np.ndarray) -> "Packed":
        return Packed(take_rows(self.amounts, idx), take_rows(self.times, idx), self.freq[idx],
                      self.face[idx], self.accrued[idx], self.count[idx])


def take_rows(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Row subset of a column-major matrix that stays column-major (one copy)."""
    return a.T[:, idx].T


def pack(layouts: Sequence[CashFlowLayout]) -> Packed:
    m = len(layouts)
    n = max((len(lay.amounts) for lay in layouts), default=0)
    amounts = np.zeros((m, n), order="F")
    times = np.zeros((m, n), order="F")
    for i, lay in enumerate(layouts):
        k = len(lay.amounts)
        amounts[i, :k] = [float(a) for a in lay.amounts]
        times[i, :k] = [float(t) for t in lay.times]
    return Packed(
        amounts=amounts,
        times=times,
        freq=np.array([lay.frequency for lay in layouts], dtype=float),
        face=np.array([float(lay.face) for lay in layouts]),
        accrued=np.array([float(lay.accrued) for lay in layouts]),
        count=np.array([len(lay.amounts) for lay in layouts], dtype=np.int64),
    )


def pv_kernel(amounts: np.ndarray, times: np.ndarray, freq: np.ndarray,
              y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised (PV, dPV/dy, d2PV/dy2) for every row.  Requires 1 + y/f > 0.

    Mirrors the reference engine: one fractional power per row
    (``v**t0``), then each later discount factor is ``df *= v``.  That is a
    single multiply per cash flow instead of an ``exp`` call, and the
    column-major layout makes every column slice a contiguous vector.
    """
    a_cols = np.asfortranarray(amounts)
    t_cols = np.asfortranarray(times)
    v = 1.0 / (1.0 + y / freq)
    pv = np.zeros_like(y)
    s1 = np.zeros_like(y)
    s2 = np.zeros_like(y)
    if a_cols.shape[1] == 0:
        return pv, s1, s2
    df = np.power(v, t_cols[:, 0])
    for j in range(a_cols.shape[1]):  # fixed accumulation order => deterministic
        if j:
            df *= v
        t = t_cols[:, j]
        a_df = a_cols[:, j] * df
        pv += a_df
        s1 += a_df * t
        s2 += a_df * t * (t + 1.0)
    return pv, -s1 * v / freq, s2 * v * v / (freq * freq)


def solve_yields(p: Packed, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised safeguarded Newton.  Returns (yield, iterations, failed_mask)."""
    m = target.shape[0]
    lo = np.full(m, float(YIELD_FLOOR))
    hi = np.ones(m)
    failed = ~(target > 0) | ~np.isfinite(target)
    # Yield is undefined when every remaining flow is at time 0 (30/360 30th->31st).
    failed |= p.times[np.arange(m), np.maximum(p.count - 1, 0)] == 0

    pv_lo = pv_kernel(p.amounts, p.times, p.freq, lo)[0]
    failed |= pv_lo < target
    grow = ~failed & (pv_kernel(p.amounts, p.times, p.freq, hi)[0] > target)
    while grow.any():
        hi[grow] *= 2.0
        too_big = grow & (hi > MAX_YIELD)
        failed |= too_big
        grow &= ~too_big
        if grow.any():
            idx = np.nonzero(grow)[0]
            still = pv_kernel(take_rows(p.amounts, idx), take_rows(p.times, idx), p.freq[idx],
                              hi[idx])[0] > target[idx]
            grow[idx] = still

    # Approximate-YTM initial guess, clamped into the bracket.
    # Sequential column sum (not ndarray.sum, whose pairwise grouping depends on
    # the padded width) keeps the guess -- and hence the result -- chunk-invariant.
    total = np.zeros(m)
    for j in range(p.amounts.shape[1]):
        total += p.amounts[:, j]
    last = np.maximum(p.count - 1, 0)
    redemption = p.amounts[np.arange(m), last]
    years = np.maximum(p.times[np.arange(m), last] / p.freq, 1e-9)
    coupon_pa = (total - redemption) / years
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (coupon_pa + (redemption - target) / years) / ((redemption + target) / 2.0)
    bad = ~((y > lo) & (y < hi)) | ~np.isfinite(y)
    y = np.where(bad, (lo + hi) / 2.0, y)

    iters = np.zeros(m, dtype=np.int64)
    active = ~failed
    for it in range(1, SOLVER_MAX_ITER + 1):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        yi = y[idx]
        if idx.size == m:  # avoid copying the matrices while every row is active
            pv, dpv, _ = pv_kernel(p.amounts, p.times, p.freq, yi)
        else:
            pv, dpv, _ = pv_kernel(take_rows(p.amounts, idx), take_rows(p.times, idx), p.freq[idx], yi)
        diff = pv - target[idx]
        lo_i = np.where(diff > 0, yi, lo[idx])
        hi_i = np.where(diff > 0, hi[idx], yi)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = yi - diff / dpv
        outside = ~((y_new > lo_i) & (y_new < hi_i)) | ~np.isfinite(y_new)
        y_new = np.where(outside, (lo_i + hi_i) / 2.0, y_new)
        exact = diff == 0
        y_new = np.where(exact, yi, y_new)
        done = exact | (np.abs(y_new - yi) <= SOLVER_TOL) | ((hi_i - lo_i) <= SOLVER_TOL)
        lo[idx], hi[idx], y[idx] = lo_i, hi_i, y_new
        iters[idx] = it
        active[idx[done]] = False
    failed |= active  # did not converge within the cap
    return y, iters, failed


def _price_chunk(requests: Sequence[PricingRequest]) -> BatchResult:
    m = len(requests)
    errors: list[str | None] = [None] * m
    layouts: list[CashFlowLayout] = []
    rows: list[int] = []
    for i, req in enumerate(requests):
        try:
            layouts.append(cached_layout(req.bond, req.settlement))
            rows.append(i)
        except BondEngineError as exc:
            errors[i] = f"{type(exc).__name__}: {exc}"

    values = {c: np.full(m, np.nan) for c in COLUMNS}
    iterations = np.zeros(m, dtype=np.int64)
    ids = [r.bond.bond_id for r in requests]
    if not rows:
        return BatchResult(ids, values, iterations, errors)

    p = pack(layouts)
    sub = [requests[i] for i in rows]
    quote = np.array([float(r.quote) for r in sub])
    qtype = np.array([r.quote_type.value for r in sub])
    scale = p.face / 100.0

    y = np.where(qtype == QuoteType.YIELD.value, quote, np.nan)
    price_rows = np.nonzero(qtype != QuoteType.YIELD.value)[0]
    failed = np.zeros(len(sub), dtype=bool)
    failed |= (qtype == QuoteType.YIELD.value) & ~(np.isfinite(quote) & (quote > -0.99 * p.freq))
    it_sub = np.zeros(len(sub), dtype=np.int64)
    if price_rows.size:
        target = quote[price_rows] * scale[price_rows]
        clean_mask = qtype[price_rows] == QuoteType.CLEAN_PRICE.value
        target = np.where(clean_mask, target + p.accrued[price_rows], target)
        sub_p = p.take(price_rows)
        y_solved, its, fail = solve_yields(sub_p, target)
        fail |= ~(quote[price_rows] > 0)  # a non-positive quoted price is never valid
        y[price_rows] = y_solved
        it_sub[price_rows] = its
        failed[price_rows] |= fail

    y_eval = np.where(failed, 0.0, y)
    pv, d1, d2 = pv_kernel(p.amounts, p.times, p.freq, y_eval)
    modified = -d1 / pv
    out = {
        "ytm": y_eval,
        "clean_price": pv / scale - p.accrued / scale,
        "dirty_price": pv / scale,
        "accrued": p.accrued / scale,
        "macaulay_duration": modified * (1.0 + y_eval / p.freq),
        "modified_duration": modified,
        "convexity": d2 / pv,
        "dv01": -d1 * 1e-4 / scale,
        "yield_elasticity": -modified * y_eval,
    }
    rows_arr = np.array(rows)
    for c in COLUMNS:
        col = np.where(failed, np.nan, out[c])
        values[c][rows_arr] = col
    iterations[rows_arr] = it_sub
    for k, i in enumerate(rows):
        if failed[k]:
            errors[i] = "SolverError: quote outside solvable range or invalid yield"
    return BatchResult(ids, values, iterations, errors)


def _merge(parts: Sequence[BatchResult]) -> BatchResult:
    return BatchResult(
        bond_ids=[b for p in parts for b in p.bond_ids],
        values={c: np.concatenate([p.values[c] for p in parts]) if parts else np.array([])
                for c in COLUMNS},
        iterations=np.concatenate([p.iterations for p in parts]) if parts else np.array([], dtype=np.int64),
        errors=[e for p in parts for e in p.errors],
    )


def price_batch(requests: Sequence[PricingRequest], *, chunk_size: int = 4096,
                workers: int = 1) -> BatchResult:
    """Price ``requests`` in chunks, optionally across worker processes.

    Output order always matches input order.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    chunks = [requests[i:i + chunk_size] for i in range(0, len(requests), chunk_size)]
    if workers <= 1 or len(chunks) <= 1:
        return _merge([_price_chunk(c) for c in chunks])
    workers = min(workers, len(chunks), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return _merge(list(pool.map(_price_chunk, chunks)))

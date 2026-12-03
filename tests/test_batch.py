"""Vectorised engine: parity with the exact engine, determinism, isolation."""

import dataclasses
import random
from datetime import date
from decimal import Decimal as D

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.batch import COLUMNS, PricingRequest, QuoteType, price_batch
from bondengine.daycount import DayCount
from bondengine.datagen import random_requests
from bondengine.instrument import FixedRateBond
from bondengine.pricing import build_layout, price_from_yield, yield_from_price

from .conftest import bond_and_settlement, yields

UNIVERSE = random_requests(600, seed=2024, price_share=0.5)


def reference(req: PricingRequest):
    if req.quote_type is QuoteType.YIELD:
        return price_from_yield(req.bond, req.settlement, req.quote)
    return yield_from_price(req.bond, req.settlement, req.quote,
                            clean=req.quote_type is QuoteType.CLEAN_PRICE)


def test_parity_with_reference_engine_on_mixed_universe():
    res = price_batch(UNIVERSE)
    assert all(e is None for e in res.errors)
    for i, req in enumerate(UNIVERSE):
        ref = reference(req)
        assert abs(res.values["dirty_price"][i] - float(ref.dirty_price)) < 1e-9
        assert abs(res.values["ytm"][i] - float(ref.ytm)) < 1e-12
        assert abs(res.values["modified_duration"][i] - float(ref.modified_duration)) < 1e-9
        assert abs(res.values["convexity"][i] - float(ref.convexity)) < 1e-7 * max(1, float(ref.convexity))


@given(bond_and_settlement(), yields)
def test_parity_property(bs, y):
    bond, settle = bs
    req = PricingRequest(bond, settle, QuoteType.YIELD, y)
    res = price_batch([req])
    ref = price_from_yield(bond, settle, y)
    assert res.errors[0] is None
    assert abs(res.values["dirty_price"][0] - float(ref.dirty_price)) < 1e-9 * max(1, float(ref.dirty_price))


@given(bond_and_settlement(), yields)
def test_batch_price_yield_roundtrip(bs, y):
    bond, settle = bs
    assume(build_layout(bond, settle).times[-1] > 0)  # yield undefined otherwise
    priced = price_batch([PricingRequest(bond, settle, QuoteType.YIELD, y)])
    dirty = D(str(float(priced.values["dirty_price"][0])))
    back = price_batch([PricingRequest(bond, settle, QuoteType.DIRTY_PRICE, dirty)])
    assert back.errors[0] is None
    assert abs(back.values["ytm"][0] - float(y)) < 1e-11


def _bits(res):
    return {c: res.values[c].tobytes() for c in COLUMNS}


@pytest.mark.parametrize("chunk", [1, 7, 64, 599, 10_000])
def test_results_bit_identical_for_any_chunk_size(chunk):
    base = price_batch(UNIVERSE, chunk_size=4096)
    other = price_batch(UNIVERSE, chunk_size=chunk)
    assert _bits(base) == _bits(other)
    assert np.array_equal(base.iterations, other.iterations)


def test_results_independent_of_row_order():
    base = price_batch(UNIVERSE)
    perm = list(range(len(UNIVERSE)))
    random.Random(5).shuffle(perm)
    shuffled = price_batch([UNIVERSE[i] for i in perm])
    for c in COLUMNS:
        assert np.array_equal(shuffled.values[c], base.values[c][perm], equal_nan=True)


def test_multiprocess_matches_single_process():
    single = price_batch(UNIVERSE, chunk_size=100, workers=1)
    multi = price_batch(UNIVERSE, chunk_size=100, workers=3)
    assert _bits(single) == _bits(multi)
    assert single.errors == multi.errors


def test_bad_rows_are_isolated():
    good = UNIVERSE[:20]
    b0 = good[0].bond
    bad = [
        PricingRequest(b0, date(1900, 1, 1), QuoteType.YIELD, D("0.05")),           # settle < issue
        PricingRequest(b0, good[0].settlement, QuoteType.CLEAN_PRICE, D("-3")),     # negative price
        PricingRequest(b0, good[0].settlement, QuoteType.CLEAN_PRICE, D("1e12")),   # impossible price
        PricingRequest(b0, good[0].settlement, QuoteType.YIELD, D("-5")),           # yield < -f
    ]
    mixed = good[:10] + bad + good[10:]
    res = price_batch(mixed)
    clean = price_batch(good)
    errs = [e is not None for e in res.errors]
    assert errs == [False] * 10 + [True] * 4 + [False] * 10
    ok_rows = [i for i, e in enumerate(errs) if not e]
    for c in COLUMNS:
        assert np.array_equal(res.values[c][ok_rows], clean.values[c])
        assert np.all(np.isnan(res.values[c][10:14]))


def test_empty_batch():
    res = price_batch([])
    assert len(res) == 0 and all(len(v) == 0 for v in res.values.values())


def test_clean_and_dirty_quotes_agree():
    b = FixedRateBond("A", date(2020, 3, 1), date(2030, 3, 1), D("0.08"), 2, DayCount.ACT_ACT_ICMA)
    s = date(2026, 12, 4)
    ref = price_from_yield(b, s, D("0.071"))
    res = price_batch([
        PricingRequest(b, s, QuoteType.CLEAN_PRICE, ref.clean_price),
        PricingRequest(b, s, QuoteType.DIRTY_PRICE, ref.dirty_price),
    ])
    assert abs(res.values["ytm"][0] - 0.071) < 1e-13
    assert abs(res.values["ytm"][1] - 0.071) < 1e-13


def test_face_value_scaling_in_batch():
    b = UNIVERSE[0].bond
    big = dataclasses.replace(b, face=b.face * 1000)
    s = UNIVERSE[0].settlement
    res = price_batch([PricingRequest(b, s, QuoteType.YIELD, D("0.07")),
                       PricingRequest(big, s, QuoteType.YIELD, D("0.07"))])
    assert abs(res.values["clean_price"][0] - res.values["clean_price"][1]) < 1e-10


@given(st.lists(st.sampled_from(range(len(UNIVERSE))), min_size=1, max_size=40))
def test_any_subset_matches_full_run(rows):
    full = price_batch(UNIVERSE)
    sub = price_batch([UNIVERSE[i] for i in rows])
    for c in COLUMNS:
        assert np.array_equal(sub.values[c], full.values[c][rows])


def test_stress_large_universe_converges():
    reqs = random_requests(5_000, seed=99, price_share=1.0)
    res = price_batch(reqs)
    assert res.ok.all()
    assert res.iterations.max() <= 20
    # every quoted clean price is reproduced by the solved yield
    quoted = np.array([float(r.quote) for r in reqs])
    assert np.max(np.abs(res.values["clean_price"] - quoted)) < 1e-9

"""Day-count conventions against published reference values."""

from datetime import date
from decimal import Decimal as D

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.daycount import DayCount, day_count_30_360, day_count_30e_360, year_fraction
from bondengine.errors import ConventionError

from .conftest import dates

# ISDA "EMU and market conventions" (1998) worked example: 1-Nov-2003 -> 1-May-2004
D1, D2 = date(2003, 11, 1), date(2004, 5, 1)


def test_isda_example_act_act_isda():
    expected = D(61) / D(365) + D(121) / D(366)  # ISDA publishes 0.497724380567
    assert year_fraction(DayCount.ACT_ACT_ISDA, D1, D2) == expected
    assert round(expected, 12) == D("0.497724380567")


def test_isda_example_act_act_icma():
    yf = year_fraction(DayCount.ACT_ACT_ICMA, D1, D2, ref_start=D1, ref_end=D2, frequency=2)
    assert yf == D("0.5")


def test_isda_example_simple_conventions():
    assert year_fraction(DayCount.ACT_365F, D1, D2) == D(182) / D(365)
    assert year_fraction(DayCount.ACT_360, D1, D2) == D(182) / D(360)
    assert year_fraction(DayCount.THIRTY_360, D1, D2) == D("0.5")
    assert year_fraction(DayCount.THIRTY_E_360, D1, D2) == D("0.5")


@pytest.mark.parametrize(
    "d1,d2,bond_basis,eurobond",
    [
        # 30/360 Bond Basis only rolls D2=31 when D1 is 30/31; 30E/360 always does.
        (date(2024, 1, 31), date(2024, 3, 31), 60, 60),
        (date(2024, 1, 15), date(2024, 3, 31), 76, 75),
        (date(2024, 2, 29), date(2024, 8, 31), 182, 181),
        (date(2023, 2, 28), date(2023, 8, 31), 183, 182),
        (date(2024, 12, 31), date(2025, 1, 31), 30, 30),
    ],
)
def test_thirty_360_variants(d1, d2, bond_basis, eurobond):
    assert day_count_30_360(d1, d2) == bond_basis
    assert day_count_30e_360(d1, d2) == eurobond


def test_act_act_isda_spans_multiple_years():
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2019, 7, 1), date(2025, 7, 1))
    expected = D(184) / D(365) + 5 + D(181) / D(365)  # 2020 + 2024 leap fully inside
    assert yf == expected


def test_icma_requires_reference_period():
    with pytest.raises(ConventionError):
        year_fraction(DayCount.ACT_ACT_ICMA, D1, D2)


@pytest.mark.parametrize("raw,expected", [
    ("act/365", DayCount.ACT_365F), ("30/360", DayCount.THIRTY_360),
    ("ACT/ACT", DayCount.ACT_ACT_ICMA), ("act/act isda", DayCount.ACT_ACT_ISDA),
    ("30E/360", DayCount.THIRTY_E_360), ("Actual/360", DayCount.ACT_360),
])
def test_parse_aliases(raw, expected):
    assert DayCount.parse(raw) is expected


def test_parse_rejects_unknown():
    with pytest.raises(ConventionError):
        DayCount.parse("ACT/999")


SIMPLE = [DayCount.ACT_360, DayCount.ACT_365F, DayCount.THIRTY_360,
          DayCount.THIRTY_E_360, DayCount.ACT_ACT_ISDA]


@given(st.sampled_from(SIMPLE), dates, dates)
def test_antisymmetric(dc, a, b):
    assert year_fraction(dc, a, b) == -year_fraction(dc, b, a)


@given(st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]),
       dates, dates, dates)
def test_actual_conventions_are_additive(dc, a, b, c):
    a, b, c = sorted((a, b, c))
    total = year_fraction(dc, a, b) + year_fraction(dc, b, c)
    assert abs(year_fraction(dc, a, c) - total) < D("1e-30")


@given(st.sampled_from(SIMPLE), dates, dates)
def test_monotone_non_negative(dc, a, b):
    a, b = sorted((a, b))
    assert year_fraction(dc, a, b) >= 0

"""CSV parsing, quarantine of bad rows, CLI end-to-end."""

import csv
import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest

from bondengine.calendars import BusinessCalendar
from bondengine.cli import main
from bondengine.errors import BondEngineError
from bondengine.io import load_requests, parse_frequency, parse_rate

ROOT = Path(__file__).resolve().parents[1]
HEADER = "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,settlement_date,quote_type,quote\n"


def write(tmp_path, body, name="in.csv"):
    p = tmp_path / name
    p.write_text(HEADER + body)
    return p


def test_parse_helpers():
    assert parse_rate("7.25%") == D("0.0725")
    assert parse_rate(" 0.0725 ") == D("0.0725")
    assert parse_frequency("semiannual") == 2
    with pytest.raises(BondEngineError):
        parse_rate("abc")


def test_bad_rows_quarantined_good_rows_kept(tmp_path):
    p = write(tmp_path,
              "OK1,2020-01-01,2030-01-01,0.07,2,30/360,2026-12-04,YIELD,0.07\n"
              "BAD1,2020-01-01,2030-01-01,0.07,2,XYZ,2026-12-04,YIELD,0.07\n"
              "BAD2,2020-01-01,2030-01-01,0.07,2,30/360,2026-12-04,YIELD,\n"
              "BAD3,2020-01-01,2030-01-01,0.07,2,30/360,2026-12-04,BID,0.07\n"
              "BAD4,not-a-date,2030-01-01,0.07,2,30/360,2026-12-04,YIELD,0.07\n"
              "OK2,2020-01-01,2030-01-01,7%,2,30/360,2026-12-04,PRICE,101.5\n")
    reqs, errs = load_requests(p, BusinessCalendar())
    assert [r.bond.bond_id for r in reqs] == ["OK1", "OK2"]
    assert [e.bond_id for e in errs] == ["BAD1", "BAD2", "BAD3", "BAD4"]
    assert [e.line for e in errs] == [3, 4, 5, 6]


def test_missing_column_is_fatal(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("bond_id,issue_date\nA,2020-01-01\n")
    with pytest.raises(BondEngineError):
        load_requests(p, BusinessCalendar())


def test_holiday_file_parsing(tmp_path):
    from bondengine.io import load_holidays
    p = tmp_path / "h.csv"
    p.write_text("# comment\ndate\n2026-12-25\n\n2027-01-01 # new year\n")
    cal = load_holidays(p)
    assert not cal.is_business_day(date(2026, 12, 25))
    assert not cal.is_business_day(date(2027, 1, 1))


def test_cli_price(tmp_path, capsys):
    # settlement on a coupon date => a bond yielding its coupon is exactly at par
    p = write(tmp_path, "OK1,2020-01-01,2030-01-01,0.07,2,30/360,2026-07-01,YIELD,0.07\n")
    out = tmp_path / "out.csv"
    assert main(["price", "--input", str(p), "--output", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert rows[0]["status"] == "OK"
    assert abs(float(rows[0]["clean_price"]) - 100) < 1e-9


def test_cli_generate_then_price(tmp_path):
    gen = tmp_path / "g.csv"
    assert main(["generate", "--rows", "50", "--output", str(gen)]) == 0
    out = tmp_path / "r.csv"
    assert main(["price", "--input", str(gen), "--output", str(out), "--chunk-size", "7"]) == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 50 and all(r["status"] == "OK" for r in rows)


def test_cli_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "out"
    code = main(["run", "--out-dir", str(out), "--bench-rows", "500", "--parity-sample", "50"])
    assert code == 0
    report = json.loads((out / "report.json").read_text())
    assert report["rows_rejected"] == 6
    assert all(v for k, v in report["invariants"].items() if isinstance(v, bool))
    assert report["parity"]["max_abs_price_diff_per_100"] < 1e-8
    rows = {r["bond_id"]: r for r in csv.DictReader((out / "results.csv").open())}
    assert abs(float(rows["EDGE-EXCEL-PRICE"]["clean_price"]) - 94.63436) < 5e-6
    assert abs(float(rows["EDGE-EXCEL-YIELD"]["ytm"]) - 0.065) < 5e-7
    assert rows["EDGE-ON-COUPON"]["accrued"].startswith("0.0000000000")
    assert rows["EDGE-IMPOSSIBLE-PX"]["status"] == "ERROR"
    assert rows["BAD-NEG-PRICE"]["status"] == "ERROR"

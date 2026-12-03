"""Regenerate data/sample_bonds.csv deterministically.

1 970 seeded synthetic rows + hand-written edge cases + deliberately invalid
rows (which the engine must quarantine, not crash on).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bondengine.datagen import random_requests, request_to_row  # noqa: E402
from bondengine.io import load_holidays  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count",
          "settlement_date", "quote_type", "quote", "face", "redemption", "bdc", "eom", "stub"]

EDGE = [
    # Excel PRICE() documentation example -> clean 94.63436
    ["EDGE-EXCEL-PRICE", "2007-11-15", "2017-11-15", "0.0575", "2", "30/360", "2008-02-15", "YIELD", "0.065"],
    # Excel YIELD() documentation example -> 6.5%
    ["EDGE-EXCEL-YIELD", "2006-11-15", "2016-11-15", "0.0575", "2", "30/360", "2008-02-15", "CLEAN_PRICE", "95.04287"],
    # Settlement exactly on a coupon date (accrued must be 0)
    ["EDGE-ON-COUPON", "2020-06-15", "2030-06-15", "0.0718", "2", "30/360", "2026-12-15", "YIELD", "0.0718"],
    # Settlement on issue date
    ["EDGE-ON-ISSUE", "2026-12-04", "2031-12-04", "0.0850", "1", "ACT/365F", "2026-12-04", "CLEAN_PRICE", "100"],
    # One day before maturity
    ["EDGE-LAST-DAY", "2021-12-05", "2026-12-05", "0.0900", "4", "ACT/365F", "2026-12-04", "YIELD", "0.07"],
    # Negative yield (EUR style)
    ["EDGE-NEG-YIELD", "2019-03-15", "2029-03-15", "0.0000", "1", "30E/360", "2026-12-04", "YIELD", "-0.0035"],
    # Zero coupon, priced at deep discount
    ["EDGE-ZERO-CPN", "2024-01-31", "2054-01-31", "0", "2", "ACT/ACT-ICMA", "2026-12-04", "CLEAN_PRICE", "18.25"],
    # Leap-day maturity, end-of-month rule
    ["EDGE-LEAP-EOM", "2023-08-31", "2028-02-29", "0.0650", "2", "ACT/ACT-ICMA", "2026-12-04", "YIELD", "0.066"],
    # Long first stub, quarterly
    ["EDGE-LONG-STUB", "2026-10-20", "2031-06-30", "0.1000", "4", "ACT/365F", "2026-12-04", "YIELD", "0.095", "1000", "100", "MODIFIED_FOLLOWING", "true", "LONG_FRONT"],
    # Premium bond quoted in percent notation, redemption at 101
    ["EDGE-PCT-INPUT", "2025-01-10", "2035-01-10", "9.5%", "2", "ACT/ACT-ISDA", "2026-12-04", "YIELD", "6.25%", "100", "101"],
    # Very long bond (40y G-Sec)
    ["EDGE-40Y", "2026-01-15", "2066-01-15", "0.0725", "2", "30/360", "2026-12-04", "YIELD", "0.0731"],
    # Price above what any yield > -99% can produce -> solver must refuse, not hang
    ["EDGE-IMPOSSIBLE-PX", "2025-01-01", "2027-01-01", "0.05", "2", "30/360", "2026-12-04", "CLEAN_PRICE", "1000000"],
]

BAD = [
    ["BAD-MAT-BEFORE-ISSUE", "2030-01-01", "2020-01-01", "0.07", "2", "30/360", "2026-12-04", "YIELD", "0.07"],
    ["BAD-DAYCOUNT", "2020-01-01", "2030-01-01", "0.07", "2", "ACT/999", "2026-12-04", "YIELD", "0.07"],
    ["BAD-SETTLE-AFTER-MAT", "2020-01-01", "2025-01-01", "0.07", "2", "30/360", "2026-12-04", "YIELD", "0.07"],
    ["BAD-FREQUENCY", "2020-01-01", "2030-01-01", "0.07", "3", "30/360", "2026-12-04", "YIELD", "0.07"],
    ["BAD-DATE", "2020-13-01", "2030-01-01", "0.07", "2", "30/360", "2026-12-04", "YIELD", "0.07"],
    ["BAD-NEG-PRICE", "2020-01-01", "2030-01-01", "0.07", "2", "30/360", "2026-12-04", "CLEAN_PRICE", "-5"],
    ["BAD-COUPON-AS-PCT", "2020-01-01", "2030-01-01", "7.25", "2", "30/360", "2026-12-04", "YIELD", "0.07"],
    ["", "2020-01-01", "2030-01-01", "0.07", "2", "30/360", "2026-12-04", "YIELD", ""],
]


def main() -> None:
    cal = load_holidays(ROOT / "data" / "holidays_in_sample.csv", "IN-SAMPLE")
    rows = [request_to_row(r) for r in random_requests(1970, seed=7, calendar=cal)]
    for raw in EDGE + BAD:
        rows.append(dict(zip(FIELDS, raw)))
    out = ROOT / "data" / "sample_bonds.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

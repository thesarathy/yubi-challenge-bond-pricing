# Defense Guide

Use this to prepare for the live review. Read it once, then work through
"Practice before the defense" at the end.

---

## 1. The 60-second pitch

> "I built a bond pricing engine with two layers. The **exact layer** uses
> Python `Decimal` with 34 digits for everything convention-related: day
> counts, coupon schedules, stubs, holidays, accrued interest. It is the
> source of truth, and its results are identical on every machine. The
> **throughput layer** is a vectorised NumPy port of just the discounting
> maths. It prices about 2 million bonds a second and is parity-tested
> against the exact layer to about 1e-12. Bad input rows are quarantined,
> never fatal. 113 tests, most of them property-based, prove the invariants:
> price⇄yield round trip, dirty = clean + accrued, monotone and convex price,
> greeks equal to finite differences, and bit-identical output however you
> chunk or parallelise the batch."

---

## 2. Concepts you must be able to explain

| Term | Plain explanation |
|---|---|
| **Face / par** | The amount repaid at maturity. Prices are quoted per 100 of face. |
| **Coupon** | Annual interest rate × face, paid `f` times a year (f = 1, 2, 4, 12). |
| **Day count** | Rule for turning two dates into a fraction of a year. 30/360 pretends every month has 30 days. ACT/365F uses actual days over 365. ACT/ACT-ICMA uses actual days over the actual length of the coupon period. |
| **Accrued interest** | Coupon earned by the seller since the last coupon date. The buyer pays it on top of the quoted price. |
| **Clean vs dirty price** | Clean is the quoted price. Dirty = clean + accrued, which is what actually changes hands. Dirty drops at each coupon date; clean doesn't jump. |
| **Yield to maturity (YTM)** | The single discount rate that makes the PV of all future cash flows equal the dirty price. |
| **Stub** | An irregular first period, when the issue date isn't on the regular coupon grid. A *short* stub is shorter than a normal period; a *long* stub merges it with the next period. |
| **End-of-month rule** | If the bond matures on the last day of a month, every coupon falls on a month end (28-Feb, 31-Aug…). |
| **Business-day convention** | What to do when a payment date is a holiday. FOLLOWING moves it to the next business day; MODIFIED_FOLLOWING does the same unless that crosses into a new month, in which case it moves back. |
| **Modified duration** | % price change for a 1-unit change in yield: −(1/P)·dP/dy. |
| **Convexity** | The curvature of the price/yield curve: (1/P)·d²P/dy². |
| **DV01** | Price change for a 1 basis point (0.01%) yield move. |
| **Yield elasticity** | (dP/P)/(dy/y) = −D_mod·y. This is how "price elasticity" in the brief was interpreted. |
| **Z-spread** | The constant spread added to a zero curve that reproduces the market price. It measures credit and liquidity premium. |

---

## 3. Where everything lives

| If they ask about… | File | Key function |
|---|---|---|
| Day counts | `src/bondengine/daycount.py` | `year_fraction`, `day_count_30_360` |
| Holidays / adjustments | `src/bondengine/calendars.py` | `BusinessCalendar.adjust` |
| Coupon dates / stubs | `src/bondengine/schedule.py` | `generate_schedule`, `periods_between` |
| Coupons / accrued | `src/bondengine/instrument.py` | `cashflows`, `accrued_interest` |
| Price / yield / greeks (exact) | `src/bondengine/pricing.py` | `present_value`, `solve_yield` |
| Fast batch engine | `src/bondengine/batch.py` | `pv_kernel`, `solve_yields`, `price_batch` |
| Zero curve / Z-spread | `src/bondengine/curve.py` | `price_from_curve`, `solve_z_spread` |
| CSV input / quarantine | `src/bondengine/io.py` | `load_requests` |

---

## 4. Likely questions and strong answers

**Q: Why `Decimal` instead of float?**
Floats can't represent 0.1 exactly, and the rounding depends on the order of
operations. Financial conventions need exact, auditable numbers: accrued
interest must match a counterparty to the paisa. `Decimal` is correctly
rounded in software, so the result is the same on every CPU. The cost is
speed, which is why the batch layer exists.

**Q: Then isn't the batch engine imprecise?**
It only does discounting, on cash flows that the exact layer already
computed. Every `make run` re-prices 300 random rows exactly and reports the
maximum difference, about 1e-12 per 100 face, which is far below a market
tick (0.0025). If parity ever breaks, the run returns FAIL.

**Q: How does the yield solver work? Can it fail?**
Newton–Raphson using the analytic derivative, inside a bracket [lo, hi].
PV is strictly decreasing and convex in yield, so the root is unique. If a
Newton step leaves the bracket, it bisects instead, so it always converges
(4 iterations on average, 7 at most). Impossible prices, e.g. one needing a
yield below −99%, raise a clear `SolverError`; they never loop forever.

**Q: How did you make the batch output bit-identical across chunk sizes?**
Three things:
1. Cash flows are summed column by column in a fixed order, so the zero padding (whose width depends on the other bonds in a chunk) only ever adds exact zeros.
2. Rows that have converged are frozen, so a row's iterations never depend on its neighbours.
3. No `ndarray.sum`, because NumPy's pairwise summation groups terms differently depending on array length.

`test_results_bit_identical_for_any_chunk_size` proves it.

**Q: Why generate the schedule backward from maturity?**
It's the market standard: maturity is the fixed anchor and any irregularity
goes at the front as a stub. Each date is computed directly as
`maturity − j × months`, never by stepping from the previous date. Stepping
loses the 31st forever (31-Mar → 30-Sep → 30-Mar).

**Q: Why doesn't a bond priced at its coupon rate come out at exactly 100 under ACT/360?**
Under ACT/360 each coupon is rate × actual days / 360. A 184-day half year
pays more than c/2, so the bond is worth slightly more than par. Under
30/360 and ACT/ACT-ICMA every regular coupon is exactly c/f, so it prices
at exactly 100. A test covers both cases.

**Q: What does "price elasticity of demand" mean for a bond?**
I interpreted it as the sensitivity of price to yield, which is what moves
demand for a bond. The engine outputs modified duration, convexity, DV01 and
yield elasticity (dP/P)/(dy/y). If they meant a demand curve
(volume vs price), say it would be a new module: price impact as a function
of order size relative to average daily volume.

**Q: What breaks at 10× scale?**
Building schedules and cash flows in Python takes about 556 µs per bond,
which is the bottleneck. The fixes:
- **Precompute:** static data rarely changes, so build layouts once at start of day; they're already LRU-cached.
- **Parallelise:** shard across processes with `--workers`; the output stays identical.
- **Port the hot path:** move layout building to Rust or Cython.
- **Reduce padding:** bucket rows by cash-flow count.

**Q: How do you handle bad data?**
Every input error is a subclass of `BondEngineError`.
- **Parsing errors** (bad date, unknown day count, coupon given as 7.25 instead of 0.0725) go to `rejected_rows.csv` with the line number and reason.
- **Pricing errors** (settlement after maturity, impossible price) mark only that row as ERROR.

The other rows are unaffected, and a test proves this.

**Q: Concurrency?**
All pricing functions are pure: no shared mutable state, and frozen
dataclasses. `price_batch(workers=N)` uses a process pool over chunks.
Processes rather than threads because the Python parts hold the GIL. The
output is bit-identical to a single process, which a test checks.

**Q: Did testing find anything surprising?**
Yes. The 2,000-case soak run found that 30/360 Bond Basis counts 30-Mar →
31-Mar as **0 days**. If you settle on the 30th and the only remaining cash
flow is on the 31st, the time to that payment is 0, so the price doesn't
depend on yield at all. The yield is mathematically undefined, and the solver
would have divided by zero. It now raises a clear `SolverError` in both
engines, and `test_thirty_360_zero_time_quirk_is_handled` pins the
behaviour. This is a good story to tell: it shows why property-based testing
beats hand-picked examples.

---

## 5. Live-change drills

They will probably ask you to change something live. Practise these:

1. **"Add a new day count, e.g. ACT/364."**
   - Add `ACT_364 = "ACT/364"` to `DayCount` and an alias in `_ALIASES`.
   - Add an `if dc is DayCount.ACT_364: return Decimal(days) / Decimal(364)` branch in `year_fraction`.
   - Add a test.
2. **"Settlement should be T+1 from a trade date."**
   - Accept a `trade_date` column in `io.row_to_request`.
   - Compute `settlement = calendar.add_business_days(trade_date, 1)` (the function already exists).
3. **"Support ex-coupon / record dates."**
   - In `pricing.build_layout`: if settlement falls within N days before the next coupon, drop that coupon from the cash flows and make accrued negative.
4. **"Add a callable bond (yield-to-worst)."**
   - Price a yield to each call date (treat the call date as maturity with redemption = call price) and take the minimum.
5. **"Make the solver faster."**
   - Use the previous day's yield as the initial guess (warm start).
   - Or use Halley's method: the second derivative is already computed.

---

## 6. Practice before the defense

Run these, read the output, and be able to explain each section:

```bash
make run
```

```bash
make test
```

```bash
PYTHONPATH=src python -m bondengine generate --rows 10 --output /tmp/ten.csv
```

```bash
PYTHONPATH=src python -m bondengine price --input /tmp/ten.csv --output /tmp/ten_out.csv
```

Then open `out/results.csv` and pick one bond to check by hand:
- Accrued = coupon × face × day-count fraction since the last coupon.
- Dirty − clean = accrued.

Finally, read `pricing.py` top to bottom. It's about 200 lines and is the heart of the engine.

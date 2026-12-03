# Yubi Engineering Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput pricing engine for fixed-rate bonds:
term-sheet conventions, day counts, coupon schedules, accrued interest,
price ⇄ yield, risk analytics (duration, convexity, DV01, yield elasticity),
zero-curve valuation and Z-spread.

```bash
make run
```

That single command builds the container and prices the sample universe
end to end in **≈40 s** (cold build ≈15 s + run ≈25 s on a 4-vCPU VM). It
writes `out/results.csv`, `out/rejected_rows.csv` and `out/report.json`, and
exits non-zero if any invariant or parity check fails.

| Command | What it does |
|---|---|
| `make run` | Docker build + end-to-end run on `data/sample_bonds.csv` |
| `make test` | Full automated suite (113 tests) inside the container |
| `make local` / `make local-test` | Same without Docker (Python ≥ 3.11, `pip install --no-deps --require-hashes -r requirements.lock`) |
| `make soak` | Property tests with 2,000 generated cases per invariant |
| `make bench` | Benchmarks on 100,000 synthetic bonds |
| `docker run --rm -v $PWD:/w yubi-bond-engine:1.0.0 price --input /w/my.csv --output /w/out.csv` | Price your own file |

---

## Architecture & execution flow

```
 CSV term sheets + quotes ──► io.py ──► PricingRequest[]      (bad rows quarantined, never fatal)
                                 │
                                 ▼
 ┌──────────────── exact layer (Python Decimal, 34 digits, deterministic) ────────────────┐
 │ daycount.py   30/360 · 30E/360 · ACT/360 · ACT/365F · ACT/ACT-ISDA · ACT/ACT-ICMA        │
 │ calendars.py  holidays + FOLLOWING / MODIFIED_FOLLOWING / PRECEDING / MODIFIED_PRECEDING │
 │ schedule.py   backward-from-maturity schedule, short/long front stubs, end-of-month rule │
 │ instrument.py FixedRateBond → coupons, payment dates, accrued interest                   │
 │ pricing.py    layout: remaining cash flows + time in coupon periods (t0, t0+1, …)        │
 │               reference engine: price⇄yield, safeguarded Newton, analytic greeks         │
 └───────────────────────────────────────┬────────────────────────────────────────────────┘
                                         │ layouts (LRU-cached per bond × settlement)
                                         ▼
 ┌──────────────── throughput layer (NumPy float64, batch.py) ────────────────────────────┐
 │ pack → dense column-major (rows × flows) matrices                                      │
 │ pv_kernel: PV, dPV/dy, d²PV/dy² for every row at once                                   │
 │ solve_yields: vectorised Newton + bisection fallback, converged rows frozen             │
 │ chunking + optional process pool — output bit-identical for any chunk size / workers    │
 └───────────────────────────────────────┬────────────────────────────────────────────────┘
                                         ▼
     results.csv · rejected_rows.csv · report.json (parity, invariants, curve, benchmarks)
```

**Why two engines?** Conventions are implemented once, in exact arithmetic.
The float kernel only does discounting, and it is continuously
parity-tested against the Decimal engine (max difference ≈ 1e-12 per 100
face). You get the speed of vectorised floats and the auditability of
decimal arithmetic.

### `make run` stages

1. Load `data/sample_bonds.csv` (1,990 rows: 1,970 synthetic, 12 hand-written edge cases, 8 deliberately invalid). Six invalid rows are rejected at parse; the other two, plus one impossible-price edge case, fail at pricing with a clear error.
2. Batch-price every valid row (yield → price, or clean/dirty price → yield).
3. Re-price a random 300-row sample with the exact Decimal engine and report the maximum difference.
4. Check invariants on every output row: dirty = clean + accrued, positive duration/convexity/DV01, every quoted price reproduced.
5. Value INR bonds on a zero curve (`data/zero_curve_inr.csv`) and solve their Z-spreads.
6. Benchmarks: kernel throughput, solver iterations, reference-engine latency percentiles.

### Pricing convention

```
Dirty = Σ CFₖ · v^(t₀ + k),   v = 1 / (1 + y/f)
```

`t₀` is the number of *notional* coupon periods from settlement to the next
coupon (a fraction, or more than 1 inside a long first stub).
`Clean = Dirty − Accrued`. For regular periods this is the ICMA "street"
convention, the same one Excel `PRICE`/`YIELD` use. Both documented Excel
examples are reproduced in the tests (94.63436 and 6.5%).

Price sensitivity ("price elasticity"):

| Output | Meaning |
|---|---|
| `macaulay_duration` | PV-weighted average time to cash flows (years) |
| `modified_duration` | −(1/P)·dP/dy |
| `convexity` | (1/P)·d²P/dy² |
| `dv01` | price change per 1 bp, per 100 face |
| `yield_elasticity` | (dP/P)/(dy/y) = −D_mod·y |

---

## Input format

`bond_id, issue_date, maturity_date, coupon_rate, frequency, day_count,
settlement_date, quote_type, quote` plus optional `face, redemption, bdc,
eom, stub`.

* Rates are decimals (`0.0725`) or percentages (`7.25%`).
* `frequency` is 1/2/4/12 or a name (`semiannual`).
* `quote_type` is `YIELD`, `CLEAN_PRICE` or `DIRTY_PRICE`. Prices are per 100 face.
* Invalid rows are written to `rejected_rows.csv` with their line number and reason. Rows that parse but can't be priced (e.g. a price that needs a yield below −99%) get `status=ERROR` in `results.csv`. Neither stops the run.

## Repository layout

```
src/bondengine/   daycount · calendars · schedule · instrument · pricing · batch · curve · io · datagen · bench · cli
tests/            113 tests: unit, published reference values, edge cases, Hypothesis property/invariant tests
data/             sample_bonds.csv · holidays_in_sample.csv · zero_curve_inr.csv
scripts/          make_sample_data.py (regenerates the sample deterministically)
docs/DEFENSE.md   design rationale and likely review questions
Dockerfile        digest-pinned python:3.13.1-slim, hash-locked deps, non-root
requirements.lock every dependency (incl. transitive) pinned with sha256 for amd64 + arm64
```

Sample holidays are fixed-date Indian national holidays only, and the zero
curve is illustrative. Replace both with official data in production.

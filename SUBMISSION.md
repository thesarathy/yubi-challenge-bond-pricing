- **Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
- **Candidate Name:** Sarathy S P
- **Institution & Roll Identifier:** VIT-AP University | 23BCE7416
- **GitHub Repository Link:** https://github.com/thesarathy/bond-pricing
- **Target Commit Hash:** `687e3b6` (code freeze; later commits change only this file)

### 1. Problem Definition
Turn a term sheet and a market quote into price, yield and risk, reproducibly (same input gives the same bits on any machine) and fast enough for a full book. The hard part is conventions: day counts, stubs, month-end rolls and holidays decide the cash flows, and a one-day error is a pricing error.

### 2. Solution Approach with Use Case
1. A desk supplies a CSV of bonds and quotes (yield, clean or dirty price).
2. Rows are validated. Bad rows go to `rejected_rows.csv` with line and reason; they never stop the run.
3. Price ⇄ yield, accrued, duration, convexity, DV01, yield elasticity and Z-spread go to `results.csv`.
4. Each run re-prices a sample exactly, checks invariants and prints PASS/FAIL.

**Trade-off:** conventions live once, in exact `Decimal`. Only discounting is ported to vectorised NumPy (~300× faster), and that port is parity-tested.

### 3. User Interface
CLI (`run`, `price`, `bench`, `generate`) with CSV in and CSV/JSON out, which suits batch pipelines.

### 4. System Architecture & Technical Approach
**Formulation:** `Dirty = Σ CFₖ·v^(t₀+k)`, `v = 1/(1+y/f)`, where t₀ counts notional coupon periods to the next coupon (handles short and long stubs; matches Excel `PRICE`/`YIELD`). "Price elasticity" is read as yield sensitivity: modified duration, convexity, DV01 and `(dP/P)/(dy/y) = −D·y`.

**Algorithms:** schedules are generated backward, with each date computed from maturity so month-end coupons never drift. Yields come from bracketed Newton with a bisection fallback, which always converges because PV is monotone and convex (4.0 iterations on average).

**Data structures:** frozen, hashable dataclasses with an LRU cache of cash-flow layouts per (bond, settlement). Batches use dense column-major matrices, so each column is contiguous and each discount factor is one multiply.

### 5. Invariants, Concurrency & Edge Conditions
113 tests; Hypothesis generates random bonds across all conventions. Each test enforces an invariant:
- yield → price → yield within 1e-15
- dirty = clean + accrued; 0 ≤ accrued ≤ current coupon
- price strictly decreasing and convex in yield
- analytic greeks equal finite differences
- cash flows conserved; exact face-value scaling
- **bit-identical** batch output for any chunk size, row order, worker count or subset (fixed-order accumulation, frozen converged rows)
- batch vs exact engine ≤1e-9 per 100

**Edge cases:** settlement on a coupon, issue or last day; leap-day/month-end maturities; long stubs; zero coupons; negative yields; non-par redemption; impossible prices (error, no hang); malformed CSV; 5,000-bond stress test. A 2,000-case soak found a 30/360 quirk (30th→31st = 0 days leaves yield undefined); it now raises a clear error.

### 6. Empirical Benchmarks
Docker, Python 3.13.1, NumPy 2.5.3, shared 4-vCPU x86_64 VM; 20,000 seeded bonds (≤80 flows), best of 5.

| Metric | Result |
|---|---|
| Kernel price-from-yield | 2.36M bonds/s |
| Kernel yield-from-price | 149k bonds/s, 4.03 iterations mean (max 7) |
| Exact engine | price p50 128 µs / p99 320 µs; yield p50 667 µs / p99 1.7 ms |
| Parity (300 random rows) | 6.8e-13 per 100; 2.1e-11 bp |
| End to end, 5k bonds | 1.9 s cold, 0.14 s warm |
| Reference values | ISDA day-count example; Excel 94.63436 / 6.5% |

### 7. Trade-Off Analysis & Scalability Limits
- Decimal is exact but slow; float is fast. Kept both, with continuous parity checks.
- Dense padding gives contiguous vector maths but wastes memory on mixed tenors.
- A fixed-order loop instead of `ndarray.sum` is slightly slower but bit-reproducible.

**10× bottleneck:** schedule and cash-flow building in Python (~556 µs/bond); 1M bonds would take ~9 min on one core. Remediation: precompute layouts at start of day (static data rarely changes), shard across processes (already supported, identical output), port layout to Rust, bucket rows by cash-flow count.

### 8. AI Assistance Audit Log
**Tool:** Claude (Claude Code) for code, tests and docs. Flaws caught in review and testing:
1. **Determinism bug:** the solver's initial guess used `ndarray.sum(axis=1)`. NumPy's pairwise grouping depends on padded width, so chunking could change the last bit. It also treated the last non-zero cash flow as redemption, which is wrong for zero-coupon bonds. **Fix:** fixed-order column sum plus a per-row cash-flow count.
2. **Meaningless inputs accepted:** a lower bound of −0.99·f "solved" a price of 1e9 at about −197% yield, and a clean price of 0 passed. **Fix:** −99% yield floor and a price > 0 check.
3. **Wrong test assumptions:** tests expected par under ACT/360 and compared at 28 digits against the engine's 34. **Fix:** corrected the tests, not the engine.
4. **Container bug:** the non-root user couldn't write the mounted `out/`. **Fix:** run as the caller's uid/gid.

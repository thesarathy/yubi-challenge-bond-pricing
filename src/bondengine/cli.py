"""Command-line entry point: ``python -m bondengine <command>``.

Commands
--------
run       End-to-end demo on the sample data: price, verify parity against
          the reference engine, check invariants, benchmark, write reports.
price     Price an input CSV with the batch engine.
bench     Run benchmarks only.
generate  Write a synthetic input CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from . import __version__
from .batch import QuoteType, price_batch
from .bench import run_benchmarks
from .curve import price_from_curve, solve_z_spread
from .datagen import random_requests, request_to_row
from .io import load_curve, load_holidays, load_requests, write_results, write_row_errors
from .pricing import price_from_yield, yield_from_price

DATA = Path("data")


def _line(char: str = "-") -> str:
    return char * 72


def cmd_price(args: argparse.Namespace) -> int:
    cal = load_holidays(args.holidays)
    reqs, row_errors = load_requests(args.input, cal)
    t = time.perf_counter()
    result = price_batch(reqs, chunk_size=args.chunk_size, workers=args.workers)
    elapsed = time.perf_counter() - t
    write_results(args.output, reqs, result)
    write_row_errors(args.output.with_name("rejected_rows.csv"), row_errors)
    ok = int(result.ok.sum())
    print(f"priced {ok}/{len(reqs)} rows in {elapsed:.3f}s; "
          f"{len(reqs) - ok} solver failures; {len(row_errors)} rows rejected at parse")
    print(f"results -> {args.output}")
    return 0


def _parity(reqs, result, sample: int, seed: int) -> dict[str, float]:
    """Re-price a random sample with the exact Decimal engine."""
    rng = random.Random(seed)
    ok_idx = [i for i, e in enumerate(result.errors) if e is None]
    picks = rng.sample(ok_idx, min(sample, len(ok_idx)))
    max_px = max_y = 0.0
    for i in picks:
        r = reqs[i]
        if r.quote_type is QuoteType.YIELD:
            ref = price_from_yield(r.bond, r.settlement, r.quote)
        else:
            ref = yield_from_price(r.bond, r.settlement, r.quote,
                                   clean=r.quote_type is QuoteType.CLEAN_PRICE)
        max_px = max(max_px, abs(float(ref.dirty_price) - result.values["dirty_price"][i]))
        max_y = max(max_y, abs(float(ref.ytm) - result.values["ytm"][i]))
    return {"rows_checked": len(picks), "max_abs_price_diff_per_100": max_px,
            "max_abs_yield_diff_bp": max_y * 1e4}


def _invariants(reqs, result) -> dict[str, object]:
    v = result.values
    ok = result.ok
    clean, dirty, acc = v["clean_price"][ok], v["dirty_price"][ok], v["accrued"][ok]
    checks = {
        "dirty_eq_clean_plus_accrued": float(np.max(np.abs(dirty - clean - acc), initial=0.0)) < 1e-9,
        "accrued_non_negative": bool(np.all(acc >= -1e-12)),
        "dirty_price_positive": bool(np.all(dirty > 0)),
        "duration_positive": bool(np.all(v["modified_duration"][ok] > 0)),
        "convexity_positive": bool(np.all(v["convexity"][ok] > 0)),
        "dv01_positive": bool(np.all(v["dv01"][ok] > 0)),
    }
    # Price quotes must be reproduced exactly by the solved yield.
    errs = []
    for i, r in enumerate(reqs):
        if ok[i] and r.quote_type is QuoteType.CLEAN_PRICE:
            errs.append(abs(float(r.quote) - v["clean_price"][i]))
    checks["quoted_price_reproduced_max_err"] = max(errs, default=0.0)
    checks["quoted_price_reproduced"] = checks["quoted_price_reproduced_max_err"] < 1e-8
    return checks


def cmd_run(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    print(_line("="))
    print(f" bondengine {__version__} -- end-to-end run on {args.input}")
    print(_line("="))

    cal = load_holidays(args.holidays, "IN-SAMPLE")
    reqs, row_errors = load_requests(args.input, cal)
    print(f"[1] loaded {len(reqs)} valid rows, quarantined {len(row_errors)} invalid rows")
    for e in row_errors:
        print(f"      line {e.line:>5} {e.bond_id or '?':<14} {e.error}")

    t = time.perf_counter()
    result = price_batch(reqs, workers=args.workers)
    priced_s = time.perf_counter() - t
    write_results(out / "results.csv", reqs, result)
    write_row_errors(out / "rejected_rows.csv", row_errors)
    n_ok = int(result.ok.sum())
    print(f"[2] batch-priced {n_ok}/{len(reqs)} rows in {priced_s:.3f}s "
          f"(includes schedule generation) -> {out / 'results.csv'}")
    for i, e in enumerate(result.errors):
        if e is not None:
            print(f"      {reqs[i].bond.bond_id:<14} {e}")

    parity = _parity(reqs, result, args.parity_sample, seed=3)
    print(f"[3] parity vs exact Decimal engine on {parity['rows_checked']} random rows: "
          f"max |dPrice| = {parity['max_abs_price_diff_per_100']:.2e} per 100, "
          f"max |dYield| = {parity['max_abs_yield_diff_bp']:.2e} bp")

    inv = _invariants(reqs, result)
    flags = {k: v for k, v in inv.items() if isinstance(v, bool)}
    print(f"[4] invariants: {sum(flags.values())}/{len(flags)} hold "
          f"({', '.join(k for k, ok in flags.items() if not ok) or 'all green'})")

    curve_report = []
    if args.curve and args.curve.exists():
        val = reqs[0].settlement
        curve = load_curve(args.curve, val)
        inr = ("GSEC", "SDL", "CORP", "TBILL", "NCDQ")
        picks = [q for q in reqs if q.settlement == val and q.bond.bond_id.startswith(inr)]
        for r in picks[:5]:
            i = reqs.index(r)
            if result.errors[i] is not None:
                continue
            dirty = Decimal(str(float(result.values["dirty_price"][i])))
            z = solve_z_spread(r.bond, curve, val, dirty)
            curve_px = price_from_curve(r.bond, curve, val)
            curve_report.append({"bond_id": r.bond.bond_id, "ytm_pct": round(result.values["ytm"][i] * 100, 4),
                                 "curve_dirty_price": round(float(curve_px), 6),
                                 "market_dirty_price": round(float(dirty), 6),
                                 "z_spread_bp": round(float(z) * 1e4, 3)})
        print("[5] curve valuation (INR zero curve + Z-spread), first 5 INR bonds:")
        for c in curve_report:
            print(f"      {c['bond_id']:<14} ytm {c['ytm_pct']:>8.4f}%  curve px {c['curve_dirty_price']:>11.6f}"
                  f"  mkt px {c['market_dirty_price']:>11.6f}  z {c['z_spread_bp']:>9.3f} bp")

    print("[6] benchmarks ...")
    bench = run_benchmarks(n_batch=args.bench_rows)
    kp, ky = bench["kernel_price_from_yield"], bench["kernel_yield_from_price"]
    ref = bench["reference_engine_latency_us"]
    print(f"      kernel price<-yield : {kp['bonds_per_s']:>12,} bonds/s")
    print(f"      kernel yield<-price : {ky['bonds_per_s']:>12,} bonds/s "
          f"(mean {ky['mean_iterations']} Newton iters, round-trip err {ky['max_roundtrip_error_bp']:.1e} bp)")
    print(f"      schedule+cashflows  : {bench['layout']['per_bond_us']:>12} us/bond (exact Decimal, cached)")
    print(f"      reference engine    : price p50 {ref['price_from_yield']['p50']} us, "
          f"p99 {ref['price_from_yield']['p99']} us; yield p50 {ref['yield_from_price']['p50']} us, "
          f"p99 {ref['yield_from_price']['p99']} us")

    report = {"rows_valid": len(reqs), "rows_rejected": len(row_errors), "rows_priced": n_ok,
              "batch_seconds": priced_s, "parity": parity, "invariants": inv,
              "curve": curve_report, "benchmarks": bench}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    all_ok = all(flags.values()) and parity["max_abs_price_diff_per_100"] < 1e-8
    print(_line())
    print(f"done in {time.perf_counter() - t_start:.1f}s -> {out / 'report.json'}  "
          f"[{'PASS' if all_ok else 'FAIL'}]")
    return 0 if all_ok else 1


def cmd_bench(args: argparse.Namespace) -> int:
    print(json.dumps(run_benchmarks(n_batch=args.rows), indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    reqs = random_requests(args.rows, seed=args.seed, valuation=args.valuation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        rows = [request_to_row(r) for r in reqs]
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(reqs)} rows -> {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondengine", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="end-to-end demo on sample data")
    r.add_argument("--input", type=Path, default=DATA / "sample_bonds.csv")
    r.add_argument("--holidays", type=Path, default=DATA / "holidays_in_sample.csv")
    r.add_argument("--curve", type=Path, default=DATA / "zero_curve_inr.csv")
    r.add_argument("--out-dir", type=Path, default=Path("out"))
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--parity-sample", type=int, default=300)
    r.add_argument("--bench-rows", type=int, default=20_000)
    r.set_defaults(func=cmd_run)

    pr = sub.add_parser("price", help="price an input CSV")
    pr.add_argument("--input", type=Path, required=True)
    pr.add_argument("--output", type=Path, default=Path("out/results.csv"))
    pr.add_argument("--holidays", type=Path, default=None)
    pr.add_argument("--workers", type=int, default=1)
    pr.add_argument("--chunk-size", type=int, default=4096)
    pr.set_defaults(func=cmd_price)

    b = sub.add_parser("bench", help="benchmarks only")
    b.add_argument("--rows", type=int, default=20_000)
    b.set_defaults(func=cmd_bench)

    g = sub.add_parser("generate", help="write a synthetic input CSV")
    g.add_argument("--rows", type=int, default=2_000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--valuation", type=date.fromisoformat, default=date(2026, 12, 4))
    g.add_argument("--output", type=Path, default=DATA / "generated_bonds.csv")
    g.set_defaults(func=cmd_generate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

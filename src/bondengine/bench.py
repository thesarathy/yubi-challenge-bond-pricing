"""Benchmarks: throughput of the vectorised engine, latency of the reference engine."""

from __future__ import annotations

import os
import platform
import statistics
import time
from datetime import date

import numpy as np

from . import batch
from .batch import Packed, PricingRequest, QuoteType, pack, pv_kernel, solve_yields
from .datagen import random_requests
from .pricing import build_layout, price_from_yield, yield_from_price


def _pct(samples: list[float], q: float) -> float:
    return float(np.percentile(np.array(samples), q))


def environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(terse=True),
    }


def run_benchmarks(n_batch: int = 20_000, n_reference: int = 300, seed: int = 11,
                   repeats: int = 5) -> dict[str, object]:
    valuation = date(2026, 12, 4)
    t = time.perf_counter()
    reqs = random_requests(n_batch, seed=seed, valuation=valuation, price_share=0.0)
    gen_s = time.perf_counter() - t

    # Stage 1: layout (schedule + cash flows, exact Decimal)
    batch.cached_layout.cache_clear()
    t = time.perf_counter()
    layouts = [build_layout(r.bond, r.settlement) for r in reqs]
    layout_s = time.perf_counter() - t

    p: Packed = pack(layouts)
    y = np.array([float(r.quote) for r in reqs])

    # Stage 2: kernel price-from-yield (best of N)
    kernel_times = []
    for _ in range(repeats):
        t = time.perf_counter()
        pv, _, _ = pv_kernel(p.amounts, p.times, p.freq, y)
        kernel_times.append(time.perf_counter() - t)

    # Stage 3: kernel yield-from-price, round trip
    solve_times = []
    for _ in range(repeats):
        t = time.perf_counter()
        y_back, iters, failed = solve_yields(p, pv)
        solve_times.append(time.perf_counter() - t)
    roundtrip_err_bp = float(np.max(np.abs(y_back[~failed] - y[~failed]))) * 1e4

    # Reference engine latency per bond
    ref = reqs[:n_reference]
    lat_price, lat_yield = [], []
    for r in ref:
        t = time.perf_counter()
        res = price_from_yield(r.bond, r.settlement, r.quote)
        lat_price.append((time.perf_counter() - t) * 1e6)
        t = time.perf_counter()
        yield_from_price(r.bond, r.settlement, res.clean_price)
        lat_yield.append((time.perf_counter() - t) * 1e6)

    # End-to-end batch (layouts cached vs cold)
    mixed = random_requests(min(n_batch, 5_000), seed=seed + 1, valuation=valuation, price_share=0.5)
    batch.cached_layout.cache_clear()
    t = time.perf_counter()
    batch.price_batch(mixed)
    e2e_cold = time.perf_counter() - t
    t = time.perf_counter()
    batch.price_batch(mixed)
    e2e_warm = time.perf_counter() - t

    k_best, s_best = min(kernel_times), min(solve_times)
    return {
        "environment": environment(),
        "assumptions": {
            "seed": seed, "valuation_date": valuation.isoformat(), "rows_batch": n_batch,
            "rows_reference": n_reference, "max_cashflows_per_row": int(p.amounts.shape[1]),
            "repeats_best_of": repeats,
        },
        "data_generation_s": round(gen_s, 3),
        "layout": {"total_s": round(layout_s, 3),
                   "per_bond_us": round(layout_s / n_batch * 1e6, 1)},
        "kernel_price_from_yield": {
            "best_s": round(k_best, 5), "median_s": round(statistics.median(kernel_times), 5),
            "bonds_per_s": round(n_batch / k_best)},
        "kernel_yield_from_price": {
            "best_s": round(s_best, 5), "median_s": round(statistics.median(solve_times), 5),
            "bonds_per_s": round(n_batch / s_best),
            "mean_iterations": round(float(iters.mean()), 2), "max_iterations": int(iters.max()),
            "failed": int(failed.sum()), "max_roundtrip_error_bp": roundtrip_err_bp},
        "reference_engine_latency_us": {
            "price_from_yield": {"p50": round(_pct(lat_price, 50), 1), "p99": round(_pct(lat_price, 99), 1)},
            "yield_from_price": {"p50": round(_pct(lat_yield, 50), 1), "p99": round(_pct(lat_yield, 99), 1)},
        },
        "end_to_end_batch_5k_mixed": {
            "cold_cache_s": round(e2e_cold, 3), "warm_cache_s": round(e2e_warm, 3),
            "warm_bonds_per_s": round(len(mixed) / e2e_warm)},
        "speedup_kernel_vs_reference_price": round(
            (_pct(lat_price, 50) / 1e6) / (k_best / n_batch), 1),
    }


__all__ = ["run_benchmarks", "environment", "PricingRequest", "QuoteType"]

"""Percentile bootstrap over subjects."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def ci(
    fn: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Return (estimate, low, high). ``fn`` receives an index array of length ``n``.

    Resamples that make the statistic undefined (e.g. a single class) are skipped.
    """
    rng = np.random.default_rng(seed)
    estimate = float(fn(np.arange(n)))
    stats = []
    for _ in range(n_boot):
        try:
            value = float(fn(rng.integers(0, n, n)))
        except ValueError:
            continue
        if np.isfinite(value):
            stats.append(value)
    if not stats:
        raise ValueError(f"no valid bootstrap resample out of {n_boot}; the statistic is undefined")
    alpha = (1 - level) / 2
    low, high = np.quantile(stats, [alpha, 1 - alpha])
    return estimate, float(low), float(high)


def paired_ci(
    fn: Callable[[np.ndarray], tuple[float, float]],
    n: int,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Paired bootstrap of (leaky, safe) and of their difference (inflation = leaky - safe).

    ``fn`` receives an index array over the resampling units and returns both values
    computed on the same resample. Resamples where either value is undefined are skipped.
    """
    rng = np.random.default_rng(seed)
    leaky, safe = (float(v) for v in fn(np.arange(n)))
    draws = []
    for _ in range(n_boot):
        try:
            a, b = (float(v) for v in fn(rng.integers(0, n, n)))
        except ValueError:
            continue
        if np.isfinite(a) and np.isfinite(b):
            draws.append((a, b, a - b))
    if not draws:
        raise ValueError(f"no valid bootstrap resample out of {n_boot}; the statistic is undefined")
    d = np.asarray(draws)
    alpha = (1 - level) / 2

    def block(est: float, col: int) -> dict:
        lo, hi = np.quantile(d[:, col], [alpha, 1 - alpha])
        return {"estimate": est, "ci_low": float(lo), "ci_high": float(hi)}

    return {
        "leaky": block(leaky, 0),
        "safe": block(safe, 1),
        "inflation": block(leaky - safe, 2),
        "n_boot_valid": int(len(d)),
    }


def independent_diff_ci(
    fn_a: Callable[[np.ndarray], float],
    n_a: int,
    fn_b: Callable[[np.ndarray], float],
    n_b: int,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Bootstrap of two statistics on disjoint samples and of their difference (a - b).

    ``a`` and ``b`` are resampled separately (from one generator), as for two independent
    test sets. Resamples where either value is undefined are skipped.
    """
    rng = np.random.default_rng(seed)
    a0, b0 = float(fn_a(np.arange(n_a))), float(fn_b(np.arange(n_b)))
    draws = []
    for _ in range(n_boot):
        ia, ib = rng.integers(0, n_a, n_a), rng.integers(0, n_b, n_b)
        try:
            a, b = float(fn_a(ia)), float(fn_b(ib))
        except ValueError:
            continue
        if np.isfinite(a) and np.isfinite(b):
            draws.append((a, b, a - b))
    if not draws:
        raise ValueError(f"no valid bootstrap resample out of {n_boot}; the statistic is undefined")
    d = np.asarray(draws)
    alpha = (1 - level) / 2

    def block(est: float, col: int) -> dict:
        lo, hi = np.quantile(d[:, col], [alpha, 1 - alpha])
        return {"estimate": est, "ci_low": float(lo), "ci_high": float(hi)}

    return {"a": block(a0, 0), "b": block(b0, 1), "difference": block(a0 - b0, 2),
            "n_boot_valid": int(len(d))}  # fmt: skip

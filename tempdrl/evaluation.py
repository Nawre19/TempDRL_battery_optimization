import numpy as np


def bootstrap_ci(values: np.ndarray, seed: int = 42, n_bootstrap: int = 10000,
                 ci: float = 0.95, block_size: int = 288):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        raise ValueError("cannot bootstrap an empty result")
    block_count = int(np.ceil(n / block_size))
    totals = []
    for _ in range(n_bootstrap):
        starts = rng.integers(0, max(1, n - block_size + 1), size=block_count)
        sample = np.concatenate([
            values[start:start + block_size] for start in starts
        ])[:n]
        totals.append(sample.mean())
    lo = (1.0 - ci) / 2.0
    hi = 1.0 - lo
    quantiles = np.quantile(totals, [lo, hi])
    return float(np.mean(values)), float(quantiles[0]), float(quantiles[1])


def revenue_summary(daily_revenue: np.ndarray):
    values = np.asarray(daily_revenue, dtype=np.float64)
    total = values.sum()
    threshold = np.quantile(values, 0.99)
    return {
        "total": float(total),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
        "worst_day": float(values.min()),
        "total_excluding_top_1pct_intervals": float(
            values[values <= threshold].sum()
        ),
    }

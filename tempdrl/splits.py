from __future__ import annotations

import numpy as np


def chronological_split(prices: np.ndarray, train: float = 0.7,
                       validation: float = 0.15):
    if train <= 0 or validation <= 0 or train + validation >= 1:
        raise ValueError("invalid chronological split proportions")
    n = len(prices)
    train_end = int(n * train)
    validation_end = int(n * (train + validation))
    return (
        prices[:train_end],
        prices[train_end:validation_end],
        prices[validation_end:],
    )


def rolling_windows(n: int, train_steps: int, test_steps: int):
    if n < train_steps + test_steps:
        return []
    starts = range(0, n - train_steps - test_steps + 1, test_steps)
    return [(start, start + train_steps,
             start + train_steps + test_steps) for start in starts]


def rolling_origin_slices(n: int, train_steps: int, test_steps: int,
                          prices: np.ndarray):
    for train_start, train_end, test_end in rolling_windows(
        n, train_steps, test_steps
    ):
        yield prices[train_start:train_end], prices[train_end:test_end]

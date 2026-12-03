from __future__ import annotations

import numpy as np

from .config import BatteryConfig
from .env import JointBatteryEnv
from .evaluation import bootstrap_ci, revenue_summary


def evaluate_fixed_policy(
    prices: np.ndarray,
    seeds: list[int],
    episode_steps: int = 288,
    mode: str = "joint",
    contingency_events: np.ndarray | None = None,
    action: tuple[float, ...] = (0.1, 0.0, 0.0, 0.0, 1.0),
):
    totals = []
    summaries = []
    for seed in seeds:
        env = JointBatteryEnv(
            prices,
            config=BatteryConfig(seed=seed, episode_steps=episode_steps),
            mode=mode,
            seed=seed,
            contingency_events=contingency_events,
        )
        episode_total = 0.0
        episode_revenue = 0.0
        daily_revenues = []
        _, _ = env.reset(seed=seed)
        done = False
        while not done:
            _, reward, terminated, truncated, info = env.step(
                np.asarray(action, dtype=np.float32)
            )
            episode_revenue += float(info["revenue"])
            episode_total += reward
            if terminated or truncated:
                daily_revenues.append(episode_revenue)
                done = True
        totals.append(episode_total)
        summaries.append(revenue_summary(np.asarray(daily_revenues)))
    mean, ci_low, ci_high = bootstrap_ci(
        np.asarray(totals, dtype=np.float64),
        seed=seeds[0] if seeds else 42,
        block_size=1,
    )
    return {
        "seed_totals": totals,
        "mean": mean,
        "ci95": [ci_low, ci_high],
        "summary": summaries,
    }

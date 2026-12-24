from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import trim_mean

from .config import BatteryConfig
from .env import JointBatteryEnv
from .evaluation import bootstrap_ci, revenue_summary

# Actions: [net power, logit spot, logit raise, logit lower, logit idle].
IDLE = np.array([0.0, -1.0, -1.0, -1.0, 1.0], dtype=np.float32)
CHARGE = np.array([-1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float32)
DISCHARGE = np.array([1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float32)
# The constant policy used by scripts/run_real_fixed_policy.py.
FIXED_DISCHARGE = np.array([0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

Policy = Callable[[np.ndarray, int], np.ndarray]


def constant_policy(action: np.ndarray) -> Policy:
    action = np.asarray(action, dtype=np.float32)
    return lambda state, index: action


def agent_policy(agent) -> Policy:
    """Deterministic policy of a trained SAC agent."""
    return lambda state, index: agent.select_action(state, explore=False)


class SlotProfilePolicy:
    """Charge in the cheapest slots of the day and discharge in the dearest.

    The mean spot price of every slot of the day is computed from training prices
    only. ``index % slots_per_day`` must be the same time of day in the training and
    evaluation arrays, so both must start at the same slot.
    """

    def __init__(self, train_spot: np.ndarray, quantile: float = 0.25,
                 slots_per_day: int = 288):
        days = len(train_spot) // slots_per_day
        if days < 1:
            raise ValueError("need at least one full day of training prices")
        spot = np.asarray(train_spot[:days * slots_per_day], dtype=np.float64)
        self.profile = spot.reshape(days, slots_per_day).mean(axis=0)
        self.low, self.high = np.quantile(self.profile, [quantile, 1.0 - quantile])
        self.slots_per_day = slots_per_day

    def __call__(self, state: np.ndarray, index: int) -> np.ndarray:
        value = self.profile[index % self.slots_per_day]
        if value <= self.low:
            return CHARGE
        if value >= self.high:
            return DISCHARGE
        return IDLE


def evaluate_policy_detailed(policy: Policy, prices: np.ndarray,
                             scaler: tuple[np.ndarray, np.ndarray] | None = None,
                             config: BatteryConfig | None = None,
                             episode_steps: int = 288, seed_base: int = 10_000,
                             max_days: int | None = None) -> dict[str, np.ndarray]:
    """Per-day revenue and stored energy (MWh) at the start and end of the day.

    Day ``d`` always starts with the same initial SoC (seeded by ``seed_base + d``),
    so every policy faces identical conditions (common random numbers).
    """
    config = config or BatteryConfig(episode_steps=episode_steps)
    env = JointBatteryEnv(
        prices, config=config,
        mode="joint", seed=seed_base, episode_steps=episode_steps, scaler=scaler,
    )
    days = len(prices) // episode_steps
    if days < 1:
        raise ValueError("need at least one full day of prices")
    if max_days is not None:
        days = min(days, max_days)
    revenue = np.zeros(days, dtype=np.float64)
    start_energy = np.zeros(days, dtype=np.float64)
    end_energy = np.zeros(days, dtype=np.float64)
    for day in range(days):
        state, _ = env.reset(
            seed=seed_base + day, options={"start": day * episode_steps}
        )
        start_energy[day] = env.soc * config.capacity_mwh
        total = 0.0
        for _ in range(episode_steps):
            action = policy(state, env.index)
            state, _, terminated, truncated, info = env.step(action)
            total += float(info["revenue"])
            if terminated or truncated:
                break
        revenue[day] = total
        end_energy[day] = env.soc * config.capacity_mwh
    return {"revenue": revenue, "start_energy": start_energy, "end_energy": end_energy}


def evaluate_policy(policy: Policy, prices: np.ndarray, *args, **kwargs) -> np.ndarray:
    """Revenue of ``policy`` on every full day of ``prices`` (see the detailed version)."""
    return evaluate_policy_detailed(policy, prices, *args, **kwargs)["revenue"]


def inventory_adjusted(detail: dict[str, np.ndarray], price: float,
                       eta_discharge: float = BatteryConfig().eta_discharge) -> np.ndarray:
    """Daily revenue plus the value of the change in stored energy.

    Every day starts with free stored energy, so raw revenue rewards selling it off and
    penalizes holding it. The adjustment values the energy difference at ``price``
    (AUD/MWh, discharge efficiency applied): ``revenue + (E_end - E_start) * eta * price``.
    """
    delta = np.asarray(detail["end_energy"]) - np.asarray(detail["start_energy"])
    return np.asarray(detail["revenue"]) + delta * eta_discharge * price


def interquartile_mean(values) -> float:
    """Mean of the middle 50% of the values."""
    return float(trim_mean(np.asarray(values, dtype=np.float64), 0.25))


def summarize_runs(daily_by_run: np.ndarray, seed: int = 0) -> dict:
    """Summary of a (runs, days) array of daily revenues."""
    daily_by_run = np.atleast_2d(np.asarray(daily_by_run, dtype=np.float64))
    totals = daily_by_run.sum(axis=1)
    mean, low, high = bootstrap_ci(totals, seed=seed, block_size=1)
    return {
        "runs": int(len(totals)),
        "run_totals": totals.tolist(),
        "mean_total": mean,
        "iqm_total": interquartile_mean(totals),
        "ci95_over_runs": [low, high],
        "worst_run_total": float(totals.min()),
        "daily_of_run_average": revenue_summary(daily_by_run.mean(axis=0)),
    }


def circular_block_bootstrap_ci(values, block_size: int = 7, seed: int = 0,
                                n_bootstrap: int = 10_000, ci: float = 0.95):
    """Mean and percentile interval from a circular block bootstrap.

    Blocks wrap around the end of the series, so every observation is resampled with
    the same probability and the interval is centred on the sample mean.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        raise ValueError("cannot bootstrap an empty result")
    block_size = max(1, min(block_size, n))
    blocks = int(np.ceil(n / block_size))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_bootstrap, blocks))
    index = (starts[:, :, None] + np.arange(block_size)) % n
    samples = values[index.reshape(n_bootstrap, -1)[:, :n]]
    tail = (1.0 - ci) / 2.0
    low, high = np.quantile(samples.mean(axis=1), [tail, 1.0 - tail])
    return float(values.mean()), float(low), float(high)


def paired_difference(daily_a: np.ndarray, daily_b: np.ndarray, seed: int = 0,
                      block_size: int = 7) -> dict:
    """Mean daily revenue difference a - b with a block-bootstrap interval."""
    difference = np.asarray(daily_a, dtype=np.float64) - np.asarray(
        daily_b, dtype=np.float64
    )
    mean, low, high = circular_block_bootstrap_ci(
        difference, block_size=block_size, seed=seed
    )
    return {
        "mean_daily_difference": mean,
        "ci95": [low, high],
        "share_of_days_a_better": float((difference > 0).mean()),
        "days": int(len(difference)),
    }

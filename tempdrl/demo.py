import numpy as np

from .config import BatteryConfig
from .env import JointBatteryEnv
from .evaluation import revenue_summary


def synthetic_prices(days: int = 30, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = days * 288
    t = np.arange(n)
    hour = (t % 288) / 288.0
    spot = 80 + 35 * np.sin(2 * np.pi * hour) + rng.normal(0, 12, n)
    spot[rng.choice(n, size=max(1, n // 300), replace=False)] += rng.choice(
        [-1, 1], size=max(1, n // 300)
    ) * 300
    features = np.zeros((n, 7), dtype=np.float32)
    features[:, 0] = spot
    features[:, 1:] = (
        spot[:, None] * 0.05
        + rng.normal(0, 8, size=(n, 6))
    )
    return features


def run_demo(days: int = 30, seed: int = 42) -> dict:
    config = BatteryConfig(seed=seed)
    prices = synthetic_prices(days, seed)
    env = JointBatteryEnv(prices, config=config, mode="joint", seed=seed)
    total = 0.0
    daily = []
    obs, _ = env.reset(seed=seed)
    for _ in range(days * 288):
        action = np.array([0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            break
    daily.append(total)
    return {"total": total, "summary": revenue_summary(np.asarray(daily))}

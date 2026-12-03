from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tempdrl.config import BatteryConfig
from tempdrl.env import JointBatteryEnv
from tempdrl.evaluation import bootstrap_ci, revenue_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/nem2016"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()

    action = np.asarray([0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = {}
    for region_file in sorted(args.data.glob("*_test.parquet")):
        region = region_file.name.removesuffix("_test.parquet")
        frame = pd.read_parquet(region_file)
        prices = frame.rename(columns={
            "RRP": "spot",
            "RAISE6SECRRP": "fast_raise",
            "LOWER6SECRRP": "fast_lower",
            "RAISE60SECRRP": "slow_raise",
            "LOWER60SECRRP": "slow_lower",
            "RAISE5MINRRP": "delayed_raise",
            "LOWER5MINRRP": "delayed_lower",
        })
        required = ["spot", "fast_raise", "fast_lower", "slow_raise",
                    "slow_lower", "delayed_raise", "delayed_lower"]
        values = prices[required].to_numpy(dtype=np.float32)
        region_totals = []
        daily_revenues = []
        for seed in args.seeds:
            seed_total = 0.0
            seed_daily = []
            for start in range(0, len(values) - 287, 288):
                env = JointBatteryEnv(
                    values,
                    config=BatteryConfig(seed=seed, episode_steps=288),
                    mode="joint",
                    seed=seed,
                    episode_steps=None,
                )
                _, _ = env.reset(seed=seed, options={"start": start})
                day_total = 0.0
                for _ in range(288):
                    _, reward, terminated, truncated, info = env.step(action)
                    day_total += float(info["revenue"])
                    if terminated or truncated:
                        break
                seed_total += day_total
                seed_daily.append(day_total)
            region_totals.append(seed_total)
            daily_revenues.extend(seed_daily)
        mean, low, high = bootstrap_ci(
            np.asarray(region_totals, dtype=np.float64),
            seed=1,
            block_size=1,
        )
        results[region] = {
            "seed_totals": region_totals,
            "mean": mean,
            "ci95": [low, high],
            "daily": revenue_summary(np.asarray(daily_revenues)),
        }
    print(json.dumps(results, indent=2))
    (args.data / "fixed_policy_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

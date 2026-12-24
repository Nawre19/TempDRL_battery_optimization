"""Multi-seed comparison of SAC encoders against simple baselines.

Protocol: train on <region>_train.parquet, keep the final policy (no checkpoint
selection), then evaluate it deterministically on every full day of
<region>_test.parquet. Every method faces the same initial SoC each day (common random
numbers). Runs are cached under --output/runs, so an interrupted job can be resumed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tempdrl.comparison import (  # noqa: E402
    FIXED_DISCHARGE, IDLE, SlotProfilePolicy, agent_policy, constant_policy,
    evaluate_policy, paired_difference, summarize_runs,
)
from tempdrl.config import BatteryConfig  # noqa: E402
from tempdrl.data import dispatch_prices_to_vector, reindex_contiguous_prices  # noqa: E402
from tempdrl.features import asinh_standardize  # noqa: E402
from tempdrl.training import train_agent  # noqa: E402

EPISODE_STEPS = 288


def load_prices(data_dir: Path, region: str, split: str) -> np.ndarray:
    frame = pd.read_parquet(data_dir / f"{region}_{split}.parquet")
    contiguous, _ = reindex_contiguous_prices(frame, method="time")
    return dispatch_prices_to_vector(contiguous)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="VIC")
    parser.add_argument("--data", type=Path, default=Path("data/nem2016"))
    parser.add_argument("--encoders", nargs="+", default=["latest", "mlp", "transformer"],
                        choices=["transformer", "mlp", "latest", "flat"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=EPISODE_STEPS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--test-days", type=int, default=None,
                        help="evaluate on the first N test days only (smoke tests)")
    parser.add_argument("--block-days", type=int, default=7,
                        help="block length of the paired bootstrap, in days")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="ignore cached runs")
    return parser.parse_args()


def block_means(values: list[float], size: int = 10) -> tuple[float, float]:
    size = max(1, min(size, len(values)))
    return float(np.mean(values[:size])), float(np.mean(values[-size:]))


def main():
    args = parse_args()
    output = args.output or Path("results") / f"encoder_comparison_{args.region}"
    runs_dir = output / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    train_prices = load_prices(args.data, args.region, "train")
    test_prices = load_prices(args.data, args.region, "test")
    _, mean, scale = asinh_standardize(train_prices)
    scaler = (mean, scale)
    config = BatteryConfig(seed=0, episode_steps=EPISODE_STEPS, gamma=0.999,
                           shaping_beta=0.0)
    evaluate = lambda policy: evaluate_policy(  # noqa: E731
        policy, test_prices, scaler=scaler, config=config,
        episode_steps=EPISODE_STEPS, max_days=args.test_days,
    )
    settings = {
        "region": args.region, "episodes": args.episodes, "steps": args.steps,
        "batch_size": args.batch_size, "updates": args.updates,
        "test_days": args.test_days,
    }

    # Baselines (deterministic: one run each).
    daily = {
        "idle": evaluate(constant_policy(IDLE))[None, :],
        "fixed_discharge": evaluate(constant_policy(FIXED_DISCHARGE))[None, :],
        "slot_profile": evaluate(SlotProfilePolicy(train_prices[:, 0]))[None, :],
    }
    baselines = list(daily)

    # Learned policies.
    curves: dict[str, list[list[float]]] = {}
    for encoder in args.encoders:
        runs, curves[encoder] = [], []
        for seed in args.seeds:
            run_file = runs_dir / f"{encoder}_seed{seed}.json"
            record = None
            if run_file.exists() and not args.force:
                cached = json.loads(run_file.read_text(encoding="utf-8"))
                if cached.get("settings") == settings:
                    record = cached
            if record is None:
                start = time.time()
                agent, run_scaler, returns = train_agent(
                    train_prices, encoder, seed, args.episodes, steps=args.steps,
                    batch_size=args.batch_size, updates=args.updates,
                    on_episode=lambda episode, value, e=encoder, s=seed: print(
                        f"[{e} seed {s}] episode {episode + 1}/{args.episodes} "
                        f"train revenue {value:.1f}", flush=True),
                )
                assert np.allclose(run_scaler[0], mean) and np.allclose(run_scaler[1], scale)
                record = {
                    "encoder": encoder, "seed": seed, "settings": settings,
                    "episode_returns": returns,
                    "daily": evaluate(agent_policy(agent)).tolist(),
                    "seconds": time.time() - start,
                }
                torch.save(agent.state_dict(), runs_dir / f"{encoder}_seed{seed}.pt")
                run_file.write_text(json.dumps(record), encoding="utf-8")
            runs.append(record["daily"])
            curves[encoder].append(record["episode_returns"])
        daily[encoder] = np.asarray(runs, dtype=np.float64)

    summary = {name: summarize_runs(values) for name, values in daily.items()}
    learned = list(args.encoders)
    pairs = [(e, b) for e in learned for b in ("slot_profile", "idle")]
    order = [e for e in ("latest", "mlp", "transformer", "flat") if e in learned]
    pairs += [(order[i], order[j]) for i in range(len(order)) for j in range(i)]
    comparisons = {}
    for a, b in pairs:
        result = paired_difference(daily[a].mean(axis=0), daily[b].mean(axis=0),
                                   block_size=args.block_days)
        result["runs_of_a_above_mean_of_b"] = int(
            (daily[a].sum(axis=1) > daily[b].sum(axis=1).mean()).sum()
        )
        result["runs_of_a"] = int(daily[a].shape[0])
        comparisons[f"{a} - {b}"] = result
    learning = {}
    for encoder, per_seed in curves.items():
        firsts, lasts = zip(*(block_means(values) for values in per_seed))
        learning[encoder] = {
            "mean_first_10_train_revenue": float(np.mean(firsts)),
            "mean_last_10_train_revenue": float(np.mean(lasts)),
        }

    result = {"settings": settings, "test_days": int(next(iter(daily.values())).shape[1]),
              "seeds": args.seeds, "summary": summary, "paired_differences": comparisons,
              "learning": learning}
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{args.region}: {result['test_days']} test days, {args.episodes} training "
          f"episodes, seeds {args.seeds}")
    print(f"{'method':<16}{'IQM total':>12}{'mean total':>12}{'worst run':>12}  95% CI over runs")
    for name in baselines + learned:
        row = summary[name]
        low, high = row["ci95_over_runs"]
        print(f"{name:<16}{row['iqm_total']:>12.0f}{row['mean_total']:>12.0f}"
              f"{row['worst_run_total']:>12.0f}  [{low:.0f}, {high:.0f}]")
    print("\npaired daily difference (a - b), block bootstrap over days")
    for key, row in comparisons.items():
        low, high = row["ci95"]
        print(f"{key:<30}{row['mean_daily_difference']:>9.1f}  [{low:.1f}, {high:.1f}]  "
              f"days better {row['share_of_days_a_better']:.0%}  "
              f"runs above {row['runs_of_a_above_mean_of_b']}/{row['runs_of_a']}")
    print("\ntraining revenue per episode, first vs last 10 episodes (mean over seeds)")
    for encoder, row in learning.items():
        print(f"{encoder:<16}{row['mean_first_10_train_revenue']:>10.1f} -> "
              f"{row['mean_last_10_train_revenue']:.1f}")
    print(f"\nwrote {output / 'summary.json'}")


if __name__ == "__main__":
    main()

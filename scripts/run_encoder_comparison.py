"""Multi-seed comparison of SAC encoders against simple baselines.

Protocol: train on <region>_train.parquet, keep the final policy (no checkpoint
selection), then evaluate it deterministically on every full day of
<region>_test.parquet. Every method faces the same initial SoC each day (common random
numbers). Runs are cached under --output/runs, so an interrupted job can be resumed.

Every test day starts with free stored energy, so raw revenue rewards selling it off
and penalizes holding it. The report therefore also gives inventory-adjusted revenue,
``revenue + (E_end - E_start) * eta * price``, valued at the mean training spot price
(no test information) and, as a sensitivity check, at the mean test spot price.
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
    evaluate_policy_detailed, inventory_adjusted, paired_difference, summarize_runs,
)
from tempdrl.config import BatteryConfig  # noqa: E402
from tempdrl.data import dispatch_prices_to_vector, reindex_contiguous_prices  # noqa: E402
from tempdrl.features import asinh_standardize  # noqa: E402
from tempdrl.training import load_agent, train_agent  # noqa: E402

EPISODE_STEPS = 288
METRICS = ("raw", "adj_train", "adj_test")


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


def pack(details: list[dict], p_train: float, p_test: float, eta: float) -> dict:
    """Stack per-run details into (runs, days) arrays for every metric."""
    return {
        "raw": np.stack([d["revenue"] for d in details]),
        "adj_train": np.stack([inventory_adjusted(d, p_train, eta) for d in details]),
        "adj_test": np.stack([inventory_adjusted(d, p_test, eta) for d in details]),
        "start_energy": np.stack([d["start_energy"] for d in details]),
        "end_energy": np.stack([d["end_energy"] for d in details]),
    }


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
    evaluate = lambda policy: evaluate_policy_detailed(  # noqa: E731
        policy, test_prices, scaler=scaler, config=config,
        episode_steps=EPISODE_STEPS, max_days=args.test_days,
    )
    test_days = len(test_prices) // EPISODE_STEPS
    if args.test_days is not None:
        test_days = min(test_days, args.test_days)
    p_train = float(train_prices[:, 0].mean())
    p_test = float(test_prices[:test_days * EPISODE_STEPS, 0].mean())
    eta = config.eta_discharge
    settings = {
        "region": args.region, "episodes": args.episodes, "steps": args.steps,
        "batch_size": args.batch_size, "updates": args.updates,
        "test_days": args.test_days,
    }

    # Baselines (deterministic: one run each).
    details = {
        "idle": [evaluate(constant_policy(IDLE))],
        "fixed_discharge": [evaluate(constant_policy(FIXED_DISCHARGE))],
        "slot_profile": [evaluate(SlotProfilePolicy(train_prices[:, 0]))],
    }
    baselines = list(details)

    # Learned policies.
    curves: dict[str, list[list[float]]] = {}
    for encoder in args.encoders:
        runs, curves[encoder] = [], []
        for seed in args.seeds:
            run_file = runs_dir / f"{encoder}_seed{seed}.json"
            checkpoint = runs_dir / f"{encoder}_seed{seed}.pt"
            record = None
            if run_file.exists() and not args.force:
                cached = json.loads(run_file.read_text(encoding="utf-8"))
                if cached.get("settings") == settings:
                    record = cached
            if record is not None and "end_energy" not in record:
                # Run cached before energies were recorded: re-score the saved policy.
                if checkpoint.exists():
                    payload = torch.load(checkpoint, map_location="cpu",
                                         weights_only=True)
                    detail = evaluate(agent_policy(load_agent(payload, config, seed)))
                    drift = float(np.abs(detail["revenue"] - np.asarray(record["daily"])).max())
                    if drift > 1e-6 * max(1.0, float(np.abs(detail["revenue"]).max())):
                        raise RuntimeError(
                            f"re-scoring {run_file.name} changed the revenue "
                            f"(max daily difference {drift:.3g}); use --force to retrain"
                        )
                    record.update(
                        start_energy=detail["start_energy"].tolist(),
                        end_energy=detail["end_energy"].tolist(),
                    )
                    run_file.write_text(json.dumps(record), encoding="utf-8")
                else:
                    record = None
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
                detail = evaluate(agent_policy(agent))
                record = {
                    "encoder": encoder, "seed": seed, "settings": settings,
                    "episode_returns": returns,
                    "daily": detail["revenue"].tolist(),
                    "start_energy": detail["start_energy"].tolist(),
                    "end_energy": detail["end_energy"].tolist(),
                    "seconds": time.time() - start,
                }
                torch.save(agent.state_dict(), checkpoint)
                run_file.write_text(json.dumps(record), encoding="utf-8")
            runs.append({
                "revenue": np.asarray(record["daily"], dtype=np.float64),
                "start_energy": np.asarray(record["start_energy"], dtype=np.float64),
                "end_energy": np.asarray(record["end_energy"], dtype=np.float64),
            })
            curves[encoder].append(record["episode_returns"])
        details[encoder] = runs

    data = {name: pack(runs, p_train, p_test, eta) for name, runs in details.items()}
    summary = {
        name: {
            **{metric: summarize_runs(values[metric]) for metric in METRICS},
            "mean_start_energy_mwh": float(values["start_energy"].mean()),
            "mean_end_energy_mwh": float(values["end_energy"].mean()),
        }
        for name, values in data.items()
    }
    learned = list(args.encoders)
    pairs = [(e, b) for e in learned for b in ("slot_profile", "idle")]
    order = [e for e in ("latest", "mlp", "transformer", "flat") if e in learned]
    pairs += [(order[i], order[j]) for i in range(len(order)) for j in range(i)]
    comparisons = {}
    for a, b in pairs:
        entry = {}
        for metric in METRICS:
            result = paired_difference(data[a][metric].mean(axis=0),
                                       data[b][metric].mean(axis=0),
                                       block_size=args.block_days)
            result["runs_of_a_above_mean_of_b"] = int(
                (data[a][metric].sum(axis=1) > data[b][metric].sum(axis=1).mean()).sum()
            )
            result["runs_of_a"] = int(data[a][metric].shape[0])
            entry[metric] = result
        comparisons[f"{a} - {b}"] = entry
    learning = {}
    for encoder, per_seed in curves.items():
        firsts, lasts = zip(*(block_means(values) for values in per_seed))
        learning[encoder] = {
            "mean_first_10_train_revenue": float(np.mean(firsts)),
            "mean_last_10_train_revenue": float(np.mean(lasts)),
        }

    result = {"settings": settings, "test_days": test_days, "seeds": args.seeds,
              "valuation_price": {"train_mean_spot": p_train, "test_mean_spot": p_test,
                                  "eta_discharge": eta},
              "summary": summary, "paired_differences": comparisons,
              "learning": learning}
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    def interval(row):
        low, high = row["ci95_over_runs"]
        label = "range" if row["runs"] < 8 else "CI"
        return f"{label} [{low:.0f}, {high:.0f}]"

    print(f"\n{args.region}: {test_days} test days, {args.episodes} training "
          f"episodes, seeds {args.seeds}")
    print(f"inventory valued at train-mean spot {p_train:.1f} (test-mean {p_test:.1f}) "
          f"AUD/MWh x eta {eta}")
    print("totals over the test days, mean over runs; adjusted = revenue + "
          "(E_end - E_start) * eta * price")
    print(f"{'method':<16}{'raw':>9}{'adj@train':>11}{'adj@test':>10}{'end MWh':>9}"
          f"{'IQM adj':>9}{'worst adj':>10}  adj@train over runs")
    for name in baselines + learned:
        row = summary[name]
        main_row = row["adj_train"]
        iqm = f"{main_row['iqm_total']:.0f}" if main_row["runs"] >= 4 else "n/a"
        print(f"{name:<16}{row['raw']['mean_total']:>9.0f}{main_row['mean_total']:>11.0f}"
              f"{row['adj_test']['mean_total']:>10.0f}{row['mean_end_energy_mwh']:>9.2f}"
              f"{iqm:>9}{main_row['worst_run_total']:>10.0f}  {interval(main_row)}")
    print(f"(start energy {summary['idle']['mean_start_energy_mwh']:.2f} MWh; IQM needs "
          ">= 4 runs; with < 8 runs the interval is just the run range)")
    print("\npaired daily difference (a - b) of inventory-adjusted revenue "
          "(train price), block bootstrap over days")
    for key, entry in comparisons.items():
        row = entry["adj_train"]
        low, high = row["ci95"]
        print(f"{key:<30}{row['mean_daily_difference']:>9.1f}  [{low:.1f}, {high:.1f}]  "
              f"days better {row['share_of_days_a_better']:.0%}  "
              f"runs above {row['runs_of_a_above_mean_of_b']}/{row['runs_of_a']}   "
              f"| @test price {entry['adj_test']['mean_daily_difference']:.1f}  "
              f"| raw {entry['raw']['mean_daily_difference']:.1f}")
    print("\ntraining revenue per episode, first vs last 10 episodes (mean over seeds)")
    for encoder, row in learning.items():
        print(f"{encoder:<16}{row['mean_first_10_train_revenue']:>10.1f} -> "
              f"{row['mean_last_10_train_revenue']:.1f}")
    print(f"\nwrote {output / 'summary.json'}")


if __name__ == "__main__":
    main()

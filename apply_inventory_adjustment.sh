#!/usr/bin/env bash
# Inventory-adjusted revenue for the encoder comparison. Run from the repository
# root after apply_tempdrl_fixes.sh and apply_comparison_driver.sh:
#   bash apply_inventory_adjustment.sh
set -euo pipefail
if [ ! -f tempdrl/comparison.py ]; then
  echo 'Run apply_tempdrl_fixes.sh and apply_comparison_driver.sh first.' >&2
  exit 1
fi

cat > tempdrl/training.py <<'TEMPDRL_EOF'
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .config import BatteryConfig
from .env import JointBatteryEnv
from .sac import SACAgent


def make_agent(encoder: str, state_dim: int, action_dim: int, seed: int,
               config: BatteryConfig) -> SACAgent:
    return SACAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        seed=seed,
        gamma=config.gamma,
        encoder=encoder,
        window_size=config.window_size,
        positional=True,
        pooling="last",
        n_step=config.n_step,
        dropout=config.dropout,
    )


def load_agent(payload: dict, config: BatteryConfig, seed: int = 0) -> SACAgent:
    """Rebuild an agent from ``agent.state_dict()`` (the dimensions are in its meta)."""
    meta = payload["meta"]
    agent = make_agent(meta["encoder"], meta["state_dim"], meta["action_dim"], seed, config)
    agent.load_state_dict(payload)
    return agent


def train_agent(prices: np.ndarray, encoder: str, seed: int, episodes: int,
                steps: int = 288, batch_size: int = 256, updates: int = 1,
                config: BatteryConfig | None = None,
                on_episode: Callable[[int, float], None] | None = None):
    """Train one SAC agent and return ``(agent, scaler, episode_returns)``.

    Episode returns are revenues (shaping and penalties excluded). The scaler is the
    price standardization fitted on ``prices``; reuse it for evaluation environments.
    """
    config = config or BatteryConfig(
        seed=seed, episode_steps=steps, gamma=0.999, shaping_beta=0.0
    )
    env = JointBatteryEnv(
        prices, config=config, mode="joint", seed=seed, episode_steps=steps
    )
    agent = make_agent(
        encoder, env.observation_space.shape[0], env.action_space.shape[0], seed, config
    )
    episode_returns = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        for _ in range(steps):
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            # Time-limit truncation is not a terminal state: keep bootstrapping.
            agent.buffer.push(state, action, np.float32(reward), next_state,
                              np.float32(terminated),
                              episode_end=terminated or truncated)
            state = next_state
            episode_return += float(info["revenue"])
            for _ in range(updates):
                agent.update(batch_size)
            if terminated or truncated:
                break
        episode_returns.append(episode_return)
        if on_episode is not None:
            on_episode(episode, episode_return)
    return agent, env.scaler, episode_returns
TEMPDRL_EOF

cat > tempdrl/comparison.py <<'TEMPDRL_EOF'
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
TEMPDRL_EOF

cat > scripts/run_encoder_comparison.py <<'TEMPDRL_EOF'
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
TEMPDRL_EOF

cat > tests/test_comparison.py <<'TEMPDRL_EOF'
import numpy as np
import pytest

import torch

from tempdrl.comparison import (
    CHARGE, DISCHARGE, IDLE, SlotProfilePolicy, agent_policy,
    circular_block_bootstrap_ci, constant_policy, evaluate_policy,
    evaluate_policy_detailed, interquartile_mean, inventory_adjusted,
    paired_difference, summarize_runs,
)
from tempdrl.config import BatteryConfig
from tempdrl.training import load_agent, train_agent

STATE_SOC_INDEX = 32 * 7  # first extra feature of the observation


def cycle_prices(days: int, amplitude: float = 40.0) -> np.ndarray:
    slot = np.arange(days * 288)
    prices = np.zeros((days * 288, 7), dtype=np.float32)
    prices[:, 0] = 50.0 + amplitude * np.sin(2 * np.pi * slot / 288)
    return prices


def test_interquartile_mean_drops_the_extremes():
    assert interquartile_mean([1, 2, 3, 4, 100]) == pytest.approx(3.0)


def test_idle_policy_earns_nothing():
    days = evaluate_policy(constant_policy(IDLE), cycle_prices(3))
    assert days.shape == (3,)
    assert np.allclose(days, 0.0)


def test_policies_share_the_initial_soc_of_every_day():
    prices = cycle_prices(4)

    def recorder(store, action):
        def policy(state, index):
            if index % 288 == 0:
                store.append(float(state[STATE_SOC_INDEX]))
            return action
        return policy

    first, second = [], []
    evaluate_policy(recorder(first, IDLE), prices)
    evaluate_policy(recorder(second, CHARGE), prices)
    assert first == second
    assert len(set(first)) > 1


def test_slot_profile_rule_beats_idle_on_a_daily_cycle():
    prices = cycle_prices(12)
    train, test = prices[:8 * 288], prices[8 * 288:]
    rule = evaluate_policy(SlotProfilePolicy(train[:, 0]), test)
    idle = evaluate_policy(constant_policy(IDLE), test)
    assert rule.shape == (4,)
    assert rule.mean() > 100.0
    assert np.allclose(idle, 0.0)


def test_slot_profile_needs_a_full_training_day():
    with pytest.raises(ValueError):
        SlotProfilePolicy(np.ones(100))


def test_paired_difference_of_a_constant_shift():
    base = np.random.default_rng(0).normal(100, 20, size=40)
    result = paired_difference(base + 1.0, base, block_size=7)
    assert result["mean_daily_difference"] == pytest.approx(1.0)
    assert result["ci95"] == pytest.approx([1.0, 1.0])
    assert result["share_of_days_a_better"] == 1.0


def test_circular_block_bootstrap_is_centred_on_the_mean():
    values = np.arange(10, dtype=float)  # 10 days, blocks of 7: end effects are large
    mean, low, high = circular_block_bootstrap_ci(values, block_size=7, seed=1)
    assert mean == pytest.approx(4.5)
    assert low < mean < high
    assert abs((low + high) / 2.0 - mean) < 0.15 * (high - low)


def test_summarize_runs_reports_totals_and_worst_run():
    daily = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0], [0.0, 0.0, 1.0]])
    summary = summarize_runs(daily)
    assert summary["run_totals"] == [6.0, 6.0, 1.0]
    assert summary["worst_run_total"] == 1.0
    assert summary["runs"] == 3


def test_train_and_evaluate_smoke():
    prices = cycle_prices(3)
    agent, scaler, returns = train_agent(
        prices, "latest", seed=0, episodes=2, steps=40, batch_size=16
    )
    assert len(returns) == 2 and np.isfinite(returns).all()
    days = evaluate_policy(agent_policy(agent), prices, scaler=scaler, max_days=1)
    assert days.shape == (1,) and np.isfinite(days).all()


def test_detailed_evaluation_matches_revenue_and_reports_energy():
    prices = cycle_prices(3)
    detail = evaluate_policy_detailed(constant_policy(IDLE), prices)
    assert np.allclose(detail["revenue"], evaluate_policy(constant_policy(IDLE), prices))
    assert np.allclose(detail["start_energy"], detail["end_energy"])  # idle holds energy
    assert (detail["start_energy"] > 0).all()


def test_selling_free_inventory_is_revenue_but_not_adjusted_revenue():
    prices = np.zeros((3 * 288, 7), dtype=np.float32)
    prices[:, 0] = 50.0
    detail = evaluate_policy_detailed(constant_policy(DISCHARGE), prices)
    assert (detail["end_energy"] < detail["start_energy"]).all()
    raw = detail["revenue"].sum()
    adjusted = inventory_adjusted(detail, price=50.0).sum()
    assert raw > 0.0                         # selling stored energy looks profitable
    assert -0.1 * raw < adjusted < 0.0       # ... but it is only the degradation cost


def test_idle_policy_has_zero_adjusted_revenue():
    detail = evaluate_policy_detailed(constant_policy(IDLE), cycle_prices(2))
    assert np.allclose(inventory_adjusted(detail, price=80.0), 0.0)


def test_agent_checkpoint_reloads_with_identical_actions(tmp_path):
    prices = cycle_prices(3)
    config = BatteryConfig(seed=1, episode_steps=40, gamma=0.999, shaping_beta=0.0)
    agent, scaler, _ = train_agent(prices, "latest", seed=1, episodes=1, steps=40,
                                   batch_size=16, config=config)
    path = tmp_path / "agent.pt"
    torch.save(agent.state_dict(), path)
    reloaded = load_agent(torch.load(path, map_location="cpu", weights_only=True), config)
    state = np.random.default_rng(0).normal(size=agent.state_dim).astype(np.float32)
    assert np.allclose(agent.select_action(state, explore=False),
                       reloaded.select_action(state, explore=False), atol=1e-6)
TEMPDRL_EOF

cat > README.md <<'TEMPDRL_EOF'
# TempDRL Battery Optimization

Research implementation for temporal-aware DRL battery bidding in NEM spot and
contingency FCAS markets. It provides:

- a gymnasium environment with exact energy accounting: the SoC only moves with
  the energy traded on the spot market (plus delivered contingency energy), and
  every MWh crossing the meter is settled at the spot price;
- a net signed power command and a softmax market allocation over spot, FCAS
  raise, FCAS lower and idle (logits are scaled so that any corner of the simplex
  can be reached), with FCAS enablement capped at `fcas_power_mw`;
- potential-based shaping (`Phi = EMA(spot) x stored energy`) and `asinh` scaling
  of every price-like input;
- SAC with n-step returns (bootstrap discount `gamma^n`), time-limit truncation,
  and a trainable encoder: `transformer`, `mlp` (flattened window), `latest`
  (latest price vector only, the paper's MLP baseline) or `flat` (raw state);
- positional encoding and last-token / mean / learned-query pooling;
- bootstrap, seed and revenue-distribution evaluation helpers;
- synthetic stress data and a configurable CSV interface.

## Installation

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Quick demo

```python
from tempdrl.demo import run_demo

print(run_demo(days=30))
```

## Real-price CSV format

Supply chronological 5-minute rows with seven columns:

```text
spot,fast_raise,fast_lower,slow_raise,slow_lower,delayed_raise,delayed_lower
```

Use `JointBatteryEnv(prices, mode="joint")`; `mode` can be `spot`, `fcas` or
`joint` and masks the corresponding markets. The environment does not invent NEM
contingency events: pass `contingency_events` with shape `(time, 2)` (raise flag,
lower flag) when dispatch evidence is available. Episodes end by truncation, never
by termination.

## Training

```bash
python scripts/train_sac_real.py --region VIC --encoder transformer --episodes 300
```

Episodes last 288 steps (one day) by default; use `--steps 2016` for weekly
episodes. Checkpoints (`sac_<encoder>_<region>_seed_<seed>.pt`) contain the actor,
critics, target networks, encoder, target encoder and the entropy temperature.

## Encoder comparison

```bash
python scripts/run_encoder_comparison.py --region VIC --seeds 1 2 3 4 5 --episodes 100
```

Protocol: each encoder (`latest`, `mlp`, `transformer`) is trained on
`<region>_train.parquet` for every seed; the final policy is kept (no checkpoint
selection) and evaluated deterministically on every full day of
`<region>_test.parquet`. Every method faces the same initial SoC each day (common
random numbers). Baselines: idle, the constant discharge policy, and a daily-profile
rule (charge in the cheapest quarter of the day, discharge in the dearest quarter,
from training prices only).

Every test day starts with free stored energy, so raw revenue rewards selling it off
(the constant discharge policy "earns" money without any trading skill) and penalizes
holding it. The report therefore gives, next to raw revenue, the inventory-adjusted
revenue `revenue + (E_end - E_start) * eta_discharge * price`, valued at the mean
training spot price (no test information) and, as a sensitivity check, at the mean test
spot price. Idle scores exactly zero on this scale. The table also lists the mean end-of-day
energy: a policy that ends near the energy floor is liquidating inventory.

Other outputs: the interquartile mean of the seed totals (shown only from 4 runs on; with
fewer runs it equals the mean), the run range (a bootstrap interval over fewer than 8
seeds is just the min-max range), paired daily differences with a block bootstrap, and
first-versus-last training revenue. Use at least 5 seeds for conclusions. Runs are cached
in `results/`, so an interrupted job resumes where it stopped, and runs cached by an older
version are re-scored from their saved checkpoint without retraining. Use
`--test-days 10 --episodes 2` for a quick smoke run.

## Experiment helpers

Use `chronological_split` for a train/validation/test separation and
`rolling_origin_slices` for rolling-origin evaluation.

Use `evaluate_fixed_policy` to run a reference policy over multiple seeds and
obtain seed totals plus a bootstrap confidence interval. These helpers require
real chronological market data before yielding scientific NEM results.

## Real NEM data

The November-December 2016 test data and the full 2016 regional data can be
recreated with:

```bash
python scripts/build_nem2016_dataset.py
python scripts/run_real_fixed_policy.py --seeds 1 2 3
```

Data is sourced from AEMO MMS `DISPATCHPRICE` through NEMOSIS. The generated
`data/nem2016/manifest.json` records available regions and timestamp gaps.

## Long-range NEM dataset

Download 2016-2025 for all five NEM regions with:

```bash
python scripts/build_nem2016_dataset.py \
  --start '2016/01/01 00:00:00' \
  --end '2025/12/31 23:59:59' \
  --output data/nem2016_2025
```

The builder uses a chronological 80/20 train/test split. It writes regional
train/test Parquet files, combined CSV vectors, and a manifest with source,
range, timestamp-gap, and split metadata.

## European day-ahead prices

Install the project dependencies and set an ENTSO-E Transparency Platform API
token:

```bash
export ENTSOE_API_KEY='<your-token>'
python scripts/collect_european_prices.py \
  --start 2016-01-01 --end 2025-12-31 --dry-run
```

Remove `--dry-run` to collect all configured bidding zones.

## Known modelling simplifications

- The three raise (and the three lower) FCAS prices are averaged into one raise
  and one lower price; the agent does not choose between fast, slow and delayed
  services.
- Degradation is a flat cost per MWh of throughput; efficiencies are constant.
- Contingency events are not available in the repository data; the environment
  defaults to none.
- No price-quantity bands or clearing model: the battery is a price taker.
TEMPDRL_EOF

cat <<'NOTES'
Applied. Next:
  python -m pytest                     # expect 36 passed
  python scripts/run_encoder_comparison.py --region VIC --encoders latest mlp --seeds 1 2 3 --episodes 50
Cached runs under results/ are re-scored from their .pt checkpoints (no retraining).
NOTES

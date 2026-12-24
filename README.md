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

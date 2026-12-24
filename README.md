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
from training prices only). The report gives the interquartile mean and bootstrap
interval of the seed totals, paired daily differences with a block bootstrap, and the
first-versus-last training revenue. Runs are cached in `results/`, so an interrupted
job resumes where it stopped. Use `--test-days 10 --episodes 2` for a quick smoke run.
results/
data/nemosis_cache/
data/nem2016_2025/*_all.csv

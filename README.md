# TempDRL Battery Optimization

Research implementation for temporal-aware DRL battery bidding in NEM spot and
contingency FCAS markets. It provides:

- exact signed-net-power and SoC feasibility constraints;
- softmax market allocation over spot, FCAS raise/lower, and idle;
- transformer, flattened MLP and latest-price baselines;
- positional encoding and last-token/mean pooling;
- `asinh` price scaling;
- weekly episodes and `gamma=0.999`;
- bootstrap, seed and revenue-distribution evaluation helpers;
- synthetic stress data and a configurable CSV interface.

## Installation

```bash
python -m pip install -e .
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

Use `JointBatteryEnv(prices, mode="joint")`. The environment does not invent
NEM contingency events; pass a binary `contingency_events` array when dispatch
evidence is available.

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

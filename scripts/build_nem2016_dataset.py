from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from nemosis import dynamic_data_compiler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tempdrl.data import (
    DISPATCH_PRICE_COLUMNS,
    REGION_MAP,
    dispatch_prices_to_vector,
    validate_5_minute_index,
)


def download_month(cache: Path, start: str, end: str) -> pd.DataFrame:
    frame = dynamic_data_compiler(
        start,
        end,
        "DISPATCHPRICE",
        str(cache),
        fformat="feather",
        keep_csv=False,
    )
    frame = frame[
        (frame["INTERVENTION"] == 0)
        & frame["REGIONID"].isin(REGION_MAP)
    ].copy()
    frame["SETTLEMENTDATE"] = pd.to_datetime(
        frame["SETTLEMENTDATE"], utc=True
    )
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data/nemosis_cache"))
    parser.add_argument("--output", type=Path, default=Path("data/nem2016"))
    parser.add_argument("--start", default="2016/01/01 00:00:00")
    parser.add_argument("--end", default="2016/12/31 23:59:59")
    parser.add_argument(
        "--train-end",
        default=None,
        help="Exclusive UTC date for the training split (default: 80%% through the requested range)",
    )
    parser.add_argument("--test-start", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Download and validate only the first calendar month",
    )
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(args.start).tz_localize("UTC")
    end = pd.Timestamp(args.end).tz_localize("UTC")
    if args.dry_run:
        end = min(end, start.tz_convert(None).to_period("M").end_time.tz_localize("UTC"))

    if args.train_end:
        train_end = pd.Timestamp(args.train_end).tz_localize("UTC")
    else:
        split_index = int(start.value + (end.value - start.value) * 0.8)
        train_end = pd.Timestamp(split_index, tz="UTC")

    test_start = (
        pd.Timestamp(args.test_start).tz_localize("UTC")
        if args.test_start
        else train_end
    )
    frames = []
    month = start.tz_convert(None).to_period("M")
    final = end.tz_convert(None).to_period("M")
    while month <= final:
        month_start = month.start_time
        month_end = month.end_time
        month_frame = download_month(
            args.cache,
            month_start.strftime("%Y/%m/%d %H:%M:%S"),
            month_end.strftime("%Y/%m/%d %H:%M:%S"),
        )
        frames.append(month_frame)
        month += 1

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(["SETTLEMENTDATE", "REGIONID"])
    frame = frame.drop_duplicates(
        ["SETTLEMENTDATE", "REGIONID"], keep="last"
    )
    manifest = {"source": "AEMO MMS via NEMOSIS", "regions": {},
                "training": {}, "test": {}}
    manifest["training"] = {
        "start": str(start),
        "end_exclusive": str(train_end),
    }
    manifest["test"] = {
        "start": str(test_start),
        "end_inclusive": str(end),
    }

    for region_id, region_name in REGION_MAP.items():
        region = frame.loc[frame["REGIONID"] == region_id].copy()
        region = region.set_index("SETTLEMENTDATE")
        region = region[DISPATCH_PRICE_COLUMNS].astype("float32")
        region = region.loc[(region.index >= start) & (region.index <= end)]
        validation = validate_5_minute_index(region)
        manifest["regions"][region_name] = validation

        train = region.loc[region.index < train_end]
        test = region.loc[
            (region.index >= test_start)
            & (region.index <= end)
        ]
        train.to_parquet(args.output / f"{region_name}_train.parquet")
        test.to_parquet(args.output / f"{region_name}_test.parquet")
        np_prices = dispatch_prices_to_vector(region)
        pd.DataFrame(
            np_prices,
            index=region.index,
            columns=[
                "spot", "fast_raise", "fast_lower", "slow_raise",
                "slow_lower", "delayed_raise", "delayed_lower",
            ],
        ).to_csv(args.output / f"{region_name}_all.csv")

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

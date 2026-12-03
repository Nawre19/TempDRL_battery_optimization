from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError


# ENTSO-E day-ahead bidding zones with EntsoePandasClient names.
# Austria, Belgium, Bulgaria, Croatia, Czechia, Denmark, Estonia, Finland,
# France, Germany-Luxembourg, Greece, Hungary, Ireland, Italy, Latvia,
# Lithuania, Netherlands, Norway, Poland, Portugal, Romania, Serbia,
# Slovakia, Slovenia, Spain, Sweden, Switzerland, and the United Kingdom.
ZONES = {
    "AT": "AT",
    "BE": "BE",
    "BG": "BG",
    "CZ": "CZ",
    "DE_LU": "DE_LU",
    "DK": "DK",
    "EE": "EE",
    "ES": "ES",
    "FI": "FI",
    "FR": "FR",
    "GB": "GB",
    "GR": "GR",
    "HR": "HR",
    "HU": "HU",
    "IT": "IT",
    "LT": "LT",
    "LV": "LV",
    "NL": "NL",
    "NO": "NO",
    "PL": "PL",
    "PT": "PT",
    "RO": "RO",
    "RS": "RS",
    "SE": "SE",
    "SI": "SI",
    "SK": "SK",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--output", type=Path, default=Path("data/europe"))
    parser.add_argument("--zones", nargs="+", default=list(ZONES))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    token = os.getenv("ENTSOE_API_KEY") or os.getenv("ENTSOE_TOKEN")
    if not token:
        raise SystemExit(
            "ENTSOE_API_KEY is not set. Set the ENTSO-E transparency-platform "
            "API token before requesting European prices."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    zones = args.zones[:1] if args.dry_run else args.zones
    start = pd.Timestamp(args.start, tz="Europe/Brussels")
    end = pd.Timestamp(args.end, tz="Europe/Brussels") + pd.Timedelta(days=1)
    client = EntsoePandasClient(api_key=token)
    manifest = {"source": "ENTSO-E Transparency Platform", "zones": {}}

    for zone_name in zones:
        if zone_name not in ZONES:
            raise ValueError(f"unknown zone: {zone_name}")
        zone_code = ZONES[zone_name]
        try:
            prices = client.query_day_ahead_prices(zone_code, start=start, end=end)
        except NoMatchingDataError:
            manifest["zones"][zone_name] = {"status": "no_data"}
            continue
        frame = prices.to_frame(name="day_ahead_price")
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.to_parquet(args.output / f"{zone_name}_day_ahead.parquet")
        manifest["zones"][zone_name] = {
            "status": "ok",
            "rows": int(len(frame)),
            "start": str(frame.index.min()),
            "end": str(frame.index.max()),
        }

    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

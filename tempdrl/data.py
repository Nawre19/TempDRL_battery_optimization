from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


MARKET_COLUMNS = [
    "spot", "fast_raise", "fast_lower", "slow_raise",
    "slow_lower", "delayed_raise", "delayed_lower",
]


def load_market_csv(path: str | Path) -> np.ndarray:
    frame = pd.read_csv(path)
    missing = [column for column in MARKET_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing market columns: {missing}")
    if frame[MARKET_COLUMNS].isna().any().any():
        raise ValueError("market prices contain missing values")
    return frame[MARKET_COLUMNS].to_numpy(dtype=np.float32)


REGION_MAP = {
    "VIC1": "VIC",
    "NSW1": "NSW",
    "QLD1": "QLD",
    "SA1": "SA",
    "TAS1": "TAS",
}

DISPATCH_PRICE_COLUMNS = [
    "RRP",
    "RAISE6SECRRP",
    "LOWER6SECRRP",
    "RAISE60SECRRP",
    "LOWER60SECRRP",
    "RAISE5MINRRP",
    "LOWER5MINRRP",
]


def load_dispatch_prices(path: str | Path, region: str) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".feather":
        frame = pd.read_feather(path)
    elif path.suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("dispatch-price file must be CSV or Feather")
    region_id = region if region.endswith("1") else f"{region}1"
    if region_id not in REGION_MAP:
        raise ValueError(f"unknown NEM region: {region}")
    frame = frame.loc[
        (frame["REGIONID"] == region_id)
        & (frame["INTERVENTION"] == 0)
    ].copy()
    frame["SETTLEMENTDATE"] = pd.to_datetime(frame["SETTLEMENTDATE"], utc=True)
    frame = frame.sort_values("SETTLEMENTDATE")
    frame = frame.drop_duplicates("SETTLEMENTDATE", keep="last")
    frame = frame.set_index("SETTLEMENTDATE")
    missing = [column for column in DISPATCH_PRICE_COLUMNS
               if column not in frame.columns]
    if missing:
        raise ValueError(f"missing dispatch-price columns: {missing}")
    return frame[DISPATCH_PRICE_COLUMNS].astype("float32")


def dispatch_prices_to_vector(frame: pd.DataFrame) -> np.ndarray:
    values = frame.copy()
    values = values.rename(columns={
        "RRP": "spot",
        "RAISE6SECRRP": "fast_raise",
        "LOWER6SECRRP": "fast_lower",
        "RAISE60SECRRP": "slow_raise",
        "LOWER60SECRRP": "slow_lower",
        "RAISE5MINRRP": "delayed_raise",
        "LOWER5MINRRP": "delayed_lower",
    })
    return values[MARKET_COLUMNS].to_numpy(dtype=np.float32)


def validate_5_minute_index(frame: pd.DataFrame) -> dict:
    index = frame.index
    if len(index) < 2:
        raise ValueError("dispatch-price frame has fewer than two rows")
    intervals = index.to_series().diff().dropna().dt.total_seconds()
    expected = intervals.eq(300)
    gaps = int((~expected).sum())
    missing = int(index.isna().sum())
    return {
        "rows": int(len(index)),
        "start": str(index.min()),
        "end": str(index.max()),
        "irregular_intervals": gaps,
        "missing_timestamps": missing,
        "regions": 1,
    }


def reindex_contiguous_prices(frame: pd.DataFrame,
                              method: str = "time") -> tuple[pd.DataFrame, dict]:
    """Reindex a regional frame to a 5-minute UTC grid and record gaps."""
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("frame index must be a DatetimeIndex")
    full_index = pd.date_range(
        frame.index.min(), frame.index.max(), freq="5min", tz="UTC"
    )
    missing = full_index.difference(frame.index)
    contiguous = frame.reindex(full_index)
    if method == "time":
        contiguous = contiguous.interpolate(method="time", limit_area="inside")
    elif method == "ffill":
        contiguous = contiguous.ffill()
    elif method != "none":
        raise ValueError("method must be time, ffill, or none")
    audit = {
        "missing_intervals": int(len(missing)),
        "first_missing": str(missing.min()) if len(missing) else None,
        "last_missing": str(missing.max()) if len(missing) else None,
    }
    if method == "none" and contiguous.isna().any().any():
        raise ValueError("contiguous reindexing left missing values")
    contiguous = contiguous.dropna()
    return contiguous, audit

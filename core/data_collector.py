"""Historical bar downloader + parquet cache.

Pulls M1 / M5 / M15 bars for every resolved symbol and caches them as
parquet files in data/. Re-runs are idempotent: if a file already covers
the requested range, we skip the download.

M1 is downloaded in 30-day chunks because MT5 returns 'Invalid params'
on a single copy_rates_range call that spans too many M1 bars.

Cache files are named by the base symbol (XAUUSD) so account-type
changes (Cent .c vs Standard .m) don't duplicate data.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import MetaTrader5 as mt5
import pandas as pd
from loguru import logger

from config.settings import DATA_DIR


_TF_MAP = {
    "M1":  mt5.TIMEFRAME_M1,
    "M5":  mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
}

# Chunk size in days. M1 gets a smaller chunk because 180 days in one call
# triggers 'Invalid params' on most brokers.
_CHUNK_DAYS = {"M1": 30, "M5": 90, "M15": 180}


def _cache_path(base_symbol: str, timeframe: str,
                start: datetime, end: datetime) -> Path:
    tag = f"{base_symbol}_{timeframe}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    return DATA_DIR / tag


def _existing_covers(path: Path, start: datetime, end: datetime) -> bool:
    """True if the cached file already spans [start, end] (± 1 day)."""
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path, columns=["time"])
    except Exception as exc:
        logger.warning(f"corrupt cache {path.name}: {exc} — re-download")
        return False
    if df.empty:
        return False
    first = df["time"].min()
    last = df["time"].max()
    if first.tzinfo is None:
        first = first.tz_localize("UTC")
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    return first <= start + timedelta(days=1) and last >= end - timedelta(days=1)


def _download_chunked(ticker: str, timeframe: str,
                      start: datetime, end: datetime) -> pd.DataFrame:
    """Download in chunks and concatenate, dropping duplicates."""
    tf = _TF_MAP[timeframe]
    chunk_days = _CHUNK_DAYS.get(timeframe, 60)
    frames = []
    cursor = start
    total = 0
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=chunk_days), end)
        rates = mt5.copy_rates_range(ticker, tf, cursor, chunk_end)
        if rates is not None and len(rates) > 0:
            frames.append(pd.DataFrame(rates))
            total += len(rates)
        cursor = chunk_end

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df


def fetch_bars(base_symbol: str, ticker: str, timeframe: str,
               start: datetime, end: datetime) -> pd.DataFrame:
    """Download (or load from cache) OHLCV bars for one symbol/timeframe."""
    if timeframe not in _TF_MAP:
        raise ValueError(f"unsupported timeframe {timeframe}")

    path = _cache_path(base_symbol, timeframe, start, end)
    if _existing_covers(path, start, end):
        df = pd.read_parquet(path)
        logger.info(f"cache hit: {path.name} ({len(df):,} bars)")
        return df

    logger.info(
        f"downloading {base_symbol} {timeframe} "
        f"{start:%Y-%m-%d} → {end:%Y-%m-%d} (chunked)…"
    )
    raw = _download_chunked(ticker, timeframe, start, end)
    if raw.empty:
        logger.error(f"no bars for {ticker} {timeframe}: {mt5.last_error()}")
        return pd.DataFrame()

    df = raw.rename(columns={"tick_volume": "volume"})
    keep = ["time", "open", "high", "low", "close", "volume", "spread"]
    df = df[[c for c in keep if c in df.columns]]
    df.to_parquet(path, index=False)
    logger.info(f"  saved {len(df):,} bars → {path.name}")
    return df


def fetch_all(
    resolved: dict[str, dict],
    timeframes: Iterable[str] = ("M1", "M5", "M15"),
    days: int = 180,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Download everything for every resolved symbol.

    resolved = {"XAUUSD": {"ticker": "XAUUSD.c", ...}, ...}
    Returns {(base_symbol, timeframe): DataFrame}
    """
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    out: dict[tuple[str, str], pd.DataFrame] = {}
    for base, meta in resolved.items():
        ticker = meta["ticker"]
        for tf in timeframes:
            df = fetch_bars(base, ticker, tf, start, end)
            out[(base, tf)] = df
    return out


def summarise(data: dict[tuple[str, str], pd.DataFrame]) -> None:
    """Print a compact table of what we have."""
    logger.info("=== DATA SUMMARY ===")
    for (base, tf), df in sorted(data.items()):
        if df.empty:
            logger.warning(f"  {base:8s} {tf:4s}  EMPTY")
            continue
        logger.info(
            f"  {base:8s} {tf:4s}  rows={len(df):>7,}  "
            f"{df['time'].min()} → {df['time'].max()}"
        )
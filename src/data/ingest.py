"""Daily price/volume ingestion from yfinance (free public data).

Prices use ``auto_adjust=True`` so the close series is adjusted for splits
and dividends; factor returns are therefore total-return-like rather than
raw-price returns. Results are cached under ``data/cache/`` (git-ignored)
so repeated report runs do not re-download the same snapshot.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.data.universe import DEFAULT_TICKERS

CACHE_DIR = Path("data/cache")


def _tidy_yfinance(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Convert a yfinance download frame to long (date, ticker, close, volume)."""
    if raw.empty:
        raise ValueError("yfinance returned no price data")
    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        for ticker in tickers:
            if ticker not in raw.columns.get_level_values(0):
                continue
            sub = raw[ticker][["Close", "Volume"]].copy()
            sub.columns = ["close", "volume"]
            sub["ticker"] = ticker
            frames.append(sub.reset_index().rename(columns={"Date": "date"}))
    else:  # single ticker download
        sub = raw[["Close", "Volume"]].copy()
        sub.columns = ["close", "volume"]
        sub["ticker"] = tickers[0]
        frames.append(sub.reset_index().rename(columns={"Date": "date"}))

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    out = out.dropna(subset=["close"]).sort_values(["ticker", "date"])
    return out[["date", "ticker", "close", "volume"]].reset_index(drop=True)


def fetch_daily_prices(
    tickers: list[str] | None = None,
    start: str = "2019-01-01",
    end: str = "2026-12-01",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted daily closes/volumes for ``tickers`` between start/end.

    ``end`` is exclusive in yfinance semantics. A cached parquet snapshot is
    keyed by the requested window and universe size.
    """
    tickers = list(tickers or DEFAULT_TICKERS)
    cache_path = CACHE_DIR / f"prices_{start}_{end}_{len(tickers)}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    import yfinance as yf

    # Download in chunks and retry missing tickers: yfinance/Yahoo
    # intermittently times out on individual symbols, and a partial
    # universe would silently change the cross-section.
    frames: list[pd.DataFrame] = []
    remaining = list(tickers)
    for attempt in range(4):
        if not remaining:
            break
        if attempt:
            time.sleep(5 * attempt)
        still_missing: list[str] = []
        for i in range(0, len(remaining), 20):
            chunk = remaining[i : i + 20]
            raw = yf.download(
                chunk,
                start=start,
                end=end,
                auto_adjust=True,
                group_by="ticker",
                threads=False,
                progress=False,
            )
            try:
                tidy = _tidy_yfinance(raw, chunk)
            except ValueError:
                still_missing.extend(chunk)
                continue
            frames.append(tidy)
            still_missing.extend(sorted(set(chunk) - set(tidy["ticker"].unique())))
        remaining = still_missing
    if remaining:
        raise ValueError(f"No price data returned for: {sorted(remaining)}")
    prices = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date", "ticker"], keep="last")
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        prices.to_parquet(cache_path, index=False)
    return prices

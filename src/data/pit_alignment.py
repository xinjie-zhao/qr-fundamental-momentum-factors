"""Point-in-time alignment of fundamentals to trading dates.

A fundamental observation becomes usable only on the first business day
strictly after its SEC filing date (plus any extra ``filing_lag_days``
business days). This is intentionally conservative: a filing released
after the close cannot influence that day's signal, and the signal formed
at a close is traded from the next session onward in the backtest.
"""

from __future__ import annotations

import pandas as pd


def align_point_in_time(
    fundamentals: pd.DataFrame,
    trading_dates: pd.Series | pd.DatetimeIndex,
    filing_lag_days: int = 1,
) -> pd.DataFrame:
    """Forward-fill each ticker's latest *filed* fundamentals onto trading dates.

    ``fundamentals`` must contain ``ticker``, ``period_end`` and
    ``filing_date`` plus one or more value columns (e.g. ``roe_raw``).
    Returns one row per (date, ticker) that has at least one usable filing,
    including ``available_date`` so tests can assert no look-ahead.
    """
    if filing_lag_days < 0:
        raise ValueError("filing_lag_days must be >= 0")
    fund = fundamentals.copy()
    fund["period_end"] = pd.to_datetime(fund["period_end"]).astype("datetime64[ns]")
    fund["filing_date"] = pd.to_datetime(fund["filing_date"]).dt.normalize().astype("datetime64[ns]")
    # First usable session: filing date + lag business days (lag >= 1 in
    # production use, so same-day filings never enter that day's signal).
    fund["available_date"] = fund["filing_date"] + pd.offsets.BDay(filing_lag_days)
    fund = fund.sort_values(["ticker", "available_date", "filing_date"])

    dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(trading_dates))).dt.normalize().astype("datetime64[ns]").unique()).sort_values()
    frames: list[pd.DataFrame] = []
    for ticker, grp in fund.groupby("ticker", sort=False):
        grid = pd.DataFrame({"date": dates})
        aligned = pd.merge_asof(
            grid,
            grp.drop(columns=["ticker"]).sort_values("available_date"),
            left_on="date",
            right_on="available_date",
            direction="backward",
        )
        aligned["ticker"] = ticker
        frames.append(aligned.dropna(subset=["available_date"]))

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "available_date"])
    out = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    # Hard invariant: nothing is used before it was publicly available.
    assert (out["available_date"] <= out["date"]).all()
    return out.reset_index(drop=True)

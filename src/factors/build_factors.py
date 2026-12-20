from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize_mad(series: pd.Series, k: float = 3.5) -> pd.Series:
    """Clip cross-sectional outliers using Median Absolute Deviation (MAD)."""
    med = series.median()
    mad = (series - med).abs().median()
    if mad == 0 or np.isnan(mad):
        return series
    scale = 1.4826 * mad
    return series.clip(lower=med - k * scale, upper=med + k * scale)


def zscore_cross_section(series: pd.Series) -> pd.Series:
    """Standardize a cross-section to zero mean and unit variance."""
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return series * 0.0
    return (series - series.mean()) / std


def build_price_factors(prices: pd.DataFrame) -> pd.DataFrame:
    """Construct multi-horizon price, volatility, and liquidity factors."""
    df = prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker", group_keys=False)
    df["ret_1d"] = g["close"].pct_change()
    df["fwd_ret_5d"] = g["close"].shift(-5) / df["close"] - 1.0
    df["fwd_ret_21d"] = g["close"].shift(-21) / df["close"] - 1.0

    # Classic momentum (skipping most recent 21d to mitigate short-term reversal)
    df["mom_12m_skip_1m"] = g["close"].shift(21) / g["close"].shift(252) - 1.0
    df["mom_6m_skip_1m"] = g["close"].shift(21) / g["close"].shift(126) - 1.0
    df["rev_1m"] = -(df["close"] / g["close"].shift(21) - 1.0)

    # Realized volatility & dollar-volume liquidity proxy
    df["vol_21d"] = g["ret_1d"].transform(lambda s: s.rolling(21, min_periods=15).std() * np.sqrt(252))
    df["neg_vol_21d"] = -df["vol_21d"]
    df["dollar_vol"] = df["close"] * df["volume"]
    df["vol_surge_21d"] = df["dollar_vol"] / g["dollar_vol"].transform(
        lambda s: s.rolling(21, min_periods=15).mean()
    ) - 1.0

    factor_cols = ["mom_12m_skip_1m", "mom_6m_skip_1m", "rev_1m", "neg_vol_21d", "vol_surge_21d"]
    for col in factor_cols:
        df[f"{col}_z"] = (
            df.groupby("date")[col]
            .transform(lambda s: zscore_cross_section(winsorize_mad(s)))
        )

    # Baseline equal-weighted multi-factor composite (raw research baseline)
    z_cols = [f"{c}_z" for c in factor_cols]
    df["composite_eq_z"] = df[z_cols].mean(axis=1)
    return df

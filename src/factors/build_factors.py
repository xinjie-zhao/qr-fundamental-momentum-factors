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
    df["fwd_ret_1d"] = g["close"].shift(-1) / df["close"] - 1.0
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
    # Denominator excludes today so the signal does not contain itself.
    df["vol_surge_21d"] = df["dollar_vol"] / g["dollar_vol"].transform(
        lambda s: s.shift(1).rolling(21, min_periods=15).mean()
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


def merge_and_build_all_factors(
    price_factors: pd.DataFrame,
    aligned_fundamentals: pd.DataFrame,
) -> pd.DataFrame:
    """Merge PIT-aligned fundamentals with price factors and build quality + interaction signals."""
    df = pd.merge(
        price_factors,
        aligned_fundamentals[["date", "ticker", "roe_raw", "roa_raw", "available_date"]],
        on=["date", "ticker"],
        how="inner",
    ).sort_values(["ticker", "date"]).reset_index(drop=True)

    # Quarter-over-quarter fundamental momentum (63 trading days ~ 1 quarter)
    g = df.groupby("ticker", group_keys=False)
    df["roe_chg_1q"] = df["roe_raw"] - g["roe_raw"].shift(63)
    df["roa_chg_1q"] = df["roa_raw"] - g["roa_raw"].shift(63)

    fund_cols = ["roe_raw", "roa_raw", "roe_chg_1q", "roa_chg_1q"]
    for col in fund_cols:
        df[f"{col}_z"] = (
            df.groupby("date")[col]
            .transform(lambda s: zscore_cross_section(winsorize_mad(s)))
        )

    # Interaction term: High Quality (ROE) x Price Momentum, re-standardized
    # cross-sectionally so it is on the same scale as the other factors.
    df["qual_x_mom_raw"] = df["roe_raw_z"] * df["mom_12m_skip_1m_z"]
    df["qual_x_mom_z"] = df.groupby("date")["qual_x_mom_raw"].transform(
        lambda s: zscore_cross_section(winsorize_mad(s))
    )

    all_z = [
        "mom_12m_skip_1m_z",
        "mom_6m_skip_1m_z",
        "rev_1m_z",
        "neg_vol_21d_z",
        "vol_surge_21d_z",
        "roe_raw_z",
        "roa_raw_z",
        "roe_chg_1q_z",
        "roa_chg_1q_z",
        "qual_x_mom_z",
    ]
    df["composite_multifactor_z"] = df[all_z].mean(axis=1)
    return df

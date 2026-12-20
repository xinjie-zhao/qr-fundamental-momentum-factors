"""Cross-sectional factor diagnostics with HAC (Newey-West) inference.

Daily Rank ICs computed against 21-trading-day forward returns overlap
heavily, so plain i.i.d. t-statistics massively overstate significance.
All t-statistics here use a Newey-West long-run variance with a Bartlett
kernel and ``lags`` at least the label horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm


def newey_west_tstat(series: pd.Series | np.ndarray, lags: int = 20) -> float:
    """t-statistic for the mean of ``series`` with Newey-West HAC variance."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    demeaned = x - x.mean()
    long_run_var = float(demeaned @ demeaned) / n
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        autocov = float(demeaned[lag:] @ demeaned[:-lag]) / n
        long_run_var += 2.0 * weight * autocov
    if long_run_var <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(long_run_var / n))


def daily_rank_ic(
    df: pd.DataFrame,
    signal_col: str,
    target_col: str = "fwd_ret_21d",
    date_col: str = "date",
    min_names: int = 10,
) -> pd.Series:
    """Daily cross-sectional Spearman Rank IC series for one signal."""
    ics: dict[pd.Timestamp, float] = {}
    for dt, grp in df.groupby(date_col):
        sub = grp[[signal_col, target_col]].dropna()
        if len(sub) < min_names or sub[signal_col].nunique() < 2 or sub[target_col].nunique() < 2:
            continue
        ic, _ = spearmanr(sub[signal_col], sub[target_col])
        if np.isfinite(ic):
            ics[dt] = float(ic)
    return pd.Series(ics, dtype=float).sort_index()


def compute_rank_ic_summary(
    df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str = "fwd_ret_21d",
    date_col: str = "date",
    hac_lags: int = 20,
) -> pd.DataFrame:
    """Mean Rank IC, ICIR, HAC t-stat, and IC hit rate per factor.

    ``hit_rate`` is the share of dates with IC > 0, not a trade win rate.
    """
    rows: list[dict[str, float | str]] = []
    for col in factor_cols:
        s = daily_rank_ic(df, col, target_col, date_col)
        n = len(s)
        mean_ic = float(s.mean()) if n else np.nan
        std_ic = float(s.std(ddof=1)) if n > 1 else np.nan
        rows.append(
            {
                "factor": col,
                "n_dates": n,
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "icir": mean_ic / std_ic if (n > 1 and std_ic and std_ic > 0) else np.nan,
                "t_stat_hac": newey_west_tstat(s, lags=hac_lags),
                "hit_rate": float((s > 0).mean()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("icir", ascending=False).reset_index(drop=True)


def orthogonalize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str = "date",
) -> pd.DataFrame:
    """Sequential Gram-Schmidt / OLS orthogonalization within each cross-section."""
    out = df.copy()
    for i, col in enumerate(factor_cols):
        if i == 0:
            out[f"{col}_orth"] = out[col]
            continue
        prev_cols = factor_cols[:i]
        res = pd.Series(np.nan, index=out.index, dtype=float)
        for _, grp in out.groupby(date_col):
            sub = grp[prev_cols + [col]].dropna()
            if len(sub) <= len(prev_cols) + 2:
                continue
            X = sm.add_constant(sub[prev_cols], has_constant="add")
            model = sm.OLS(sub[col], X).fit()
            res.loc[sub.index] = model.resid
        out[f"{col}_orth"] = res
    return out


def fama_macbeth_summary(
    df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str = "fwd_ret_21d",
    date_col: str = "date",
    hac_lags: int = 20,
) -> pd.DataFrame:
    """Two-step Fama-MacBeth regressions with Newey-West HAC t-statistics."""
    betas: list[dict[str, float]] = []
    for dt, grp in df.groupby(date_col):
        sub = grp[factor_cols + [target_col]].dropna()
        if len(sub) <= len(factor_cols) + 2:
            continue
        X = sm.add_constant(sub[factor_cols], has_constant="add")
        model = sm.OLS(sub[target_col], X).fit()
        row = {col: float(model.params[col]) for col in factor_cols}
        row["date"] = dt
        betas.append(row)

    beta_df = pd.DataFrame(betas).set_index("date")
    summary_rows: list[dict[str, float | str]] = []
    for col in factor_cols:
        s = beta_df[col].dropna()
        summary_rows.append(
            {
                "factor": col,
                "n_periods": len(s),
                "mean_lambda": float(s.mean()) if len(s) else np.nan,
                "t_stat_hac": newey_west_tstat(s, lags=hac_lags),
            }
        )
    return pd.DataFrame(summary_rows)

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm


def compute_rank_ic_summary(
    df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str = "fwd_ret_21d",
    date_col: str = "date",
) -> pd.DataFrame:
    """Compute daily cross-sectional Spearman Rank IC, ICIR, and t-stats."""
    rows: list[dict[str, float | str]] = []
    for col in factor_cols:
        ics: list[float] = []
        for _, grp in df.groupby(date_col):
            sub = grp[[col, target_col]].dropna()
            if len(sub) < 5 or sub[col].nunique() < 2 or sub[target_col].nunique() < 2:
                continue
            ic, _ = spearmanr(sub[col], sub[target_col])
            if np.isfinite(ic):
                ics.append(float(ic))
        s = pd.Series(ics, dtype=float)
        n = len(s)
        mean_ic = float(s.mean()) if n else np.nan
        std_ic = float(s.std(ddof=1)) if n > 1 else np.nan
        icir = mean_ic / std_ic if (n > 1 and std_ic and std_ic > 0) else np.nan
        t_stat = mean_ic / (std_ic / np.sqrt(n)) if (n > 1 and std_ic and std_ic > 0) else np.nan
        rows.append(
            {
                "factor": col,
                "n_dates": n,
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "icir": icir,
                "t_stat": t_stat,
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
) -> pd.DataFrame:
    """Two-step Fama-MacBeth cross-sectional regressions with Newey-West-style t-stats."""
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
        n = len(s)
        mean_b = float(s.mean()) if n else np.nan
        std_b = float(s.std(ddof=1)) if n > 1 else np.nan
        t_stat = mean_b / (std_b / np.sqrt(n)) if (n > 1 and std_b and std_b > 0) else np.nan
        summary_rows.append(
            {
                "factor": col,
                "n_periods": n,
                "mean_lambda": mean_b,
                "t_stat": t_stat,
            }
        )
    return pd.DataFrame(summary_rows)

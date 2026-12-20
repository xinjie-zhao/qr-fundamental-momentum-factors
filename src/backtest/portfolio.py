"""Dollar-neutral long-short backtest with honest daily settlement.

Timing convention (no look-ahead, no overlapping-return smoothing):

- The signal is formed at the close of day ``t``.
- Weights are traded at that close and earn the *realized next-day*
  return ``fwd_ret_1d`` (close t -> close t+1), so each day's P&L is a
  genuine one-day return and ``sqrt(252)`` Sharpe annualization is valid.
- The signal horizon is 21 trading days, so the portfolio holds 21
  overlapping daily cohorts (each formed on one signal date, held 21
  days, 1/21 of capital). Rebalancing the full book daily on a 21-day
  signal would churn ~25%/day and let costs swamp any signal; cohorts
  match turnover to the horizon while keeping daily settlement.
- Turnover is ``sum |w_t - w_{t-1}|`` (gross exposure is 1.0: +0.5 long,
  -0.5 short); transaction cost ``turnover * cost_bps`` is charged on
  the rebalance day.

An earlier version approximated daily returns as ``fwd_ret_21d / 21``;
that overlaps 21-day returns, smooths volatility, and inflates Sharpe,
so it was removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_long_short_backtest(
    oos_preds: pd.DataFrame,
    signal_col: str = "pred_ridge",
    top_frac: float = 0.2,
    holding_days: int = 21,
    cost_bps: float = 10.0,
    periods_per_year: int = 252,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Quintile long-short portfolio of overlapping cohorts, net of costs."""
    df = oos_preds.dropna(subset=[signal_col, "fwd_ret_1d"]).copy()
    dates = sorted(df["date"].unique())
    tickers = sorted(df["ticker"].unique())

    # Cohort weight matrix: one row per signal date, quintile long/short.
    cohort_weights = pd.DataFrame(0.0, index=pd.DatetimeIndex(dates), columns=tickers)
    next_day_ret = (
        df.pivot(index="date", columns="ticker", values="fwd_ret_1d")
        .reindex(index=cohort_weights.index, columns=tickers)
        .fillna(0.0)
    )
    for dt in dates:
        grp = df[df["date"] == dt].sort_values(signal_col, ascending=False)
        k = max(3, int(round(len(grp) * top_frac)))
        if len(grp) < 2 * k:
            continue
        cohort_weights.loc[dt, grp.head(k)["ticker"]] = 0.5 / k
        cohort_weights.loc[dt, grp.tail(k)["ticker"]] = -0.5 / k

    # Portfolio weights = mean of the last `holding_days` cohorts.
    weights = cohort_weights.rolling(holding_days, min_periods=1).mean()
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    gross_ret = (weights * next_day_ret).sum(axis=1)
    cost = turnover * (cost_bps / 10000.0)

    records = [
        {
            "date": dt,
            "gross_ret": float(gross_ret.loc[dt]),
            "net_ret": float(gross_ret.loc[dt] - cost.loc[dt]),
            "turnover": float(turnover.loc[dt]),
        }
        for dt in weights.index
    ]

    bt = pd.DataFrame(records).set_index("date")
    bt["gross_cum"] = (1.0 + bt["gross_ret"]).cumprod()
    bt["net_cum"] = (1.0 + bt["net_ret"]).cumprod()

    def _sharpe(rets: pd.Series) -> float:
        std = rets.std(ddof=1)
        return float(rets.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0

    peak = bt["net_cum"].cummax()
    metrics = {
        "signal": signal_col,
        "n_days": int(len(bt)),
        "gross_sharpe": round(_sharpe(bt["gross_ret"]), 3),
        "net_sharpe": round(_sharpe(bt["net_ret"]), 3),
        "annual_return_net": round(
            float(bt["net_cum"].iloc[-1] ** (periods_per_year / len(bt)) - 1.0), 4
        ),
        "annual_vol_net": round(float(bt["net_ret"].std(ddof=1) * np.sqrt(periods_per_year)), 4),
        "max_drawdown_net": round(float(((bt["net_cum"] - peak) / peak).min()), 4),
        "avg_daily_turnover": round(float(bt["turnover"].mean()), 4),
        "positive_day_rate_net": round(float((bt["net_ret"] > 0).mean()), 4),
        "cost_bps": cost_bps,
    }
    return bt, metrics

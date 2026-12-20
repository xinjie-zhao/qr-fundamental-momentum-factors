from __future__ import annotations

import numpy as np
import pandas as pd


def run_long_short_backtest(
    oos_preds: pd.DataFrame,
    signal_col: str = "pred_ridge",
    top_k: int = 3,
    cost_bps: float = 10.0,
    periods_per_year: int = 252,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate a daily-rebalanced dollar-neutral long-short portfolio with turnover costs.

    Uses non-overlapping or scaled daily forward-return approximation for clean
    baseline comparison; reports gross/net Sharpe, max drawdown, and annualized turnover.
    """
    df = oos_preds.dropna(subset=[signal_col, "fwd_ret_21d"]).copy()
    dates = sorted(df["date"].unique())

    prev_weights: dict[str, float] = {}
    records: list[dict] = []

    for dt in dates:
        grp = df[df["date"] == dt].sort_values(signal_col, ascending=False)
        if len(grp) < top_k * 2:
            continue
        longs = grp.head(top_k)
        shorts = grp.tail(top_k)

        weights: dict[str, float] = {}
        for t in longs["ticker"]:
            weights[t] = 0.5 / top_k
        for t in shorts["ticker"]:
            weights[t] = -0.5 / top_k

        all_tickers = set(weights) | set(prev_weights)
        turnover = sum(abs(weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        cost = turnover * (cost_bps / 10000.0)

        ret_map = dict(zip(grp["ticker"], grp["fwd_ret_21d"] / 21.0))
        gross_ret = sum(w * ret_map.get(t, 0.0) for t, w in weights.items())
        net_ret = gross_ret - cost

        records.append(
            {
                "date": dt,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "turnover": turnover,
            }
        )
        prev_weights = weights

    bt = pd.DataFrame(records).set_index("date")
    bt["gross_cum"] = (1.0 + bt["gross_ret"]).cumprod()
    bt["net_cum"] = (1.0 + bt["net_ret"]).cumprod()

    net_mean = bt["net_ret"].mean()
    net_std = bt["net_ret"].std(ddof=1)
    sharpe_net = float((net_mean / net_std) * np.sqrt(periods_per_year)) if net_std > 0 else 0.0

    gross_mean = bt["gross_ret"].mean()
    gross_std = bt["gross_ret"].std(ddof=1)
    sharpe_gross = float((gross_mean / gross_std) * np.sqrt(periods_per_year)) if gross_std > 0 else 0.0

    peak = bt["net_cum"].cummax()
    max_dd = float(((bt["net_cum"] - peak) / peak).min())

    metrics = {
        "signal": signal_col,
        "gross_sharpe": round(sharpe_gross, 3),
        "net_sharpe": round(sharpe_net, 3),
        "annual_return_net": round(float(bt["net_cum"].iloc[-1] ** (periods_per_year / len(bt)) - 1.0), 4),
        "max_drawdown_net": round(max_dd, 4),
        "avg_daily_turnover": round(float(bt["turnover"].mean()), 4),
        "cost_bps": cost_bps,
    }
    return bt, metrics

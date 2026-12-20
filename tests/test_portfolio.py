import numpy as np
import pandas as pd
import pytest

from src.backtest.portfolio import run_long_short_backtest


def _preds() -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    rows = []
    for dt in dates:
        for i in range(10):
            rows.append(
                {
                    "date": dt,
                    "ticker": f"T{i}",
                    "pred_ridge": float(i),  # T9/T8 long, T0/T1 short (quintile of 10)
                    "fwd_ret_1d": 0.01 if i >= 8 else (-0.01 if i <= 1 else 0.0),
                    "fwd_ret_21d": 0.21,  # must be ignored by the backtest
                }
            )
    return pd.DataFrame(rows)


def test_backtest_settles_on_next_day_return_not_overlapping_21d():
    bt, metrics = run_long_short_backtest(_preds(), "pred_ridge", cost_bps=0.0)
    # k = max(3, quintile) = 3 per side; two of three names move 1%:
    # gross = (0.5 * 2/3 * 1%) long + (0.5 * 2/3 * 1%) short = 0.667%.
    assert bt["gross_ret"].iloc[0] == pytest.approx(0.01 * 2 / 3)
    assert metrics["n_days"] == 4


def test_turnover_cost_charged_on_rebalance():
    bt, _ = run_long_short_backtest(_preds(), "pred_ridge", cost_bps=10.0)
    # Day 1: entering from flat, turnover = gross exposure = 1.0 -> 10 bps cost.
    assert bt["turnover"].iloc[0] == pytest.approx(1.0)
    assert bt["net_ret"].iloc[0] == pytest.approx(bt["gross_ret"].iloc[0] - 0.001)
    # Identical signals afterwards: no turnover, no cost.
    assert bt["turnover"].iloc[1] == pytest.approx(0.0)
    assert np.isclose(bt["net_ret"].iloc[1:], bt["gross_ret"].iloc[1:]).all()

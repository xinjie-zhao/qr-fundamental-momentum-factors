import numpy as np
import pandas as pd

from src.factors.build_factors import build_price_factors


def test_build_price_factors_no_inf_and_zscore_centered():
    dates = pd.date_range("2023-01-02", periods=320, freq="B")
    rows = []
    rng = np.random.default_rng(42)
    for i, ticker in enumerate(["A", "B", "C", "D", "E"]):
        rets = 0.0005 + rng.normal(0, 0.015, size=len(dates))
        close = 100.0 * (1 + i * 0.1) * np.cumprod(1 + rets)
        vol = rng.integers(1_000_000, 5_000_000, size=len(dates))
        rows.append(pd.DataFrame({"date": dates, "ticker": ticker, "close": close, "volume": vol}))

    panel = pd.concat(rows, ignore_index=True)
    out = build_price_factors(panel).dropna(subset=["mom_12m_skip_1m_z"])

    assert not out.empty
    assert np.isfinite(out["composite_eq_z"]).all()
    means = out.groupby("date")["composite_eq_z"].mean().abs()
    assert (means < 1e-9).all()

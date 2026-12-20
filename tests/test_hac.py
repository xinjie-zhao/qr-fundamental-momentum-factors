import numpy as np
import pandas as pd

from src.factors.diagnostics import newey_west_tstat


def test_hac_tstat_shrinks_under_positive_autocorrelation():
    rng = np.random.default_rng(3)
    # Overlapping-return style series: 21-day moving average of noise + drift.
    noise = rng.normal(0, 0.05, size=800)
    series = pd.Series(noise).rolling(21).mean().dropna().to_numpy() + 0.01
    naive_t = series.mean() / (series.std(ddof=1) / np.sqrt(len(series)))
    hac_t = newey_west_tstat(series, lags=20)
    assert abs(hac_t) < abs(naive_t)

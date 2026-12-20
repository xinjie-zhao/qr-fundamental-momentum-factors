import numpy as np
import pandas as pd

from src.factors.diagnostics import compute_rank_ic_summary, orthogonalize_cross_section


def test_orthogonalization_reduces_correlation_with_prior_factors():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-02", periods=40, freq="B")
    rows = []
    for dt in dates:
        f1 = rng.normal(size=30)
        f2 = 0.8 * f1 + rng.normal(scale=0.3, size=30)
        fwd = 0.02 * f1 + rng.normal(scale=0.05, size=30)
        for i in range(30):
            rows.append({"date": dt, "ticker": f"T{i}", "f1": f1[i], "f2": f2[i], "fwd_ret_21d": fwd[i]})
    df = pd.DataFrame(rows)

    orth = orthogonalize_cross_section(df, ["f1", "f2"])
    corr_raw = df["f1"].corr(df["f2"])
    corr_orth = orth["f1_orth"].corr(orth["f2_orth"])
    assert abs(corr_orth) < abs(corr_raw)

    ic_tbl = compute_rank_ic_summary(df, ["f1", "f2"], target_col="fwd_ret_21d")
    assert set(ic_tbl["factor"]) == {"f1", "f2"}

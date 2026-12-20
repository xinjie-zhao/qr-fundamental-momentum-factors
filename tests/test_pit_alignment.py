import pandas as pd

from src.data.pit_alignment import align_point_in_time


def test_align_respects_filing_date_and_lag():
    fundamentals = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL"],
            "period_end": ["2025-03-31", "2025-06-30"],
            "filing_date": ["2025-05-02", "2025-08-01"],
            "roe": [0.40, 0.45],
        }
    )
    dates = pd.date_range("2025-04-01", "2025-08-10", freq="B")

    aligned = align_point_in_time(fundamentals, dates, filing_lag_days=1)

    pre_filing = aligned[aligned["date"] < "2025-05-03"]
    assert pre_filing.empty

    may_row = aligned[aligned["date"] == "2025-05-05"].iloc[0]
    assert may_row["roe"] == 0.40

    aug_row = aligned[aligned["date"] == "2025-08-04"].iloc[0]
    assert aug_row["roe"] == 0.45

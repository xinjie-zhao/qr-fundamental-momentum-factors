import pandas as pd
import pytest

from src.data.sec_fundamentals import parse_company_facts


def _fact(start, end, filed, val, form):
    row = {"end": end, "filed": filed, "val": val, "form": form}
    if start is not None:
        row["start"] = start
    return row


def test_ttm_reconstruction_and_first_filed_wins():
    facts = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            # FY2023 annual NI = 400, filed Feb 2024
                            _fact("2023-01-01", "2023-12-31", "2024-02-01", 400, "10-K"),
                            # Later restatement of the same period must be ignored
                            _fact("2023-01-01", "2023-12-31", "2025-02-01", 999, "10-K"),
                            # Q1 2023 YTD = 100, Q1 2024 YTD = 120
                            _fact("2023-01-01", "2023-03-31", "2023-05-01", 100, "10-Q"),
                            _fact("2024-01-01", "2024-03-31", "2024-05-01", 120, "10-Q"),
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            _fact(None, "2023-12-31", "2024-02-01", 2000, "10-K"),
                            _fact(None, "2024-03-31", "2024-05-01", 2100, "10-Q"),
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            _fact(None, "2023-12-31", "2024-02-01", 4000, "10-K"),
                            _fact(None, "2024-03-31", "2024-05-01", 4200, "10-Q"),
                        ]
                    }
                },
            }
        }
    }
    out = parse_company_facts(facts, "TEST")
    may = out[out["filing_date"] == "2024-05-01"].iloc[0]
    # TTM NI = 400 + 120 - 100 = 420; ROE = 420/2100, ROA = 420/4200
    assert may["roe_raw"] == pytest.approx(0.20)
    assert may["roa_raw"] == pytest.approx(0.10)
    # No observation may use the 2025 restatement value.
    assert (out["roe_raw"].dropna() < 0.5).all()

"""SEC EDGAR CompanyFacts fundamentals with point-in-time semantics.

For every filing event we reconstruct what an investor could have known
*on that filing date*:

- Trailing-twelve-month (TTM) net income uses the standard identity
  ``TTM = latest fiscal-year NI + latest year-to-date NI - prior-year
  year-to-date NI`` (the YTD terms drop out right after a 10-K). This
  handles the fact that 10-Ks report full-year, not Q4-only, income.
- Equity and assets are the latest balance-sheet values filed by then.
- ``roe_raw = TTM net income / latest stockholders' equity`` and
  ``roa_raw = TTM net income / latest total assets``. ROE is set to NaN
  when book equity is non-positive (buyback-driven negative equity makes
  the ratio meaningless); cross-sectional MAD winsorization downstream
  caps remaining extremes.
- For a given reporting period only the *first-filed* value is kept, so
  later restatements never rewrite history in the backtest.

Each output row is stamped with its ``filing_date``; the PIT alignment
module decides when it may first enter a signal.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from src.data.universe import DEFAULT_TICKERS

CACHE_DIR = Path("data/cache")
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

NI_TAGS = ["NetIncomeLoss", "ProfitLoss"]
EQUITY_TAGS = [
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
]
ASSET_TAGS = ["Assets"]


def _headers() -> dict[str, str]:
    # SEC fair-access policy requires a descriptive User-Agent.
    ua = os.environ.get(
        "SEC_USER_AGENT",
        "qr-fundamental-momentum-factors research@example.com"  # replace via SEC_USER_AGENT,
    )
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def _get_json(url: str, cache_name: str) -> dict:
    cache_path = CACHE_DIR / cache_name
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    headers = _headers()
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload))
    time.sleep(0.15)  # stay well under SEC's 10 req/s fair-access limit
    return payload


def _facts_frame(company_facts: dict, tags: list[str]) -> pd.DataFrame:
    """First-filed USD facts for the most recently filed tag in ``tags``."""
    gaap = company_facts.get("facts", {}).get("us-gaap", {})
    # Some filers switch tags over time (e.g. NetIncomeLoss -> ProfitLoss);
    # prefer the tag with the most recent filing, not merely the first present.
    def _recency(tag: str) -> tuple[str, int]:
        rows = gaap.get(tag, {}).get("units", {}).get("USD", [])
        return (max((r.get("filed", "") for r in rows), default=""), len(rows))

    for tag in sorted(tags, key=_recency, reverse=True):
        units = gaap.get(tag, {}).get("units", {})
        rows = units.get("USD", [])
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df = df[df["form"].isin(["10-K", "10-Q"])].copy()
        if df.empty:
            continue
        df["end"] = pd.to_datetime(df["end"])
        df["filed"] = pd.to_datetime(df["filed"])
        df["start"] = pd.to_datetime(df.get("start"))
        df["val"] = df["val"].astype(float)
        # First-filed value per reporting period: restatements filed later
        # must not change what was knowable at the original filing date.
        df = df.sort_values("filed").drop_duplicates(subset=["start", "end"], keep="first")
        return df[["start", "end", "filed", "val", "form"]].reset_index(drop=True)
    return pd.DataFrame(columns=["start", "end", "filed", "val", "form"])


def _ttm_net_income(ni: pd.DataFrame, as_of: pd.Timestamp) -> float | None:
    """TTM net income knowable from facts filed on or before ``as_of``."""
    known = ni[ni["filed"] <= as_of].copy()
    if known.empty:
        return None
    known["duration"] = (known["end"] - known["start"]).dt.days
    annual = known[(known["duration"] >= 300) & (known["duration"] <= 400)]
    if annual.empty:
        return None
    latest_annual = annual.sort_values("end").iloc[-1]
    ttm = float(latest_annual["val"])

    ytd = known[(known["duration"] < 300) & (known["end"] > latest_annual["end"])]
    if not ytd.empty:
        latest_ytd = ytd.sort_values("end").iloc[-1]
        prior = known[
            (known["duration"].sub(latest_ytd["duration"]).abs() <= 20)
            & (known["end"].sub(latest_ytd["end"] - pd.DateOffset(years=1)).abs() <= pd.Timedelta(days=25))
        ]
        if not prior.empty:
            ttm += float(latest_ytd["val"]) - float(prior.sort_values("end").iloc[-1]["val"])
    return ttm


def _latest_balance(balance: pd.DataFrame, as_of: pd.Timestamp) -> float | None:
    known = balance[balance["filed"] <= as_of]
    if known.empty:
        return None
    return float(known.sort_values(["end", "filed"]).iloc[-1]["val"])


def parse_company_facts(company_facts: dict, ticker: str, since: str = "2018-01-01") -> pd.DataFrame:
    """Build filing-date-stamped ROE/ROA observations for one company."""
    ni = _facts_frame(company_facts, NI_TAGS)
    equity = _facts_frame(company_facts, EQUITY_TAGS)
    assets = _facts_frame(company_facts, ASSET_TAGS)
    if ni.empty or equity.empty or assets.empty:
        return pd.DataFrame(columns=["ticker", "period_end", "filing_date", "roe_raw", "roa_raw"])

    event_dates = sorted(
        set(ni["filed"]) | set(equity["filed"]) | set(assets["filed"])
    )
    rows: list[dict] = []
    for filed in event_dates:
        if filed < pd.Timestamp(since):
            continue
        ttm_ni = _ttm_net_income(ni, filed)
        eq = _latest_balance(equity, filed)
        ta = _latest_balance(assets, filed)
        if ttm_ni is None or eq is None or ta is None or ta <= 0:
            continue
        period_end = max(
            ni.loc[ni["filed"] <= filed, "end"].max(),
            equity.loc[equity["filed"] <= filed, "end"].max(),
            assets.loc[assets["filed"] <= filed, "end"].max(),
        )
        rows.append(
            {
                "ticker": ticker,
                "period_end": period_end,
                "filing_date": filed,
                "roe_raw": ttm_ni / eq if eq > 0 else float("nan"),
                "roa_raw": ttm_ni / ta,
            }
        )
    out = pd.DataFrame(rows).drop_duplicates(subset=["filing_date"], keep="last")
    return out.reset_index(drop=True)


def fetch_sec_fundamentals(tickers: list[str] | None = None) -> pd.DataFrame:
    """Fetch and parse CompanyFacts fundamentals for ``tickers`` (cached)."""
    tickers = list(tickers or DEFAULT_TICKERS)
    ticker_map = _get_json(TICKER_MAP_URL, "company_tickers.json")
    cik_by_ticker = {v["ticker"]: int(v["cik_str"]) for v in ticker_map.values()}

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        if ticker not in cik_by_ticker:
            raise ValueError(f"Ticker {ticker} not found in SEC company_tickers map")
        cik = cik_by_ticker[ticker]
        facts = _get_json(COMPANY_FACTS_URL.format(cik=cik), f"companyfacts_{ticker}.json")
        parsed = parse_company_facts(facts, ticker)
        if parsed.empty:
            raise ValueError(f"No usable SEC fundamentals parsed for {ticker}")
        frames.append(parsed)
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "filing_date"]).reset_index(drop=True)

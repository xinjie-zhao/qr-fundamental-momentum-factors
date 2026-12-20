"""Fixed research universe.

The universe is a fixed list of large, liquid, non-financial U.S. companies
chosen for free-data availability (yfinance prices + SEC EDGAR filings).
Financials, utilities, and REITs are excluded because ROE/ROA are not
comparable across those accounting regimes.

This is deliberately *not* described as survivorship-bias-free: it is not a
point-in-time index constituent history, so selection/survivorship bias
remains a stated limitation of the study.
"""

DEFAULT_TICKERS: list[str] = [
    # Technology
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "AMD", "CSCO",
    "ACN", "IBM", "QCOM", "TXN", "INTC", "AMAT", "MU", "LRCX", "NOW",
    "INTU", "ADP",
    # Communication services
    "GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS",
    # Consumer discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TJX", "BKNG", "MAR",
    # Consumer staples
    "WMT", "COST", "PG", "KO", "PEP", "MDLZ", "CL", "MO", "PM",
    # Health care
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "TMO", "ABT", "DHR", "AMGN",
    "GILD", "CVS", "MDT", "ISRG",
    # Industrials, energy, materials
    "EOG", "CVX", "COP", "CAT", "HON", "UNP", "UPS", "GE", "MMM", "LMT",
    "RTX", "DE", "EMR", "ETN", "WM", "LIN", "SHW", "FCX", "NEM",
]

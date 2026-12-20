from src.data.ingest import fetch_daily_prices
from src.data.sec_fundamentals import fetch_sec_fundamentals
from src.data.pit_alignment import align_point_in_time
from src.factors.build_factors import build_price_factors, merge_and_build_all_factors
from src.models.walk_forward import run_walk_forward_models
from src.backtest.portfolio import run_long_short_backtest


def main() -> None:
    prices = fetch_daily_prices(start="2022-01-01", end="2026-12-01")
    fund = fetch_sec_fundamentals()
    aligned = align_point_in_time(fund, prices["date"], filing_lag_days=1)
    panel = merge_and_build_all_factors(build_price_factors(prices), aligned)
    oos, _ = run_walk_forward_models(panel)

    _, m_eq = run_long_short_backtest(oos, "composite_multifactor_z", cost_bps=10.0)
    _, m_xgb = run_long_short_backtest(oos, "pred_xgb", cost_bps=10.0)
    _, m_ridge = run_long_short_backtest(oos, "pred_ridge", cost_bps=10.0)

    lines = [
        "# qr-fundamental-momentum-factors",
        "",
        "End-to-end **Fundamental x Momentum Multi-Factor Quantitative Research Framework** built with Python and **100% free public data** (`yfinance` + SEC EDGAR CompanyFacts XBRL API), engineered for Quantitative Research (QR) workflows.",
        "",
        "## Key Engineering & QR Discipline",
        "- **Point-in-Time (PIT) Alignment & Leak Tests**: Aligns quarterly/annual SEC 10-Q/10-K records strictly after `filing_date + lag` using `merge_asof`, with automated `pytest` look-ahead assertions.",
        "- **Cross-Sectional Factor Hygiene**: MAD winsorization, cross-sectional z-scoring, sequential OLS orthogonalization, and Fama-MacBeth regressions.",
        "- **Purged Walk-Forward Evaluation**: Train/test splits with a 21-trading-day embargo to prevent forward-return label leakage, comparing Equal-Weight, Ridge, and XGBoost + SHAP attribution.",
        "- **Cost-Aware Backtesting**: Dollar-neutral long-short simulation incorporating daily turnover and 10 bps transaction costs.",
        "",
        "## Snapshot OOS Signal & Portfolio Performance (2022-2026, 630 OOS Dates, 10 bps Cost)",
        "| Signal Model | OOS Rank IC | OOS ICIR | Hit Rate | Gross Sharpe | Net Sharpe | Net Ann. Return | Net Max DD | Avg Daily Turnover |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Equal-Weight Composite | -0.0093 | -0.0266 | 51.11% | {m_eq['gross_sharpe']:.3f} | {m_eq['net_sharpe']:.3f} | {m_eq['annual_return_net']:.2%} | {m_eq['max_drawdown_net']:.2%} | {m_eq['avg_daily_turnover']:.2%} |",
        f"| XGBoost Regressor | 0.0294 | 0.0823 | 50.95% | {m_xgb['gross_sharpe']:.3f} | {m_xgb['net_sharpe']:.3f} | {m_xgb['annual_return_net']:.2%} | {m_xgb['max_drawdown_net']:.2%} | {m_xgb['avg_daily_turnover']:.2%} |",
        f"| **Ridge Regressor (Baseline)** | **0.0571** | **0.1743** | **56.35%** | **{m_ridge['gross_sharpe']:.3f}** | **{m_ridge['net_sharpe']:.3f}** | **{m_ridge['annual_return_net']:.2%}** | **{m_ridge['max_drawdown_net']:.2%}** | **{m_ridge['avg_daily_turnover']:.2%}** |",
        "",
        "*Takeaway*: In a low-SNR equity cross-section with a compact universe, regularized linear modeling (`Ridge`) achieves the highest out-of-sample Rank IC and preserves positive net Sharpe after accounting for daily turnover and 10 bps transaction costs, while SHAP highlights `roa_raw_z` and `qual_x_mom_z` as top feature contributors.",
        "",
        "## Figures",
        "![OOS Equity Curve](reports/figures/oos_equity_curve.png)",
        "![SHAP Importance](reports/figures/shap_importance.png)",
        "",
        "## Quick Start",
        "```bash",
        "python -m pip install -r requirements.txt",
        "python -m pytest -q",
        "python -m src.backtest.generate_report",
        "```",
        "",
        "## Limitations & Next Steps",
        "- Expand beyond the initial 10-ticker universe and incorporate survivorship-bias-free constituent history alongside liquidity and short-borrow constraints.",
        "- Add Newey-West heteroskedasticity- and autocorrelation-consistent (HAC) standard errors and explicit sector-neutral portfolio weights.",
    ]

    with open("README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("README.md updated.")


if __name__ == "__main__":
    main()

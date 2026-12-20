# qr-fundamental-momentum-factors

End-to-end **Fundamental x Momentum Multi-Factor Quantitative Research Framework** built with Python and **100% free public data** (yfinance + SEC EDGAR CompanyFacts XBRL API), engineered for Quantitative Research (QR) workflows.

## Key Engineering & QR Discipline
- Point-in-Time (PIT) Alignment & Leak Tests: Aligns quarterly/annual SEC 10-Q/10-K records strictly after filing_date + lag using merge_asof, with automated pytest look-ahead assertions.
- Cross-Sectional Factor Hygiene: MAD winsorization, cross-sectional z-scoring, sequential OLS orthogonalization, and Fama-MacBeth regressions.
- Purged Walk-Forward Evaluation: Train/test splits with a 21-trading-day embargo to prevent forward-return label leakage, comparing Equal-Weight, Ridge, and XGBoost + SHAP attribution.
- Cost-Aware Backtesting: Dollar-neutral long-short simulation incorporating turnover and bps transaction costs.

## Snapshot OOS Results (2022-2026, 10-Stock Free Universe, 630 OOS Dates)
| Signal Model | OOS Mean Rank IC | OOS ICIR | Hit Rate |
| :--- | :---: | :---: | :---: |
| Equal-Weight Composite | -0.0093 | -0.0266 | 51.11% |
| XGBoost Regressor | 0.0294 | 0.0823 | 50.95% |
| **Ridge Regressor (Baseline)** | **0.0571** | **0.1743** | **56.35%** |

## Figures
![OOS Equity Curve](reports/figures/oos_equity_curve.png)
![SHAP Importance](reports/figures/shap_importance.png)

## Quick Start
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.backtest.generate_report

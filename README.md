# qr-fundamental-momentum-factors

End-to-end **Fundamental x Momentum Multi-Factor Quantitative Research Framework** built with Python and **100% free public data** (`yfinance` + SEC EDGAR CompanyFacts XBRL API), engineered for Quantitative Research (QR) workflows.

## Key Engineering & QR Discipline
- **Point-in-Time (PIT) Alignment & Leak Tests**: Aligns quarterly/annual SEC 10-Q/10-K records strictly after `filing_date + lag` using `merge_asof`, with automated `pytest` look-ahead assertions.
- **Cross-Sectional Factor Hygiene**: MAD winsorization, cross-sectional z-scoring, sequential OLS orthogonalization, and Fama-MacBeth regressions.
- **Purged Walk-Forward Evaluation**: Train/test splits with a 21-trading-day embargo to prevent forward-return label leakage, comparing Equal-Weight, Ridge, and XGBoost + SHAP attribution.
- **Cost-Aware Backtesting**: Dollar-neutral long-short simulation incorporating daily turnover and 10 bps transaction costs.

## Snapshot OOS Signal & Portfolio Performance (2022-2026, 630 OOS Dates, 10 bps Cost)
| Signal Model | OOS Rank IC | OOS ICIR | Hit Rate | Gross Sharpe | Net Sharpe | Net Ann. Return | Net Max DD | Avg Daily Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Equal-Weight Composite | -0.0093 | -0.0266 | 51.11% | 0.519 | -2.905 | -6.71% | -20.04% | 32.28% |
| XGBoost Regressor | 0.0294 | 0.0823 | 50.95% | 1.650 | -1.025 | -2.66% | -18.49% | 27.51% |
| **Ridge Regressor (Baseline)** | **0.0571** | **0.1743** | **56.35%** | **3.972** | **1.255** | **2.92%** | **-10.25%** | **24.34%** |

*Takeaway*: In a low-SNR equity cross-section with a compact universe, regularized linear modeling (`Ridge`) achieves the highest out-of-sample Rank IC and preserves positive net Sharpe after accounting for daily turnover and 10 bps transaction costs, while SHAP highlights `roa_raw_z` and `qual_x_mom_z` as top feature contributors.

## Figures
![OOS Equity Curve](reports/figures/oos_equity_curve.png)
![SHAP Importance](reports/figures/shap_importance.png)

## Quick Start
```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.backtest.generate_report
```

## Limitations & Next Steps
- Expand beyond the initial 10-ticker universe and incorporate survivorship-bias-free constituent history alongside liquidity and short-borrow constraints.
- Add Newey-West heteroskedasticity- and autocorrelation-consistent (HAC) standard errors and explicit sector-neutral portfolio weights.

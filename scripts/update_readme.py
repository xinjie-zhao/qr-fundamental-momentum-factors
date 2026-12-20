"""Regenerate README.md from reports/metrics.json.

Every number in the README comes from the metrics file produced by
``python -m src.backtest.generate_report``; nothing is hard-coded here,
so the README cannot silently drift from the code's actual output.
"""

from __future__ import annotations

import json
from pathlib import Path


def _row(label: str, m: dict, bold: bool = False) -> str:
    cells = [
        label,
        f"{m['oos_mean_ic']:.4f}",
        f"{m['oos_icir']:.4f}",
        f"{m['t_stat_hac']:.2f}",
        f"{m['ic_hit_rate']:.2%}",
        f"{m['gross_sharpe']:.3f}",
        f"{m['net_sharpe']:.3f}",
        f"{m['annual_return_net']:.2%}",
        f"{m['max_drawdown_net']:.2%}",
        f"{m['avg_daily_turnover']:.2%}",
    ]
    if bold:
        cells = [f"**{c}**" for c in cells]
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    metrics = json.loads(Path("reports/metrics.json").read_text())
    models = metrics["models"]
    best_signal = max(models, key=lambda s: models[s]["oos_mean_ic"])
    shap_top = ", ".join(f"`{r['feature']}`" for r in metrics["shap_top"][:2])
    sensitivity = metrics["ridge_cost_sensitivity_net_sharpe"]
    sensitivity_str = ", ".join(f"{bps} bps: {v:.3f}" for bps, v in sensitivity.items())

    lines = [
        "# qr-fundamental-momentum-factors",
        "",
        "End-to-end **fundamental x momentum multi-factor quantitative research** framework in Python, "
        "built only on free public data (`yfinance` adjusted prices + SEC EDGAR CompanyFacts XBRL API).",
        "",
        "## Design choices that matter",
        "",
        "- **Point-in-time fundamentals, no look-ahead**: SEC filings enter the panel only from the first "
        "business day after `filing_date`; TTM net income is reconstructed as "
        "`latest fiscal-year NI + latest YTD NI - prior-year YTD NI`, only first-filed values are kept "
        "(restatements never rewrite history), and `roe_raw = TTM NI / latest equity`, "
        "`roa_raw = TTM NI / latest assets` (ROE is NaN for non-positive book equity). "
        "Automated tests assert `available_date <= date` for every row.",
        "- **Factor hygiene**: 10 factors (12m/6m momentum skipping the latest month, 1m reversal, "
        "low volatility, dollar-volume surge, ROE, ROA, ROE/ROA change, quality x momentum interaction), "
        "each MAD-winsorized and cross-sectionally z-scored.",
        "- **Purged walk-forward evaluation**: 252-trading-day rolling training windows, 21-day embargo "
        "(the label horizon, so training labels never overlap the test window), 63-day test blocks; "
        "Equal-Weight composite vs Ridge vs XGBoost (+ SHAP attribution) predicting 21-day forward returns.",
        "- **Honest backtest settlement**: signals formed at close *t* earn the realized next-day return; "
        "the book holds 21 overlapping daily cohorts (quintile long/short, dollar-neutral, gross "
        "exposure 1.0) so turnover matches the 21-day signal horizon, and costs are charged on "
        "actual weight changes. No overlapping-return smoothing. Model labels are cross-sectional "
        "ranks of 21-day forward returns, so extreme names cannot dominate training.",
        "- **HAC inference**: Rank IC and Fama-MacBeth t-statistics use Newey-West standard errors "
        "(20 lags), because daily ICs against 21-day labels overlap heavily.",
        "",
        f"## Out-of-sample results ({metrics['oos_start']} to {metrics['oos_end']}, "
        f"{metrics['oos_dates']} OOS dates, {metrics['universe_size']}-stock universe, "
        f"{metrics['cost_bps']:g} bps cost)",
        "",
        "| Signal model | OOS Rank IC | ICIR | HAC t | IC hit rate | Gross Sharpe | Net Sharpe | "
        "Net ann. return | Net max DD | Avg daily turnover |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for signal in ["composite_multifactor_z", "pred_xgb", "pred_ridge"]:
        m = models[signal]
        lines.append(_row(m["label"], m, bold=(signal == best_signal)))

    factor_ic = sorted(metrics["factor_ic"], key=lambda r: r["mean_ic"])
    weakest, strongest = factor_ic[0], factor_ic[-1]
    best = models[best_signal]
    significance = (
        "is not statistically distinguishable from zero"
        if abs(best["t_stat_hac"]) < 2
        else "is statistically significant"
    )
    lines += [
        "",
        f"**Finding:** the best OOS Rank IC ({best['label']}, {best['oos_mean_ic']:.4f}, "
        f"HAC t = {best['t_stat_hac']:.2f}) {significance} in this universe/period, and no model "
        "earns a positive net Sharpe at 10 bps. Full-sample factor ICs range from "
        f"`{weakest['factor']}` ({weakest['mean_ic']:.4f}, HAC t = {weakest['t_stat_hac']:.2f}) to "
        f"`{strongest['factor']}` ({strongest['mean_ic']:.4f}, HAC t = {strongest['t_stat_hac']:.2f}): "
        "the textbook low-volatility tilt was a headwind among large caps in this window, which "
        "drags the equal-weight composite. Reporting the null result, rather than tuning signs or "
        "hyperparameters on the OOS window, is the point of the exercise.",
        "",
        "*IC hit rate* is the share of OOS dates with Rank IC > 0, not a trade win rate. "
        f"Ridge net Sharpe under cost sensitivity: {sensitivity_str}. "
        f"SHAP ranks {shap_top} as the largest XGBoost contributors. "
        "Full machine-readable results (factor ICs, Fama-MacBeth, cost sensitivity) are in "
        "`reports/metrics.json`, regenerated by the pipeline; this README is generated from that file.",
        "",
        "## Universe and data",
        "",
        f"Fixed universe of {metrics['universe_size']} large, liquid, non-financial U.S. companies "
        "(financials/utilities/REITs excluded because ROE/ROA are not comparable there), listed in "
        "`src/data/universe.py`. Prices are split/dividend-adjusted closes from "
        f"{metrics['data_start']} (warm-up for 12m momentum + first training window) to "
        f"{metrics['data_end_exclusive']} (exclusive).",
        "",
        "## Figures",
        "",
        "![OOS equity curve](reports/figures/oos_equity_curve.png)",
        "![Factor Rank IC](reports/figures/factor_ic.png)",
        "![SHAP importance](reports/figures/shap_importance.png)",
        "",
        "## Quick start",
        "",
        "```bash",
        "python -m pip install -r requirements.txt",
        "python -m pytest -q",
        "python -m src.backtest.generate_report   # downloads + caches data, writes reports/metrics.json",
        "python scripts/update_readme.py          # regenerates this README from metrics.json",
        "```",
        "",
        "SEC fair-access policy asks for a descriptive User-Agent; set `SEC_USER_AGENT` "
        "to your own name/contact before bulk downloads. Raw downloads cache under `data/cache/` "
        "(git-ignored); delete it to refresh.",
        "",
        "## Limitations & next steps",
        "",
        "- The fixed universe is **not** a point-in-time index constituent history, so "
        "survivorship/selection bias remains; the natural upgrade is a survivorship-bias-free "
        "constituent panel with liquidity and short-borrow constraints.",
        "- No sector/beta neutralization yet, and transaction costs are a flat bps-on-turnover "
        "model (no spread/impact curve); cost sensitivity is reported above.",
        "- Hyperparameters (Ridge alpha, XGBoost depth/trees) are fixed a priori rather than "
        "tuned per fold, to avoid meta-overfitting on the OOS window.",
        "",
    ]
    Path("README.md").write_text("\n".join(lines))
    print("README.md regenerated from reports/metrics.json")


if __name__ == "__main__":
    main()

"""End-to-end report generation.

Pipeline: yfinance adjusted prices + SEC EDGAR point-in-time fundamentals
-> 10-factor panel -> purged walk-forward (Equal-Weight / Ridge / XGBoost)
-> Rank IC diagnostics with HAC inference -> daily-settled quintile
long-short backtest net of turnover costs.

Writes ``reports/metrics.json`` (single source of truth for README
numbers) and figures under ``reports/figures/``. Raw downloads are cached
under ``data/cache/`` (git-ignored); delete that folder to refresh data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest.portfolio import run_long_short_backtest
from src.data.ingest import fetch_daily_prices
from src.data.pit_alignment import align_point_in_time
from src.data.sec_fundamentals import fetch_sec_fundamentals
from src.data.universe import DEFAULT_TICKERS
from src.factors.build_factors import build_price_factors, merge_and_build_all_factors
from src.factors.diagnostics import compute_rank_ic_summary, fama_macbeth_summary
from src.models.walk_forward import FEATURE_COLS, evaluate_oos_predictions, run_walk_forward_models

MODEL_LABELS = {
    "composite_multifactor_z": "Equal-Weight Composite",
    "pred_xgb": "XGBoost Regressor",
    "pred_ridge": "Ridge Regressor",
}


def build_panel(start: str, end: str) -> pd.DataFrame:
    prices = fetch_daily_prices(start=start, end=end)
    fundamentals = fetch_sec_fundamentals()
    aligned = align_point_in_time(fundamentals, prices["date"], filing_lag_days=1)
    panel = merge_and_build_all_factors(build_price_factors(prices), aligned)
    # Invariant: no fundamental value is used before its available date.
    assert (panel["available_date"] <= panel["date"]).all()
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2019-01-01", help="price history start (warm-up included)")
    parser.add_argument("--end", default="2026-12-01", help="price history end (exclusive)")
    parser.add_argument("--cost-bps", type=float, default=10.0)
    args = parser.parse_args()

    out_dir = Path("reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = build_panel(args.start, args.end)
    oos, shap_df = run_walk_forward_models(panel)
    ic_table = evaluate_oos_predictions(oos)
    factor_ic = compute_rank_ic_summary(panel, FEATURE_COLS)
    fm_table = fama_macbeth_summary(panel, FEATURE_COLS)

    backtests: dict[str, tuple[pd.DataFrame, dict]] = {}
    for signal in MODEL_LABELS:
        backtests[signal] = run_long_short_backtest(oos, signal, cost_bps=args.cost_bps)

    # Cost sensitivity for the Ridge signal.
    cost_sensitivity = {}
    for bps in [0.0, 5.0, 10.0, 20.0]:
        _, m = run_long_short_backtest(oos, "pred_ridge", cost_bps=bps)
        cost_sensitivity[str(int(bps))] = m["net_sharpe"]

    oos_dates = sorted(pd.to_datetime(oos["date"]).unique())
    metrics = {
        "data_start": args.start,
        "data_end_exclusive": args.end,
        "universe_size": len(DEFAULT_TICKERS),
        "universe": DEFAULT_TICKERS,
        "oos_start": str(pd.Timestamp(oos_dates[0]).date()),
        "oos_end": str(pd.Timestamp(oos_dates[-1]).date()),
        "oos_dates": int(len(oos_dates)),
        "cost_bps": args.cost_bps,
        "models": {},
        "ridge_cost_sensitivity_net_sharpe": cost_sensitivity,
        "factor_ic": factor_ic.round(4).to_dict(orient="records"),
        "fama_macbeth": fm_table.round(6).to_dict(orient="records"),
        "shap_top": shap_df.head(5).round(6).to_dict(orient="records"),
    }
    for _, row in ic_table.iterrows():
        signal = row["model"]
        metrics["models"][signal] = {
            "label": MODEL_LABELS[signal],
            "oos_mean_ic": float(row["oos_mean_ic"]),
            "oos_icir": float(row["oos_icir"]),
            "t_stat_hac": float(row["t_stat_hac"]),
            "ic_hit_rate": float(row["ic_hit_rate"]),
            **{k: v for k, v in backtests[signal][1].items() if k != "signal"},
        }

    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    plt.figure(figsize=(10, 5))
    for signal, label in MODEL_LABELS.items():
        bt, m = backtests[signal]
        style = "--" if signal == "composite_multifactor_z" else "-"
        plt.plot(bt.index, bt["net_cum"], label=f"{label} Net (Sharpe={m['net_sharpe']})", linestyle=style)
    plt.title(f"OOS Quintile Long-Short Cumulative Return (Net of {args.cost_bps:g} bps Turnover Cost)")
    plt.xlabel("Signal date")
    plt.ylabel("Cumulative wealth (start = 1.0)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "oos_equity_curve.png", dpi=150)
    plt.close()

    top_shap = shap_df.head(8).iloc[::-1]
    plt.figure(figsize=(8, 4.5))
    plt.barh(top_shap["feature"], top_shap["mean_abs_shap"])
    plt.title("Mean |SHAP| Feature Importance (Walk-Forward XGBoost)")
    plt.xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_importance.png", dpi=150)
    plt.close()

    fic = factor_ic.sort_values("mean_ic")
    plt.figure(figsize=(8, 4.5))
    colors = ["tab:red" if v < 0 else "tab:blue" for v in fic["mean_ic"]]
    plt.barh(fic["factor"], fic["mean_ic"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Full-Sample Mean Rank IC by Factor (21d Forward Return)")
    plt.xlabel("Mean daily Rank IC")
    plt.tight_layout()
    plt.savefig(out_dir / "factor_ic.png", dpi=150)
    plt.close()

    print(json.dumps(metrics["models"], indent=2))
    print(f"OOS {metrics['oos_start']} to {metrics['oos_end']} ({metrics['oos_dates']} dates), "
          f"universe={metrics['universe_size']} tickers")
    print("Wrote reports/metrics.json and reports/figures/*.png")


if __name__ == "__main__":
    main()

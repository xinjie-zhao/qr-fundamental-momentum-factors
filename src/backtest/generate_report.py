from pathlib import Path
import matplotlib.pyplot as plt

from src.data.ingest import fetch_daily_prices
from src.data.sec_fundamentals import fetch_sec_fundamentals
from src.data.pit_alignment import align_point_in_time
from src.factors.build_factors import build_price_factors, merge_and_build_all_factors
from src.models.walk_forward import run_walk_forward_models
from src.backtest.portfolio import run_long_short_backtest


def main() -> None:
    out_dir = Path("reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    prices = fetch_daily_prices(start="2022-01-01", end="2026-12-01")
    fund = fetch_sec_fundamentals()
    aligned = align_point_in_time(fund, prices["date"], filing_lag_days=1)
    panel = merge_and_build_all_factors(build_price_factors(prices), aligned)

    oos, shap_df = run_walk_forward_models(panel)

    bt_ridge, m_ridge = run_long_short_backtest(oos, "pred_ridge", cost_bps=10.0)
    bt_xgb, m_xgb = run_long_short_backtest(oos, "pred_xgb", cost_bps=10.0)
    bt_eq, m_eq = run_long_short_backtest(oos, "composite_multifactor_z", cost_bps=10.0)

    plt.figure(figsize=(10, 5))
    plt.plot(bt_ridge.index, bt_ridge["net_cum"], label=f"Ridge Net (Sharpe={m_ridge['net_sharpe']})")
    plt.plot(bt_xgb.index, bt_xgb["net_cum"], label=f"XGBoost Net (Sharpe={m_xgb['net_sharpe']})")
    plt.plot(bt_eq.index, bt_eq["net_cum"], label=f"Equal-Wt Net (Sharpe={m_eq['net_sharpe']})", linestyle="--")
    plt.title("Purged Walk-Forward Long-Short Cumulative Return (Net of 10 bps Turnover Cost)")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Wealth (Start = 1.0)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "oos_equity_curve.png", dpi=150)
    plt.close()

    top_shap = shap_df.head(8).iloc[::-1]
    plt.figure(figsize=(8, 4.5))
    plt.barh(top_shap["feature"], top_shap["mean_abs_shap"])
    plt.title("Mean |SHAP| Feature Importance (Walk-Forward XGBoost)")
    plt.xlabel("Mean |SHAP Value|")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_importance.png", dpi=150)
    plt.close()

    print("Ridge metrics:", m_ridge)
    print("XGB metrics:", m_xgb)
    print("Equal-wt metrics:", m_eq)


if __name__ == "__main__":
    main()

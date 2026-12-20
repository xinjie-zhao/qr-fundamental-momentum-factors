from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import xgboost as xgb
import shap

FEATURE_COLS = [
    "mom_12m_skip_1m_z",
    "mom_6m_skip_1m_z",
    "rev_1m_z",
    "neg_vol_21d_z",
    "vol_surge_21d_z",
    "roe_raw_z",
    "roa_raw_z",
    "roe_chg_1q_z",
    "roa_chg_1q_z",
    "qual_x_mom_z",
]


def run_walk_forward_models(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    target_col: str = "fwd_ret_21d",
    train_days: int = 252,
    test_days: int = 63,
    embargo_days: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Purged walk-forward evaluation comparing Equal-Weight, Ridge, and XGBoost."""
    clean = df.dropna(subset=feature_cols + [target_col]).copy()
    dates = sorted(clean["date"].unique())

    preds_list: list[pd.DataFrame] = []
    shap_rows: list[np.ndarray] = []

    idx = train_days + embargo_days
    while idx + test_days <= len(dates):
        train_end_idx = idx - embargo_days
        train_dates = set(dates[train_end_idx - train_days : train_end_idx])
        test_dates = set(dates[idx : idx + test_days])

        train_df = clean[clean["date"].isin(train_dates)]
        test_df = clean[clean["date"].isin(test_dates)].copy()

        X_train, y_train = train_df[feature_cols], train_df[target_col]
        X_test = test_df[feature_cols]

        ridge = Ridge(alpha=10.0)
        ridge.fit(X_train, y_train)
        test_df["pred_ridge"] = ridge.predict(X_test)

        gbdt = xgb.XGBRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=1,
        )
        gbdt.fit(X_train, y_train)
        test_df["pred_xgb"] = gbdt.predict(X_test)

        explainer = shap.TreeExplainer(gbdt)
        shap_vals = explainer.shap_values(X_test)
        shap_rows.append(np.abs(shap_vals).mean(axis=0))

        preds_list.append(
            test_df[["date", "ticker", target_col, "composite_multifactor_z", "pred_ridge", "pred_xgb"]]
        )
        idx += test_days

    oos_preds = pd.concat(preds_list, ignore_index=True)
    shap_summary = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_abs_shap": np.mean(shap_rows, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return oos_preds, shap_summary


def evaluate_oos_predictions(oos_preds: pd.DataFrame, target_col: str = "fwd_ret_21d") -> pd.DataFrame:
    """Compute out-of-sample Rank IC and ICIR across candidate signal models."""
    rows = []
    for col in ["composite_multifactor_z", "pred_ridge", "pred_xgb"]:
        ics = []
        for _, grp in oos_preds.groupby("date"):
            if len(grp) < 5 or grp[col].nunique() < 2:
                continue
            ic, _ = spearmanr(grp[col], grp[target_col])
            if np.isfinite(ic):
                ics.append(float(ic))
        s = pd.Series(ics)
        rows.append(
            {
                "model": col,
                "oos_dates": len(s),
                "oos_mean_ic": round(float(s.mean()), 4),
                "oos_icir": round(float(s.mean() / s.std(ddof=1)), 4),
                "hit_rate": round(float((s > 0).mean()), 4),
            }
        )
    return pd.DataFrame(rows)

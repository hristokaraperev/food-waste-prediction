"""Seed-sensitivity check for the group-addition experiment's headline result.

`group_addition_results.csv` reports single-seed, single-run numbers (e.g. step6 full-48
XGBoost MAE vs loo_-raw_erp XGBoost MAE). With a per-config re-tuned Tweedie power and no
repetition, an observed gap could be seed noise rather than a real effect of removing the
raw ERP features. This script re-runs just the two configs at the center of that claim
(step6 = full 48 features, loo_-raw_erp = 41 features) across 5 seeds for both XGBoost and
LightGBM, reporting mean +/- std MAE so the headline claim can be checked against the spread.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_addition import load_data, ALL_48, RAW_ERP, VAL_FRAC, TWEEDIE_GRID  # noqa: E402

OUT_DIR = ROOT / "results" / "ablation"
TARGET = "waste_qty_target"
SEEDS = [42, 1, 7, 123, 2024]

CONFIGS = {
    "step6_full48": ALL_48,
    "loo_-raw_erp": [c for c in ALL_48 if c not in RAW_ERP],
}


def fit_eval_seeded(train_df, test_df, feature_cols, seed, model_family):
    """Fit one model family with one seed (same protocol as group_addition) and return (MAE, p)."""
    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET].values
    X_test = test_df[feature_cols].values
    y_test = test_df[TARGET].values

    val_size = max(1, int(len(X_train) * VAL_FRAC))
    X_fit, X_val = X_train[:-val_size], X_train[-val_size:]
    y_fit, y_val = y_train[:-val_size], y_train[-val_size:]

    best_p, best_spike_mae, best_model = None, np.inf, None
    for p in TWEEDIE_GRID:
        if model_family == "xgboost":
            model = xgb.XGBRegressor(
                objective="reg:tweedie", tweedie_variance_power=p,
                n_estimators=150, learning_rate=0.05, max_depth=6,
                random_state=seed, n_jobs=-1,
            )
        else:
            model = lgb.LGBMRegressor(
                objective="tweedie", tweedie_variance_power=p,
                n_estimators=150, learning_rate=0.05, max_depth=6,
                verbose=-1, random_state=seed,
            )
        model.fit(X_fit, y_fit)
        val_preds = np.maximum(model.predict(X_val), 0)
        nz = y_val > 0
        spike_mae = (
            mean_absolute_error(y_val[nz], val_preds[nz]) if nz.any()
            else mean_absolute_error(y_val, val_preds)
        )
        if spike_mae < best_spike_mae:
            best_spike_mae, best_p, best_model = spike_mae, p, model

    test_preds = np.maximum(best_model.predict(X_test), 0)
    mae = mean_absolute_error(y_test, test_preds)
    return mae, best_p


def main():
    """Re-run the two headline configs across 5 seeds and compare the gap to the seed spread."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading train/test panels...")
    train_df, test_df = load_data()

    rows = []
    for config_name, cols in CONFIGS.items():
        for model_family in ("xgboost", "lightgbm"):
            for seed in SEEDS:
                t0 = time.perf_counter()
                mae, best_p = fit_eval_seeded(train_df, test_df, cols, seed, model_family)
                dt = time.perf_counter() - t0
                rows.append({
                    "config": config_name, "model_family": model_family, "seed": seed,
                    "n_features": len(cols), "MAE": mae, "best_tweedie_p": best_p, "fit_time_s": dt,
                })
                print(f"  {config_name}/{model_family}/seed={seed}: MAE={mae:.4f} p={best_p} ({dt:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sensitivity_check_results.csv", index=False)

    print("\n=== Summary: mean +/- std MAE across 5 seeds ===")
    summary = df.groupby(["config", "model_family"])["MAE"].agg(["mean", "std", "min", "max"])
    print(summary.to_string())
    summary.to_csv(OUT_DIR / "sensitivity_check_summary.csv")

    print("\n=== Is the step6 -> loo_-raw_erp gap larger than the seed-to-seed noise? ===")
    for model_family in ("xgboost", "lightgbm"):
        s6 = df[(df["config"] == "step6_full48") & (df["model_family"] == model_family)]["MAE"]
        loo = df[(df["config"] == "loo_-raw_erp") & (df["model_family"] == model_family)]["MAE"]
        gap = s6.mean() - loo.mean()
        pooled_std = np.sqrt((s6.std() ** 2 + loo.std() ** 2) / 2)
        print(
            f"{model_family}: step6 MAE={s6.mean():.4f}+/-{s6.std():.4f}, "
            f"loo_-raw_erp MAE={loo.mean():.4f}+/-{loo.std():.4f}, "
            f"gap={gap:.4f} ({'>' if abs(gap) > pooled_std else '<='} 1 pooled std={pooled_std:.4f})"
        )


if __name__ == "__main__":
    main()

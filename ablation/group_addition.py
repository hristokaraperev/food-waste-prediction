"""Cumulative feature-group addition experiment.

Shows where the predictive signal actually lives among the 48 features by adding feature
groups one at a time (and, for robustness, removing one group at a time from the full 48),
replicating models/train.py's protocol exactly: tail-10% temporal validation split, XGBoost /
LightGBM with the paper's hyperparameters, Tweedie power grid selected by validation Spike MAE,
final evaluation on the full 54,270-row test set.

Standalone rather than driving models/train.py directly: train.py is monolithic (trains all
8 models + SHAP + NN sequence machinery per run) and has no column-subset hook; this script
imports only the pieces needed (metrics from models/metrics.py) and reuses the same
hyperparameters/protocol values found in models/train.py.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
from metrics import ResultsCollector  # noqa: E402 (same formulas as models/evaluation.py)

TRAIN_PATH = ROOT / "artifacts" / "train" / "train_features_final.csv"
TEST_PATH = ROOT / "artifacts" / "test" / "test_features_final.csv"
OUT_DIR = ROOT / "results" / "ablation"
TARGET = "waste_qty_target"
SEED = 42
VAL_FRAC = 0.1
TWEEDIE_GRID = np.round(np.linspace(1.1, 1.9, 9), 1)

# Feature groups, in the cumulative addition order used in the paper's narrative.
RAW_ERP = ["delivery_qty", "sale_qty", "delivery_count", "sale_count",
           "avg_price_in", "avg_price_out", "discount_sum"]
INVENTORY = ["stock_level", "weighted_stock_age"]
SUPPLIER = ["delivery_schedule_vol_90d", "delivery_qty_cv_90d", "price_in_vol_30d",
            "procurement_shock_30d", "discount_momentum_3d", "historical_fragility_90d",
            "days_out_of_stock", "country_del_vol_14d", "country_del_vol_90d",
            "country_macro_drop_ratio", "days_since_last_delivery"]
KM = ["km_survival_prob", "km_hazard_rate", "km_high_risk_flag", "km_risk_tier"]
WEATHER = ["temp_volatility_7d", "water_balance_7d", "thermal_stress_index", "dew_point_spread",
           "temp_diurnal_range", "cooling_degree_days", "wet_bulb_temp_mean", "wind_speed_max",
           "is_rainy", "is_extreme_precip", "consecutive_days_above_25c"]
CALENDAR = ["days_since_major_holiday", "is_national_holiday", "days_to_orthodox_easter",
            "is_day_before_holiday", "is_day_after_holiday", "is_bridge_day",
            "wholesale_holiday_buildup", "is_major_name_day", "is_payday_window",
            "post_holiday_hangover_3d", "school_transition_week",
            "day_of_week_sin", "day_of_week_cos"]

GROUPS = [
    ("raw_erp", RAW_ERP),
    ("inventory", INVENTORY),
    ("supplier", SUPPLIER),
    ("km", KM),
    ("weather", WEATHER),
    ("calendar", CALENDAR),
]

ALL_48 = [f for _, cols in GROUPS for f in cols]


def load_data():
    """Load the train/test panels sorted like models/train.py, NaN-filled over the 48 features."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    train_df = train_df.sort_values(["date", "GoodID"]).reset_index(drop=True)
    test_df = test_df.sort_values(["date", "GoodID"]).reset_index(drop=True)
    train_df[ALL_48] = train_df[ALL_48].fillna(0)
    test_df[ALL_48] = test_df[ALL_48].fillna(0)
    return train_df, test_df


def fit_eval_one_config(
    train_df, test_df, feature_cols, config_name, collector, results_rows, checkpoint_path,
):
    """Fit XGBoost and LightGBM on one feature subset and record test metrics.

    Replicates models/train.py's protocol: tail-10% temporal validation split
    and Tweedie power selected by validation spike MAE. Results are appended
    to the checkpoint CSV after every fit so interrupted runs can resume.
    """
    done = set()
    if checkpoint_path.exists():
        done_df = pd.read_csv(checkpoint_path)
        done = set(zip(done_df["config"], done_df["model_family"]))

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET].values
    X_test = test_df[feature_cols].values
    y_test = test_df[TARGET].values

    val_size = max(1, int(len(X_train) * VAL_FRAC))
    X_fit, X_val = X_train[:-val_size], X_train[-val_size:]
    y_fit, y_val = y_train[:-val_size], y_train[-val_size:]

    for model_family, ModelCls, objective_key in [
        ("xgboost", xgb.XGBRegressor, "objective"),
        ("lightgbm", lgb.LGBMRegressor, "objective"),
    ]:
        if (config_name, model_family) in done:
            print(f"  [skip, cached] {config_name} / {model_family}")
            continue

        t0 = time.perf_counter()
        best_p, best_spike_mae, best_model = None, np.inf, None
        for p in TWEEDIE_GRID:
            if model_family == "xgboost":
                model = xgb.XGBRegressor(
                    objective="reg:tweedie", tweedie_variance_power=p,
                    n_estimators=150, learning_rate=0.05, max_depth=6,
                    random_state=SEED, n_jobs=-1,
                )
            else:
                model = lgb.LGBMRegressor(
                    objective="tweedie", tweedie_variance_power=p,
                    n_estimators=150, learning_rate=0.05, max_depth=6,
                    verbose=-1, random_state=SEED,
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
        row = collector.evaluate(y_test, test_preds, f"{config_name}__{model_family}", p=best_p)
        row["config"] = config_name
        row["model_family"] = model_family
        row["n_features"] = len(feature_cols)
        row["best_tweedie_p"] = best_p
        row["fit_time_s"] = time.perf_counter() - t0
        results_rows.append(row)

        pd.DataFrame(results_rows).to_csv(checkpoint_path, index=False)
        print(
            f"  {config_name} / {model_family}: n_feat={len(feature_cols)} p={best_p} "
            f"MAE={row['MAE']:.3f} ({row['fit_time_s']:.1f}s)"
        )


def main():
    """Run the cumulative-addition and leave-one-group-out experiments and plot MAE."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUT_DIR / "group_addition_results.csv"

    print("Loading train/test panels...")
    train_df, test_df = load_data()

    collector = ResultsCollector()
    results_rows = []
    if checkpoint_path.exists():
        results_rows = pd.read_csv(checkpoint_path).to_dict("records")
        for r in results_rows:
            collector._rows.append(r)
        print(f"Resuming from checkpoint: {len(results_rows)} rows already done.")

    # --- Cumulative addition ---
    cumulative_cols: list[str] = []
    for step, (group_name, cols) in enumerate(GROUPS, start=1):
        cumulative_cols = cumulative_cols + cols
        config_name = f"step{step}_+{group_name}"
        print(f"\n=== {config_name} ({len(cumulative_cols)} features) ===")
        fit_eval_one_config(
            train_df, test_df, cumulative_cols, config_name, collector, results_rows, checkpoint_path,
        )

    assert set(cumulative_cols) == set(ALL_48), "Cumulative set does not match canonical 48 features"

    # --- Leave-one-group-out from the full 48 ---
    for group_name, cols in GROUPS:
        loo_cols = [c for c in ALL_48 if c not in cols]
        config_name = f"loo_-{group_name}"
        print(f"\n=== {config_name} ({len(loo_cols)} features) ===")
        fit_eval_one_config(
            train_df, test_df, loo_cols, config_name, collector, results_rows, checkpoint_path,
        )

    final_df = pd.DataFrame(results_rows)
    final_df.to_csv(checkpoint_path, index=False)

    # --- Plot: MAE vs cumulative step ---
    cum_df = final_df[final_df["config"].str.startswith("step")].copy()
    cum_df["step_num"] = cum_df["config"].str.extract(r"step(\d+)").astype(int)
    cum_df = cum_df.sort_values(["model_family", "step_num"])

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_family, g in cum_df.groupby("model_family"):
        ax.plot(g["n_features"], g["MAE"], marker="o", label=model_family)
    ax.axhline(3.379, color="gray", linestyle="--", label="7-day baseline (MAE=3.379)")
    ax.set_xlabel("Cumulative number of features")
    ax.set_ylabel("Test MAE")
    ax.set_title("MAE vs. cumulative feature-group addition")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "group_addition_mae.png", dpi=150)
    plt.close("all")

    print(f"\nDone. Results in {checkpoint_path}")


if __name__ == "__main__":
    main()

"""
Waste prediction model training and evaluation pipeline.

Trains three baselines and seven learned models on the feature-engineered
daily panel and saves all results to disk for analysis.

Baselines:
    0.  Historical Baseline (7-day rolling average of waste_qty_target)
    B1. Historical Mean (Calendar Week) — seasonality benchmark: mean waste
        for the same ISO calendar week across all training years, per GoodID
        (paper §5).  Captures annual agricultural cycles; tends to predict
        small fractional values for every day (may hurt zero-accuracy).
    B2. Spoilage Threshold (Industry Heuristic) — if a product's
        weighted_stock_age exceeds a category-specific threshold the full
        current stock_level is written off; otherwise predict 0 (paper §5).
        Directly challenges the KM hazard rate; over-predicts on the tail.

Learned models:
    1. Random Forest (MSE)
    2. XGBoost (Tweedie, grid-searched power)
    3. LightGBM (Tweedie, grid-searched power)
    4. LSTM (PyTorch + Tweedie, grid-searched power)
    5. Causal TCN (PyTorch + Tweedie, grid-searched power)
    6. Ensemble + Strict Hurdle (XGBoost + LightGBM blend)
    7. TabNet (PyTorch + Tweedie, optional — requires pytorch-tabnet)

Inputs:
    --train-input  Training features CSV (output of pipeline.py --mode full)
    --test-input   Test features CSV (same feature pipeline)

Outputs (saved to --results-dir):
    results_summary.csv             — metrics table, all models
    results_summary_aligned.csv     — same but NN-comparable row subset only
    predictions_<model>.csv         — per-row predictions vs actuals
    feature_importance_<model>.csv  — feature importances (tree models)
    run_metadata.json               — feature list, data info, hyperparameters
    shap/                           — SHAP values, plots, cross-model ranking

Usage (full 48-feature regime; see the README for the 20- and 7-feature runs):
    python models/train.py \\
        --train-input artifacts/train/train_features_final.csv \\
        --test-input  artifacts/test/test_features_final.csv \\
        --results-dir results/h1_full_48 --top-features 0
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import xgboost as xgb
import lightgbm as lgb

# ---------------------------------------------------------------------------
# Path setup: repo root (for config) + models/ dir (for sibling modules)
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))            # models/ — for definitions, evaluation
sys.path.insert(0, str(_HERE.parent))     # repo root — for config

from definitions import (
    SEED, LOOKBACK, BATCH_SIZE, NN_EPOCHS,
    TweedieLoss, LSTMModel, TCNModel,
    create_sequences, train_nn, predict_nn,
)
from evaluation import (
    ResultsCollector,
    save_predictions, save_feature_importance, save_run_metadata,
    run_tree_shap_analysis,
)

try:
    from pytorch_tabnet.tab_model import TabNetRegressor
    TABNET_AVAILABLE = True
except ImportError:
    TABNET_AVAILABLE = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_REPO = _HERE.parent

DEFAULT_TRAIN_CSV = _REPO / "artifacts" / "train" / "train_features_final.csv"
DEFAULT_TEST_CSV = _REPO / "artifacts" / "test" / "test_features_final.csv"
DEFAULT_RESULTS_DIR = _REPO / "results"

TARGET_REGRESSION = "waste_qty_target"
TARGET_CLASSIFICATION = "waste_event"
ID_COLS = ["GoodID", "date"]
META_COLS = ["Name", "Country", "Category", "Subcategory"]

VAL_FRAC = 0.1

DEFAULT_TOP_FEATURES: int | None = None  # None = train on all features
DEFAULT_TOP_GOODS_BY_WASTE: int | None = None
DEFAULT_FEATURE_RANKING_CSV: Path = _REPO / "artifacts" / "shap_cross_model_ranking.csv"

# ---------------------------------------------------------------------------
# Baseline B2: per-category spoilage thresholds (days of weighted_stock_age).
# Key = lowercase substring matched against the Category column value.
# Add or adjust entries to reflect domain knowledge; the default fallback
# applies when no key matches.
# ---------------------------------------------------------------------------

SPOILAGE_THRESHOLDS: dict[str, float] = {
    "herb":       4.0,
    "leafy":      4.0,
    "berry":      5.0,
    "mushroom":   3.0,
    "fruit":      7.0,
    "vegetable":  7.0,
}
SPOILAGE_THRESHOLD_DEFAULT: float = 7.0

# Column names used by the spoilage-threshold baseline.
# Override here if the pipeline uses different names.
SPOILAGE_AGE_COL: str = "weighted_stock_age"
SPOILAGE_STOCK_COL: str = "stock_level"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# =========================================================================
# Ensemble wrapper
# =========================================================================

class EnsembleHurdleModel:
    """50/50 blend of XGBoost + LightGBM with a strict zero hurdle.

    Predictions are forced to zero when both component models predict
    below the threshold, eliminating false positives on zero-waste days.
    """

    def __init__(self, model_xgb, model_lgb, threshold: float = 0.1):
        """Args: threshold: both members predicting below this forces a zero."""
        self.model_xgb = model_xgb
        self.model_lgb = model_lgb
        self.threshold = threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Average the two members' predictions, forcing zero where both fall below threshold."""
        pred_xgb = np.maximum(self.model_xgb.predict(X), 0)
        pred_lgb = np.maximum(self.model_lgb.predict(X), 0)
        ensemble_pred = (pred_xgb * 0.5) + (pred_lgb * 0.5)
        mask_zero = (pred_xgb < self.threshold) & (pred_lgb < self.threshold)
        final_pred = np.copy(ensemble_pred)
        final_pred[mask_zero] = 0.0
        return final_pred


# =========================================================================
# Additional baselines (B1 and B2, paper §5)
# =========================================================================

def compute_seasonality_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Compute Baseline B1: Product-Level Historical Mean (Seasonality Benchmark).

    For each (GoodID, ISO calendar week number), average waste_qty_target
    across *all* training years for that week.  Each test row then looks up
    its own (GoodID, ISO week) pair.

    Design rationale
    ----------------
    Fresh produce is governed by annual agricultural cycles (berry season,
    root-vegetable harvest windows, etc.).  The 7-day rolling average captures
    within-week micro-cycles; this baseline captures the complementary
    macro-seasonal signal.

    Known limitation
    ----------------
    Because waste_qty_target is heavily zero-inflated, the per-week mean
    will be a small positive fraction for most rows rather than exactly zero.
    Expect decent overall MAE but degraded zero-day accuracy vs. the 7-day
    baseline.

    Args:
        train_df: Training DataFrame.  Must contain 'GoodID', 'date', and
                  TARGET_REGRESSION columns.
        test_df:  Test DataFrame.  Must contain 'GoodID' and 'date' columns.
                  Row order is preserved in the returned array.

    Returns:
        1-D float array of length len(test_df), row-aligned with test_df.
        Unknown (GoodID, ISO week) pairs receive 0.0.
    """
    # --- Build per-(GoodID, ISO week) mean from training data ---
    train_copy = train_df[["GoodID", "date", TARGET_REGRESSION]].copy()
    train_copy["date"] = pd.to_datetime(train_copy["date"])
    # isocalendar().week returns UInt32; cast to plain int for merge safety
    train_copy["iso_week"] = train_copy["date"].dt.isocalendar().week.astype(int)

    hist_mean = (
        train_copy.groupby(["GoodID", "iso_week"])[TARGET_REGRESSION]
        .mean()
        .rename("_hist_mean_waste")
        .reset_index()
    )
    logger.debug(
        "Seasonality baseline: %d unique (GoodID, ISO-week) pairs in training.",
        len(hist_mean),
    )

    # --- Look up each test row, preserving original row order ---
    test_copy = test_df[["GoodID", "date"]].copy()
    test_copy["date"] = pd.to_datetime(test_copy["date"])
    test_copy["iso_week"] = test_copy["date"].dt.isocalendar().week.astype(int)
    # Tag original position so we can restore order after the left-merge
    test_copy["_orig_idx"] = np.arange(len(test_copy))

    merged = test_copy.merge(hist_mean, on=["GoodID", "iso_week"], how="left")
    merged["_hist_mean_waste"] = merged["_hist_mean_waste"].fillna(0.0)
    merged = merged.sort_values("_orig_idx").reset_index(drop=True)

    n_unknown = int(merged["_hist_mean_waste"].eq(0.0).sum())
    logger.info(
        "Seasonality baseline: %d / %d test rows have no historical match "
        "(predict 0.0); %d rows have a non-zero estimate.",
        n_unknown,
        len(merged),
        len(merged) - n_unknown,
    )

    return merged["_hist_mean_waste"].to_numpy(dtype=np.float64)


def _get_category_threshold(category: str | None) -> float:
    """Return the spoilage threshold (days) for a given product category string.

    Performs case-insensitive substring matching against SPOILAGE_THRESHOLDS.
    Falls back to SPOILAGE_THRESHOLD_DEFAULT when no key matches.

    Args:
        category: Raw Category string from the dataset (may be None/NaN).

    Returns:
        Threshold in days (float).
    """
    if not category or (isinstance(category, float) and np.isnan(category)):
        return SPOILAGE_THRESHOLD_DEFAULT
    cat_lower = str(category).lower()
    for key, threshold in SPOILAGE_THRESHOLDS.items():
        if key in cat_lower:
            return threshold
    return SPOILAGE_THRESHOLD_DEFAULT


def compute_spoilage_threshold_baseline(
    test_df: pd.DataFrame,
    age_col: str = SPOILAGE_AGE_COL,
    stock_col: str = SPOILAGE_STOCK_COL,
) -> np.ndarray:
    """Compute Baseline B2: Fixed Spoilage Threshold (Industry Heuristic).

    Mimics the warehouse manager heuristic: once a product's weighted average
    stock age exceeds a category-specific threshold it is fully written off
    (predict stock_level); otherwise predict 0.

    Design rationale
    ----------------
    Perishability risk is a direct function of stock age.  By encoding static
    category thresholds this baseline challenges the KM survival/hazard model
    without any learned parameters.

    Known limitation
    ----------------
    Demand is entirely ignored.  Everything over the threshold is assumed to
    spoil immediately, which will likely produce large over-predictions on the
    upper tail of the waste distribution.

    Graceful degradation
    --------------------
    * Missing age_col   → all predictions are 0.0 (threshold never fires).
    * Missing stock_col → triggered rows predict 1.0 as a unit placeholder.

    Args:
        test_df:   Test DataFrame.  Should contain 'Category', age_col, and
                   stock_col columns.  Row order is preserved.
        age_col:   Column name for the weighted average stock age in days.
                   Default: SPOILAGE_AGE_COL.
        stock_col: Column name for the current stock level.
                   Default: SPOILAGE_STOCK_COL.

    Returns:
        1-D float array of length len(test_df), row-aligned with test_df.
    """
    # --- Check required columns ---
    if age_col not in test_df.columns:
        logger.warning(
            "Spoilage threshold baseline: column '%s' not found in test data. "
            "All predictions default to 0.0.  "
            "Check that the pipeline outputs this column or update SPOILAGE_AGE_COL.",
            age_col,
        )
        return np.zeros(len(test_df), dtype=np.float64)

    # --- Resolve per-row thresholds from Category ---
    if "Category" in test_df.columns:
        thresholds = test_df["Category"].apply(_get_category_threshold).to_numpy()
    else:
        logger.warning(
            "Spoilage threshold baseline: 'Category' column not found. "
            "Applying global default threshold (%.1f days) to all rows.",
            SPOILAGE_THRESHOLD_DEFAULT,
        )
        thresholds = np.full(len(test_df), SPOILAGE_THRESHOLD_DEFAULT)

    age_values = test_df[age_col].fillna(0.0).to_numpy(dtype=np.float64)
    triggered = age_values > thresholds  # boolean mask

    # --- Resolve stock level for triggered rows ---
    if stock_col in test_df.columns:
        stock_values = test_df[stock_col].fillna(0.0).to_numpy(dtype=np.float64)
    else:
        logger.warning(
            "Spoilage threshold baseline: column '%s' not found in test data. "
            "Using 1.0 as a unit placeholder for triggered rows.  "
            "Check that the pipeline outputs this column or update SPOILAGE_STOCK_COL.",
            stock_col,
        )
        stock_values = np.ones(len(test_df), dtype=np.float64)

    preds = np.where(triggered, stock_values, 0.0)

    n_triggered = int(triggered.sum())
    logger.info(
        "Spoilage threshold baseline: %d / %d test rows triggered (%.1f%%) — "
        "predicting stock write-off.",
        n_triggered,
        len(test_df),
        100.0 * n_triggered / max(len(test_df), 1),
    )

    return preds


# =========================================================================
# Data loading
# =========================================================================

def load_data(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load a feature panel CSV and identify feature columns.

    Feature columns = all numeric columns except identifiers, metadata,
    and target columns.

    Returns:
        (df, feature_names)
    """
    logger.info("Loading data from %s", path)

    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns", *df.shape)

    if TARGET_REGRESSION not in df.columns:
        raise ValueError(f"Target column '{TARGET_REGRESSION}' not found in data")

    exclude = set(ID_COLS + META_COLS + [TARGET_REGRESSION, TARGET_CLASSIFICATION])
    feature_names = [
        c for c in df.columns
        if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]
    ]
    logger.info("Identified %d feature columns", len(feature_names))

    n_nans = df[feature_names].isna().sum().sum()
    if n_nans > 0:
        logger.warning("Filling %d NaN values in features with 0", n_nans)
        df[feature_names] = df[feature_names].fillna(0)

    df[TARGET_REGRESSION] = df[TARGET_REGRESSION].fillna(0)

    return df, feature_names


def load_train_test_data(
    train_path: Path,
    test_path: Path,
    feature_names: list[str],
    top_goods: int | None = None,
) -> dict:
    """Load separate train and test CSVs and compute all historical baselines.

    Three baselines are computed without future leakage:

    * baseline_preds            — 7-day rolling mean (shifted by 1) per GoodID,
                                  computed on the concatenated train+test timeline.
    * baseline_seasonality_preds — mean waste for the same ISO calendar week
                                  across all training years, per GoodID (B1).
    * baseline_threshold_preds  — fixed spoilage threshold write-off using
                                  weighted_stock_age and stock_level (B2).

    Args:
        train_path: Path to the training features CSV.
        test_path: Path to the test features CSV.
        feature_names: Feature column names from load_data().
        top_goods: If set, keep only the top-N goods by non-zero-waste-day
            count in the train split (ablation for signal-dense goods).

    Returns:
        dict with X_train, y_train, X_test, y_test, train_df, test_df,
        baseline_preds, baseline_seasonality_preds, baseline_threshold_preds.
    """
    if not train_path.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_path}")
    train_df = pd.read_csv(train_path)
    train_df = train_df.sort_values(["date", "GoodID"]).reset_index(drop=True)
    logger.info(
        "Train: %d rows × %d cols (%s → %s)",
        len(train_df), len(train_df.columns),
        train_df["date"].iloc[0], train_df["date"].iloc[-1],
    )

    if not test_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_path}")
    test_df = pd.read_csv(test_path)
    test_df = test_df.sort_values(["date", "GoodID"]).reset_index(drop=True)
    logger.info(
        "Test:  %d rows × %d cols (%s → %s)",
        len(test_df), len(test_df.columns),
        test_df["date"].iloc[0], test_df["date"].iloc[-1],
    )

    if top_goods is not None:
        nonzero_days = (
            train_df.assign(_nz=(train_df[TARGET_REGRESSION].fillna(0) > 0).astype(int))
            .groupby("GoodID")["_nz"].sum()
            .sort_values(ascending=False)
        )
        total_goods = len(nonzero_days)
        if top_goods >= total_goods:
            logger.info(
                "top_goods=%d >= total goods=%d; no filtering applied.",
                top_goods, total_goods,
            )
        else:
            keep_ids = set(nonzero_days.head(top_goods).index)
            before_train, before_test = len(train_df), len(test_df)
            train_df = train_df[train_df["GoodID"].isin(keep_ids)].reset_index(drop=True)
            test_df = test_df[test_df["GoodID"].isin(keep_ids)].reset_index(drop=True)
            logger.info(
                "Filtered to top %d of %d goods. Train: %d → %d rows; Test: %d → %d rows.",
                top_goods, total_goods, before_train, len(train_df), before_test, len(test_df),
            )

    train_features = set(feature_names)
    test_features = {
        c for c in test_df.columns
        if c not in set(ID_COLS + META_COLS + [TARGET_REGRESSION, TARGET_CLASSIFICATION])
        and test_df[c].dtype in [np.float64, np.int64, np.float32, np.int32]
    }
    missing_in_test = train_features - test_features
    if missing_in_test:
        raise ValueError(
            f"Test data is missing {len(missing_in_test)} feature columns "
            f"present in training: {sorted(missing_in_test)}"
        )
    extra_in_test = test_features - train_features
    if extra_in_test:
        logger.warning("Features in test but not in train (ignored): %s", extra_in_test)

    n_nans = test_df[feature_names].isna().sum().sum()
    if n_nans > 0:
        logger.warning("Filling %d NaN values in test features with 0", n_nans)
        test_df[feature_names] = test_df[feature_names].fillna(0)
    test_df[TARGET_REGRESSION] = test_df[TARGET_REGRESSION].fillna(0)

    # --- Baseline 0: 7-day rolling mean (existing) ---
    combined = pd.concat([train_df, test_df], ignore_index=True)
    combined = combined.sort_values(["GoodID", "date"]).reset_index(drop=True)
    combined["_baseline_7d"] = (
        combined.groupby("GoodID")[TARGET_REGRESSION]
        .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
        .fillna(0)
    )

    test_min_date = test_df["date"].min()
    baseline_test = combined[combined["date"] >= test_min_date].copy()
    baseline_test = baseline_test.sort_values(["date", "GoodID"]).reset_index(drop=True)

    # --- Baseline B1: product-level historical mean by ISO calendar week ---
    logger.info("Computing Baseline B1: Historical Mean (Calendar Week)...")
    baseline_seasonality_preds = compute_seasonality_baseline(train_df, test_df)

    # --- Baseline B2: fixed spoilage threshold (industry heuristic) ---
    logger.info("Computing Baseline B2: Fixed Spoilage Threshold (Industry Heuristic)...")
    baseline_threshold_preds = compute_spoilage_threshold_baseline(test_df)

    logger.info(
        "Loaded train=%d / test=%d rows. Baseline computed on %d combined rows.",
        len(train_df), len(test_df), len(combined),
    )

    return {
        "X_train": train_df[feature_names].values,
        "y_train": train_df[TARGET_REGRESSION].values,
        "X_test": test_df[feature_names].values,
        "y_test": test_df[TARGET_REGRESSION].values,
        "train_df": train_df,
        "test_df": test_df,
        "baseline_preds": baseline_test["_baseline_7d"].values,
        "baseline_seasonality_preds": baseline_seasonality_preds,
        "baseline_threshold_preds": baseline_threshold_preds,
    }


# =========================================================================
# Feature selection
# =========================================================================

def select_top_features(
    feature_names: list[str],
    top_n: int,
    ranking_csv: Path,
) -> list[str]:
    """Select the top-N most important features from a SHAP ranking CSV.

    Auto-detects the ranking column:
        avg_rank       — cross-model ranking (lower = more important)
        mean_abs_shap  — per-model importance (higher = more important)
        rank           — generic rank column (lower = more important)

    Returns the selected feature names preserving original column order
    from feature_names (important for array alignment).
    """
    if not ranking_csv.exists():
        raise FileNotFoundError(
            f"Feature ranking CSV not found: {ranking_csv}. "
            "Run the pipeline once with all features and SHAP enabled to generate it."
        )

    ranking_df = pd.read_csv(ranking_csv)
    logger.info("Loaded feature ranking from %s (%d rows).", ranking_csv, len(ranking_df))

    if "feature" not in ranking_df.columns:
        raise ValueError(
            f"Ranking CSV must have a 'feature' column. Found: {list(ranking_df.columns)}"
        )

    if "avg_rank" in ranking_df.columns:
        sort_col, ascending = "avg_rank", True
        logger.info("  Detected cross-model ranking (sorting by avg_rank ascending).")
    elif "mean_abs_shap" in ranking_df.columns:
        sort_col, ascending = "mean_abs_shap", False
        logger.info("  Detected per-model importance (sorting by mean_abs_shap descending).")
    elif "rank" in ranking_df.columns:
        sort_col, ascending = "rank", True
        logger.info("  Detected generic rank column (sorting by rank ascending).")
    else:
        raise ValueError(
            f"Cannot determine ranking column. Expected one of: "
            f"'avg_rank', 'mean_abs_shap', 'rank'. Found: {list(ranking_df.columns)}"
        )

    ranking_df = ranking_df.sort_values(sort_col, ascending=ascending)
    top_features_ranked = ranking_df["feature"].head(top_n).tolist()

    available_set = set(feature_names)
    selected = [f for f in top_features_ranked if f in available_set]
    skipped = [f for f in top_features_ranked if f not in available_set]
    if skipped:
        logger.warning(
            "  %d ranking features not in current dataset (skipped): %s",
            len(skipped), skipped,
        )

    selected_set = set(selected)
    selected_ordered = [f for f in feature_names if f in selected_set]

    logger.info(
        "Feature selection: keeping %d / %d features (top %d requested).",
        len(selected_ordered), len(feature_names), top_n,
    )

    dropped = [f for f in feature_names if f not in selected_set]
    if dropped:
        logger.info("  Dropped %d features: %s", len(dropped), dropped[:10])
        if len(dropped) > 10:
            logger.info("  ... and %d more.", len(dropped) - 10)

    return selected_ordered


# =========================================================================
# Training pipeline
# =========================================================================

def main(
    train_csv: Path,
    test_csv: Path,
    results_dir: Path,
    top_features: int | None = DEFAULT_TOP_FEATURES,
    feature_ranking_csv: Path = DEFAULT_FEATURE_RANKING_CSV,
    top_goods: int | None = DEFAULT_TOP_GOODS_BY_WASTE,
) -> None:
    """Full training and evaluation pipeline.

    Load train + test → [optional feature selection] → Historical Baseline (7d)
    → Historical Mean (Calendar Week, B1)
    → Spoilage Threshold (Industry Heuristic, B2)
    → Random Forest → XGBoost → LightGBM → SHAP → LSTM → Causal TCN
    → Ensemble Hurdle → [optional TabNet] → save all results.
    """
    logger.info("=" * 60)
    logger.info("  WASTE PREDICTION — MODEL TRAINING PIPELINE")
    logger.info("=" * 60)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    results_dir.mkdir(parents=True, exist_ok=True)

    train_df_meta, feature_names = load_data(train_csv)

    if top_features is not None:
        logger.info(
            "Feature selection enabled: top %d features from %s",
            top_features, feature_ranking_csv,
        )
        feature_names = select_top_features(feature_names, top_features, feature_ranking_csv)

    data = load_train_test_data(train_csv, test_csv, feature_names, top_goods=top_goods)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    train_df = data["train_df"]
    test_df = data["test_df"]

    # Shared temporal validation split (tail of train) — used by all models
    val_size = max(1, int(len(X_train) * VAL_FRAC))
    X_train_fit = X_train[:-val_size]
    y_train_fit = y_train[:-val_size]
    X_val = X_train[-val_size:]
    y_val = y_train[-val_size:]
    logger.info(
        "Validation split: %d train_fit rows / %d val rows (VAL_FRAC=%.2f)",
        len(X_train_fit), len(X_val), VAL_FRAC,
    )

    tweedie_grid = np.linspace(1.1, 1.9, 9)
    collector = ResultsCollector()
    tracked_preds: list[tuple[str, np.ndarray, float, bool]] = []

    # --------------------------------------------------
    # MODEL 0: Historical Baseline (7-day rolling avg)
    # --------------------------------------------------
    logger.info("[0/7] Historical Baseline (7-Day Avg)")
    collector.evaluate(y_test, data["baseline_preds"], "Historical Baseline (7-Day Avg)")
    save_predictions(y_test, data["baseline_preds"], "baseline_7d_avg", results_dir, test_df)
    tracked_preds.append(("Historical Baseline (7-Day Avg)", data["baseline_preds"], 1.5, False))

    # --------------------------------------------------
    # BASELINE B1: Historical Mean by ISO Calendar Week
    # --------------------------------------------------
    # Captures annual agricultural seasonality per GoodID (paper §5).
    # Yields decent overall MAE but hurts zero-day accuracy due to non-zero
    # fractional predictions on every row.
    logger.info("[B1] Historical Mean (Calendar Week — Seasonality Benchmark)")
    collector.evaluate(
        y_test, data["baseline_seasonality_preds"], "Historical Mean (Calendar Week)"
    )
    save_predictions(
        y_test, data["baseline_seasonality_preds"],
        "baseline_seasonality", results_dir, test_df,
    )
    tracked_preds.append(
        ("Historical Mean (Calendar Week)", data["baseline_seasonality_preds"], 1.5, False)
    )

    # --------------------------------------------------
    # BASELINE B2: Fixed Spoilage Threshold (Industry Heuristic)
    # --------------------------------------------------
    # Mimics warehouse manager write-off rules: full stock written off once
    # weighted_stock_age > category threshold (paper §5).  Over-predicts on
    # the upper tail because demand is ignored entirely.
    logger.info("[B2] Fixed Spoilage Threshold (Industry Heuristic)")
    collector.evaluate(
        y_test, data["baseline_threshold_preds"], "Spoilage Threshold (Heuristic)"
    )
    save_predictions(
        y_test, data["baseline_threshold_preds"],
        "baseline_threshold", results_dir, test_df,
    )
    tracked_preds.append(
        ("Spoilage Threshold (Heuristic)", data["baseline_threshold_preds"], 1.5, False)
    )

    # --------------------------------------------------
    # MODEL 1: Random Forest
    # --------------------------------------------------
    # Trained on X_train_fit only (excluding the validation slice) so that
    # X_val is held-out from RF, XGB, and LGB alike. This makes the SHAP
    # ranking computed on X_val a clean held-out signal across all three
    # tree models. Final evaluation still uses X_test.
    logger.info("[1/7] Training Random Forest...")
    t0 = time.perf_counter()
    rf_model = RandomForestRegressor(
        n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1,
    )
    rf_model.fit(X_train_fit, y_train_fit)
    rf_preds = rf_model.predict(X_test)
    logger.info("  Trained in %.1fs", time.perf_counter() - t0)

    collector.evaluate(y_test, rf_preds, "Random Forest (MSE)")
    save_predictions(y_test, rf_preds, "random_forest", results_dir, test_df)
    tracked_preds.append(("Random Forest (MSE)", rf_preds, 1.5, False))
    save_feature_importance(rf_model.feature_importances_, feature_names, "rf", results_dir)

    # --------------------------------------------------
    # MODEL 2: XGBoost (Tweedie, grid-searched power)
    # --------------------------------------------------
    logger.info("[2/7] Grid Searching XGBoost (Tweedie Power)...")
    logger.info("  Testing Tweedie powers: %s", tweedie_grid)

    best_p = None
    best_spike_mae = float("inf")
    best_xgb_model = None

    for p in tweedie_grid:
        p = round(p, 1)
        temp_xgb = xgb.XGBRegressor(
            objective="reg:tweedie",
            tweedie_variance_power=p,
            n_estimators=150,
            learning_rate=0.05,
            max_depth=6,
            random_state=SEED,
            n_jobs=-1,
        )
        temp_xgb.fit(X_train_fit, y_train_fit)
        val_preds = np.maximum(temp_xgb.predict(X_val), 0)

        non_zero_mask = y_val > 0
        current_spike_mae = (
            mean_absolute_error(y_val[non_zero_mask], val_preds[non_zero_mask])
            if np.any(non_zero_mask)
            else mean_absolute_error(y_val, val_preds)
        )
        logger.info(
            "    Power=%.1f | Val R²: %.4f | Val Spike MAE: %.2f",
            p, r2_score(y_val, val_preds), current_spike_mae,
        )

        if current_spike_mae < best_spike_mae:
            best_spike_mae = current_spike_mae
            best_p = p
            best_xgb_model = temp_xgb

    logger.info(
        "  -> Best XGBoost Tweedie Power: %.1f (val spike MAE=%.2f)", best_p, best_spike_mae,
    )
    best_xgb_preds = np.maximum(best_xgb_model.predict(X_test), 0)
    collector.evaluate(y_test, best_xgb_preds, f"XGBoost (Tweedie p={best_p})", p=best_p)
    save_predictions(y_test, best_xgb_preds, "xgboost", results_dir, test_df)
    tracked_preds.append((f"XGBoost (Tweedie p={best_p})", best_xgb_preds, best_p, False))
    save_feature_importance(best_xgb_model.feature_importances_, feature_names, "xgb", results_dir)

    # --------------------------------------------------
    # MODEL 3: LightGBM (Tweedie, grid-searched power)
    # --------------------------------------------------
    logger.info("[3/7] Grid Searching LightGBM (Tweedie Power)...")

    best_lgb_p = None
    best_lgb_spike_mae = float("inf")
    best_lgb_model = None

    for p in tweedie_grid:
        p = round(p, 1)
        t0 = time.perf_counter()
        temp_lgb = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=p,
            n_estimators=150,
            learning_rate=0.05,
            max_depth=6,
            verbose=-1,
            random_state=SEED,
        )
        temp_lgb.fit(X_train_fit, y_train_fit)
        val_preds = np.maximum(temp_lgb.predict(X_val), 0)

        non_zero_mask = y_val > 0
        current_spike_mae = (
            mean_absolute_error(y_val[non_zero_mask], val_preds[non_zero_mask])
            if np.any(non_zero_mask)
            else mean_absolute_error(y_val, val_preds)
        )
        logger.info(
            "    Power=%.1f | Val R²: %.4f | Val Spike MAE: %.2f (%.1fs)",
            p, r2_score(y_val, val_preds), current_spike_mae, time.perf_counter() - t0,
        )

        if current_spike_mae < best_lgb_spike_mae:
            best_lgb_spike_mae = current_spike_mae
            best_lgb_p = p
            best_lgb_model = temp_lgb

    logger.info(
        "  -> Best LightGBM Tweedie Power: %.1f (val spike MAE=%.2f)",
        best_lgb_p, best_lgb_spike_mae,
    )
    best_lgb_preds = np.maximum(best_lgb_model.predict(X_test), 0)
    collector.evaluate(y_test, best_lgb_preds, f"LightGBM (Tweedie p={best_lgb_p})", p=best_lgb_p)
    tracked_preds.append((f"LightGBM (Tweedie p={best_lgb_p})", best_lgb_preds, best_lgb_p, False))
    save_predictions(y_test, best_lgb_preds, "lightgbm", results_dir, test_df)
    save_feature_importance(best_lgb_model.feature_importances_, feature_names, "lgb", results_dir)

    # --------------------------------------------------
    # SHAP analysis (tree models)
    # --------------------------------------------------
    tree_models = {
        "rf":  (rf_model,       "Random Forest (MSE)",                False),
        "xgb": (best_xgb_model, f"XGBoost (Tweedie p={best_p})",      True),
        "lgb": (best_lgb_model, f"LightGBM (Tweedie p={best_lgb_p})", True),
    }
    # Leakage prevention: the SHAP-based feature ranking must be computed on
    # a hold-out set that none of the tree models saw during training. We
    # pass X_train_fit as the SHAP background (data the models actually saw)
    # and X_val as the rows to explain, so the SHAP-pruned (20-feature)
    # regime never sees test-set information.
    run_tree_shap_analysis(
        models=tree_models,
        X_train=X_train_fit,
        X_explain=X_val,
        feature_names=feature_names,
        output_dir=results_dir,
    )

    # --------------------------------------------------
    # Prepare sequential data for LSTM and TCN
    # --------------------------------------------------
    # Sequences are built PER GoodID on views sorted by ["GoodID", "date"].
    # The scaler is fit on train_fit rows only (no val/test leakage).
    # Val split uses the same date cutoff as the tree models.
    logger.info("Preparing sequential data (lookback=%d)...", LOOKBACK)

    val_cutoff_date = train_df["date"].iloc[-val_size]
    logger.info("NN val cutoff date: %s", val_cutoff_date)

    train_nn_df = train_df.sort_values(["GoodID", "date"]).reset_index(drop=True)
    test_nn_df = test_df.sort_values(["GoodID", "date"]).reset_index(drop=True)

    train_good_ids = train_nn_df["GoodID"].to_numpy()
    test_good_ids = test_nn_df["GoodID"].to_numpy()
    train_dates = train_nn_df["date"].to_numpy()

    X_train_nn = train_nn_df[feature_names].to_numpy()
    y_train_nn = train_nn_df[TARGET_REGRESSION].to_numpy()
    X_test_nn = test_nn_df[feature_names].to_numpy()
    y_test_nn = test_nn_df[TARGET_REGRESSION].to_numpy()

    train_fit_mask = train_dates < val_cutoff_date
    scaler = StandardScaler()
    scaler.fit(X_train_nn[train_fit_mask])
    X_train_scaled = scaler.transform(X_train_nn)
    X_test_scaled = scaler.transform(X_test_nn)

    X_train_seq_all, y_train_seq_all, train_seq_good_ids, train_seq_target_pos = create_sequences(
        X_train_scaled, y_train_nn, train_good_ids, LOOKBACK,
    )
    X_test_seq, y_test_seq, test_seq_good_ids, test_seq_target_pos = create_sequences(
        X_test_scaled, y_test_nn, test_good_ids, LOOKBACK,
    )

    nn_eval_rows = test_nn_df.iloc[test_seq_target_pos][["GoodID", "date"]]
    nn_eval_keys = set(zip(nn_eval_rows["GoodID"].to_numpy(), nn_eval_rows["date"].to_numpy()))
    comparable_mask = np.array(
        [(g, d) in nn_eval_keys for g, d in zip(test_df["GoodID"].to_numpy(), test_df["date"].to_numpy())]
    )
    logger.info(
        "Comparable eval rows: %d (tree rows) vs %d (NN sequences)",
        int(comparable_mask.sum()), len(y_test_seq),
    )

    goods_in_train = train_nn_df["GoodID"].value_counts()
    expected_total = (goods_in_train - LOOKBACK).clip(lower=0).sum()
    logger.info(
        "Train sequences: %d (expected %d from %d goods)",
        len(X_train_seq_all), int(expected_total), len(goods_in_train),
    )
    logger.info(
        "Test  sequences: %d from %d goods",
        len(X_test_seq), len(pd.Series(test_seq_good_ids).unique()),
    )

    train_seq_target_dates = train_dates[train_seq_target_pos]
    seq_train_fit_mask = train_seq_target_dates < val_cutoff_date
    seq_val_mask = ~seq_train_fit_mask

    X_train_seq_fit = X_train_seq_all[seq_train_fit_mask]
    y_train_seq_fit = y_train_seq_all[seq_train_fit_mask]
    train_fit_good_ids = train_seq_good_ids[seq_train_fit_mask]
    X_val_seq = X_train_seq_all[seq_val_mask]
    y_val_seq = y_train_seq_all[seq_val_mask]
    val_good_ids = train_seq_good_ids[seq_val_mask]

    logger.info(
        "NN sequence split: %d train_fit / %d val / %d test",
        len(X_train_seq_fit), len(X_val_seq), len(X_test_seq),
    )

    # Build dense GoodID -> embedding index (train goods define the vocab)
    unique_train_goods = pd.Series(train_nn_df["GoodID"].unique()).sort_values().tolist()
    good_to_idx = {g: i for i, g in enumerate(unique_train_goods)}
    unknown_idx = len(good_to_idx)
    num_goods = unknown_idx + 1

    def _to_idx(arr: np.ndarray) -> np.ndarray:
        """Map GoodIDs to embedding indices; goods unseen in training get the unknown slot."""
        return np.asarray([good_to_idx.get(g, unknown_idx) for g in arr], dtype=np.int64)

    gid_train_fit = _to_idx(train_fit_good_ids)
    gid_val = _to_idx(val_good_ids)
    gid_test = _to_idx(test_seq_good_ids)
    n_unknown = int((gid_test == unknown_idx).sum())
    if n_unknown > 0:
        logger.warning(
            "%d test sequences have GoodIDs not seen in training; using 'unknown' embedding slot.",
            n_unknown,
        )
    logger.info("GoodID embedding vocabulary: %d known + 1 unknown = %d", len(good_to_idx), num_goods)

    X_train_t = torch.tensor(X_train_seq_fit, dtype=torch.float32)
    gid_train_t = torch.tensor(gid_train_fit, dtype=torch.long)
    y_train_t = torch.tensor(y_train_seq_fit, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    gid_val_t = torch.tensor(gid_val, dtype=torch.long)
    y_val_t = torch.tensor(y_val_seq, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
    gid_test_t = torch.tensor(gid_test, dtype=torch.long)
    y_test_t = torch.tensor(y_test_seq, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_t, gid_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, gid_val_t, y_val_t), batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, gid_test_t, y_test_t), batch_size=BATCH_SIZE, shuffle=False,
    )

    # --------------------------------------------------
    # MODEL 4: LSTM (Tweedie, grid-searched power)
    # --------------------------------------------------
    logger.info("[4/7] Grid Searching LSTM (Tweedie Power)...")

    best_lstm_p = None
    best_lstm_spike_mae = float("inf")
    best_lstm_model = None

    for p in tweedie_grid:
        p = round(p, 1)
        t0 = time.perf_counter()
        temp_lstm = LSTMModel(input_dim=len(feature_names), num_goods=num_goods)
        train_nn(temp_lstm, train_loader, val_loader=val_loader, p=p)

        val_preds = np.maximum(predict_nn(temp_lstm, val_loader), 0)
        non_zero_mask = y_val_seq > 0
        current_spike_mae = (
            mean_absolute_error(y_val_seq[non_zero_mask], val_preds[non_zero_mask])
            if np.any(non_zero_mask)
            else mean_absolute_error(y_val_seq, val_preds)
        )
        logger.info(
            "    Power=%.1f | Val R²: %.4f | Val Spike MAE: %.2f (%.1fs)",
            p, r2_score(y_val_seq, val_preds), current_spike_mae, time.perf_counter() - t0,
        )

        if current_spike_mae < best_lstm_spike_mae:
            best_lstm_spike_mae = current_spike_mae
            best_lstm_p = p
            best_lstm_model = temp_lstm

    logger.info(
        "  -> Best LSTM Tweedie Power: %.1f (val spike MAE=%.2f)", best_lstm_p, best_lstm_spike_mae,
    )
    best_lstm_preds = np.maximum(predict_nn(best_lstm_model, test_loader), 0)
    collector.evaluate(y_test_seq, best_lstm_preds, f"LSTM (Tweedie p={best_lstm_p})", p=best_lstm_p)
    tracked_preds.append((f"LSTM (Tweedie p={best_lstm_p})", best_lstm_preds, best_lstm_p, True))
    test_seq_index_df = test_nn_df.iloc[test_seq_target_pos].reset_index(drop=True)
    save_predictions(y_test_seq, best_lstm_preds, "lstm", results_dir, test_seq_index_df)

    # --------------------------------------------------
    # MODEL 5: Causal TCN (Tweedie, grid-searched power)
    # --------------------------------------------------
    logger.info("[5/7] Grid Searching Causal TCN (Tweedie Power)...")

    best_tcn_p = None
    best_tcn_spike_mae = float("inf")
    best_tcn_model = None

    for p in tweedie_grid:
        p = round(p, 1)
        t0 = time.perf_counter()
        temp_tcn = TCNModel(input_dim=len(feature_names), num_goods=num_goods, lookback=LOOKBACK)
        train_nn(temp_tcn, train_loader, val_loader=val_loader, p=p)

        val_preds = np.maximum(predict_nn(temp_tcn, val_loader), 0)
        non_zero_mask = y_val_seq > 0
        current_spike_mae = (
            mean_absolute_error(y_val_seq[non_zero_mask], val_preds[non_zero_mask])
            if np.any(non_zero_mask)
            else mean_absolute_error(y_val_seq, val_preds)
        )
        logger.info(
            "    Power=%.1f | Val R²: %.4f | Val Spike MAE: %.2f (%.1fs)",
            p, r2_score(y_val_seq, val_preds), current_spike_mae, time.perf_counter() - t0,
        )

        if current_spike_mae < best_tcn_spike_mae:
            best_tcn_spike_mae = current_spike_mae
            best_tcn_p = p
            best_tcn_model = temp_tcn

    logger.info(
        "  -> Best Causal TCN Tweedie Power: %.1f (val spike MAE=%.2f)", best_tcn_p, best_tcn_spike_mae,
    )
    best_tcn_preds = np.maximum(predict_nn(best_tcn_model, test_loader), 0)
    collector.evaluate(y_test_seq, best_tcn_preds, f"Causal TCN (Tweedie p={best_tcn_p})", p=best_tcn_p)
    tracked_preds.append((f"Causal TCN (Tweedie p={best_tcn_p})", best_tcn_preds, best_tcn_p, True))
    save_predictions(y_test_seq, best_tcn_preds, "causal_tcn", results_dir, test_seq_index_df)

    # --------------------------------------------------
    # MODEL 6: Ensemble + Strict Hurdle (XGB + LGB)
    # --------------------------------------------------
    logger.info("[6/7] Predicting with Ensemble Hurdle Wrapper...")
    ensemble_hurdle_model = EnsembleHurdleModel(
        model_xgb=best_xgb_model, model_lgb=best_lgb_model, threshold=0.1,
    )
    y_pred_final = ensemble_hurdle_model.predict(X_test)
    collector.evaluate(y_test, y_pred_final, "Ensemble + Strict Hurdle")
    tracked_preds.append(("Ensemble + Strict Hurdle", y_pred_final, 1.5, False))
    save_predictions(y_test, y_pred_final, "ensemble_hurdle", results_dir, test_df)

    # --------------------------------------------------
    # MODEL 7: TabNet (optional)
    # --------------------------------------------------
    if TABNET_AVAILABLE:
        logger.info("[7/7] Grid Searching TabNet (Tweedie Power)...")

        best_tab_p = None
        best_tab_spike_mae = float("inf")
        best_tab_model = None

        for p in tweedie_grid:
            p = round(p, 1)
            t0 = time.perf_counter()
            temp_tab = TabNetRegressor(
                optimizer_fn=torch.optim.Adam,
                optimizer_params=dict(lr=2e-2),
                scheduler_params={"step_size": 5, "gamma": 0.9},
                scheduler_fn=torch.optim.lr_scheduler.StepLR,
                mask_type="entmax",
                verbose=0,
            )
            temp_tab.fit(
                X_train=X_train_fit, y_train=y_train_fit.reshape(-1, 1),
                eval_set=[(X_val, y_val.reshape(-1, 1))],
                eval_name=["val"],
                eval_metric=["mae"],
                max_epochs=NN_EPOCHS,
                patience=5,
                batch_size=BATCH_SIZE,
                virtual_batch_size=64,
                num_workers=0,
                drop_last=False,
                loss_fn=TweedieLoss(p=p),
            )
            val_preds = np.maximum(temp_tab.predict(X_val).flatten(), 0)
            non_zero_mask = y_val > 0
            current_spike_mae = (
                mean_absolute_error(y_val[non_zero_mask], val_preds[non_zero_mask])
                if np.any(non_zero_mask)
                else mean_absolute_error(y_val, val_preds)
            )
            logger.info(
                "    Power=%.1f | Val R²: %.4f | Val Spike MAE: %.2f (%.1fs)",
                p, r2_score(y_val, val_preds), current_spike_mae, time.perf_counter() - t0,
            )

            if current_spike_mae < best_tab_spike_mae:
                best_tab_spike_mae = current_spike_mae
                best_tab_p = p
                best_tab_model = temp_tab

        logger.info(
            "  -> Best TabNet Tweedie Power: %.1f (val spike MAE=%.2f)", best_tab_p, best_tab_spike_mae,
        )
        best_tab_preds = np.maximum(best_tab_model.predict(X_test).flatten(), 0)
        collector.evaluate(y_test, best_tab_preds, f"TabNet (Tweedie p={best_tab_p})", p=best_tab_p)
        tracked_preds.append((f"TabNet (Tweedie p={best_tab_p})", best_tab_preds, best_tab_p, False))
        save_predictions(y_test, best_tab_preds, "tabnet", results_dir, test_df)
    else:
        logger.warning("[7/7] TabNet skipped (pytorch-tabnet not installed).")

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------
    collector.save(results_dir / "results_summary.csv")

    # Aligned evaluation: re-score every model on the exact NN-comparable subset
    logger.info("")
    logger.info("=" * 70)
    logger.info("  ALIGNED EVALUATION (NN-comparable row subset)")
    logger.info("=" * 70)

    nn_order_df = test_nn_df.iloc[test_seq_target_pos][["GoodID", "date"]].reset_index(drop=True)
    test_df_keys = pd.MultiIndex.from_arrays(
        [test_df["GoodID"].to_numpy(), test_df["date"].to_numpy()]
    )
    tree_row_lookup = pd.Series(np.arange(len(test_df)), index=test_df_keys)
    nn_order_idx = pd.MultiIndex.from_arrays(
        [nn_order_df["GoodID"].to_numpy(), nn_order_df["date"].to_numpy()]
    )
    tree_reorder = tree_row_lookup.reindex(nn_order_idx).to_numpy()
    assert not np.any(pd.isna(tree_reorder)), "NN target row missing from test_df"
    tree_reorder = tree_reorder.astype(int)

    aligned_collector = ResultsCollector()
    for name, preds, p_val, seq_aligned in tracked_preds:
        if seq_aligned:
            y_true_aligned = y_test_seq
            y_pred_aligned = preds
        else:
            y_true_aligned = y_test[tree_reorder]
            y_pred_aligned = preds[tree_reorder]
        aligned_collector.evaluate(y_true_aligned, y_pred_aligned, name, p=p_val)

    aligned_collector.save(results_dir / "results_summary_aligned.csv")
    save_run_metadata(feature_names, data, results_dir, train_csv, test_csv)

    # Print final summary table
    logger.info("")
    logger.info("=" * 70)
    logger.info("  FINAL RESULTS SUMMARY")
    logger.info("=" * 70)

    summary = collector.to_dataframe()
    display_df = summary.copy()
    display_df["R2"] = display_df["R2"].apply(lambda x: f"{x:.3f}")
    display_df["D2"] = display_df["D2"].apply(lambda x: f"{x:.3f}")
    display_df["MAE"] = display_df["MAE"].apply(lambda x: f"{x:.2f}")
    display_df["NMAE_pct"] = display_df["NMAE_pct"].apply(lambda x: f"{x:.1f}%")
    display_df["RMSE"] = display_df["RMSE"].apply(lambda x: f"{x:.2f}")
    display_df["Zero_Accuracy_pct"] = display_df["Zero_Accuracy_pct"].apply(lambda x: f"{x:.1f}%")
    display_df["Spike_MAE"] = display_df["Spike_MAE"].apply(lambda x: f"{x:.2f}")

    try:
        logger.info("\n%s", display_df.to_markdown(index=False))
    except ImportError:
        logger.info("\n%s", display_df.to_string(index=False))

    logger.info("")
    logger.info("All results saved to %s/", results_dir)
    logger.info("=" * 70)


# =========================================================================
# CLI
# =========================================================================

def parse_args() -> argparse.Namespace:
    """Define and parse the CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate waste prediction models."
    )
    parser.add_argument(
        "--train-input", type=Path, default=DEFAULT_TRAIN_CSV,
        help=f"Path to training features CSV (default: {DEFAULT_TRAIN_CSV})",
    )
    parser.add_argument(
        "--test-input", type=Path, default=DEFAULT_TEST_CSV,
        help=f"Path to test features CSV (default: {DEFAULT_TEST_CSV})",
    )
    parser.add_argument(
        "--results-dir", "-r", type=Path, default=DEFAULT_RESULTS_DIR,
        help=f"Directory for output files (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--top-features", type=int, default=0,
        help=(
            "Keep only the top-N features from a SHAP ranking CSV. "
            "Requires a prior run with SHAP enabled. "
            "0 = no pruning, use all features (default)."
        ),
    )
    parser.add_argument(
        "--top-goods", type=int, default=DEFAULT_TOP_GOODS_BY_WASTE,
        help=(
            "Keep only the top-N goods by non-zero waste days in train. "
            f"(default: {DEFAULT_TOP_GOODS_BY_WASTE} = keep all goods)"
        ),
    )
    parser.add_argument(
        "--feature-ranking", type=Path, default=DEFAULT_FEATURE_RANKING_CSV,
        help=(
            "Path to the SHAP feature ranking CSV used when --top-features is set. "
            f"(default: {DEFAULT_FEATURE_RANKING_CSV})"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        args.train_input,
        args.test_input,
        args.results_dir,
        top_features=args.top_features if args.top_features > 0 else None,
        feature_ranking_csv=args.feature_ranking,
        top_goods=args.top_goods,
    )